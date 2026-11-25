import asyncio
import json
import logging
import os
import select
import signal
from time import monotonic_ns

from asyncio import Task, CancelledError
from collections.abc import Awaitable, Callable, Sequence
from multiprocessing import Process, Queue
from multiprocessing.connection import Connection
from threading import Lock
from typing import Any
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from ..registry import MultiModelRegistry
from ..model import MLModel
from ..utils import install_uvloop_event_loop, schedule_with_callback
from ..logging import configure_logger
from ..settings import Settings
from ..metrics import configure_metrics
from ..context import model_context
from ..types import InferenceRequest
from ..env import Environment
from ..errors import ModelNotFound
from ..batching.adaptive import _AdaptiveBatcherStreamingTask, _CurrentDispatchId

from .messages import (
    ModelRequestMessage,
    ModelUpdateType,
    ModelUpdateMessage,
    ModelResponseMessage,
)
from .utils import terminate_queue, END_OF_QUEUE
from .logging import logger
from .errors import WorkerError

IGNORED_SIGNALS = [signal.SIGINT, signal.SIGTERM, signal.SIGQUIT]

WorkerModelHook = Callable[[MLModel], Awaitable[MLModel]]

_execution_logger = logging.getLogger("mlserver.parallel.execution")


def _noop():
    pass


def _serialize_connection_close(connection: Connection) -> None:
    close = connection.close
    lock = Lock()

    def close_once() -> None:
        # Connection.close checks and clears its descriptor around a native
        # close which can release the GIL. The feeder and retirement owner
        # must not both pass that check and close the same descriptor.
        with lock:
            close()

    # Install before the feeder captures its closer. Multiprocessing's
    # Connection reducer transfers the descriptor, not this parent-only lock.
    setattr(connection, "close", close_once)


class Worker(Process):
    def __init__(
        self,
        settings: Settings,
        responses: Queue,
        env: Environment | None = None,
        on_worker_load: Sequence[WorkerModelHook] = [],
        on_worker_unload: Sequence[WorkerModelHook] = [],
    ):
        super().__init__()
        self._settings = settings
        self._responses = responses
        self._zmq_request_endpoint: str | None = None
        self._zmq_reply_endpoints: list[str] = []
        # Env hash of the pool that spawned this worker (set by the pool
        # at spawn time). It travels with worker-ready broadcasts so
        # frontends can partition routing by pool.
        self.env_hash: str | None = None
        # Populated only inside the child; parent-side spawn owns no sockets.
        self._zmq_resources: tuple[Any, set[Any], set[Task]] | None = None
        if settings.parallel_inference_transport == "zmq":
            from .zmq import create_endpoint

            reply_endpoints = getattr(responses, "_zmq_reply_endpoints", None)
            if reply_endpoints is None:
                # Backward compat: single-endpoint attribute
                single = getattr(responses, "_zmq_reply_endpoint", None)
                if isinstance(single, str) and single.startswith("ipc://"):
                    reply_endpoints = [single]
            if not reply_endpoints or not all(
                isinstance(ep, str) and ep.startswith("ipc://")
                for ep in reply_endpoints
            ):
                raise ValueError("ZeroMQ worker requires its pool's reply endpoints")
            self._zmq_reply_endpoints = reply_endpoints
            # Request sockets live alongside the reply endpoints (the
            # pool's or supervisor's private IPC directory).
            self._zmq_request_endpoint = create_endpoint(
                Path(reply_endpoints[0][6:]).parent, "q"
            )
        self._requests: Queue[ModelRequestMessage]
        self._model_updates: Queue[ModelUpdateMessage]
        self._queues: list[Queue] = []
        self._queues_retired = False
        self._env = env
        self._on_worker_load = on_worker_load
        self._on_worker_unload = on_worker_unload

        self.__executor: ThreadPoolExecutor | None = None

    def _prepare_queues(self) -> None:
        # The pool already owns this Worker, even if the second allocation or
        # Process.start fails. Retain each completed acquisition immediately.
        if not self._queues:
            self._queues.append(Queue())
        if len(self._queues) == 1:
            self._queues.append(Queue())
        self._requests, self._model_updates = self._queues
        for queue in self._queues:
            _serialize_connection_close(getattr(queue, "_reader"))
            setattr(queue, "_ignore_epipe", True)

    def start(self) -> None:
        self._prepare_queues()
        super().start()

    @property
    def _executor(self) -> ThreadPoolExecutor:
        """
        Helper property to initialise a threadpool executor on demand.
        This is required to avoid having to pickle the executor object into a
        separate process.
        """
        if self.__executor is None:
            self.__executor = ThreadPoolExecutor()

        return self.__executor

    def run(self):
        from ..utils import set_parent_death_signal

        # Die with the supervisor/pool parent even if it is SIGKILLed.
        # SIGKILL, not SIGTERM: the worker installs no-op handlers for
        # the termination signals below, which would swallow a SIGTERM
        # delivered by PR_SET_PDEATHSIG and leave the worker orphaned.
        set_parent_death_signal(signal.SIGKILL)

        # Workers can render JSON themselves (rest_worker_json): the
        # compact-FP32 opt-in must match the serving processes.
        from ..codecs.json import set_json_compact_floats

        set_json_compact_floats(self._settings.rest_json_compact_floats)

        ctx = nullcontext()
        if self._env:
            ctx = self._env

        with ctx:
            install_uvloop_event_loop()
            configure_logger(self._settings)
            configure_metrics(self._settings)
            self._ignore_signals()
            asyncio.run(self.coro_run())

    def _ignore_signals(self):
        """
        Uvloop will try to propagate the main process' signals to the
        underlying workers.
        However, this would just kill off the workers without any cleaning.
        To avoid this, and be able to properly shut them down, we forcefully
        ignore the signals coming from the main parent process.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No event loop running yet, create a new one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        for sign in IGNORED_SIGNALS:
            # Ensure that signal handlers are a no-op, to let the main process
            # take care of cleaning up workers
            loop.add_signal_handler(sign, _noop)

    def __inner_init__(self):
        """
        Internal __init__ method that needs to run within the worker process.
        """
        # The adaptive batcher lives with the model at its point of
        # execution. In the supervised topology (frontend_workers >= 1)
        # the worker's registry installs the batching hooks so ONE
        # batcher sees the model's full traffic rate regardless of the
        # frontend count. At frontend_workers == 0 (the direct server)
        # the batcher stays in the main process (the previous
        # behaviour), so the worker must NOT install it — exactly one
        # placement, selected by the topology.
        from ..batching import load_batching, unload_batching

        if self._settings.frontend_workers >= 1:
            on_model_load = [*self._on_worker_load, load_batching]
            on_model_unload = [unload_batching, *self._on_worker_unload]
        else:
            on_model_load = list(self._on_worker_load)
            on_model_unload = list(self._on_worker_unload)
        self._model_registry = MultiModelRegistry(
            # The load hooks may return a different model instance (e.g. a
            # wrapper); batching must be installed on the model they return,
            # so it runs last. Symmetrically, batching is torn down first,
            # while the registered (batched) instance is still in hand.
            on_model_load=on_model_load,
            on_model_unload=on_model_unload,
            model_operation_timeout=self._settings.model_operation_timeout,
        )
        self._active = True
        self._poller = select.poll()
        self._poller.register(self._requests._reader, select.POLLIN)
        self._poller.register(self._model_updates._reader, select.POLLIN)

    async def coro_run(self):
        self.__inner_init__()
        if self._zmq_request_endpoint is None:
            await self._run_control()
            return

        from .zmq import serve_requests

        control = asyncio.create_task(self._run_control())
        inference = asyncio.create_task(serve_requests(self))
        try:
            done, _ = await asyncio.wait(
                (control, inference), return_when=asyncio.FIRST_COMPLETED
            )
            if control in done:
                await control
            else:
                await inference
                raise RuntimeError("ZeroMQ worker inference loop stopped unexpectedly")
        finally:
            self._active = False
            # Cancelling the asyncio wrapper cannot interrupt select.poll in
            # its executor thread. Wake that reader before joining it, or a
            # failed data loop leaves this process alive at interpreter exit.
            if not control.done():
                await terminate_queue(self._model_updates)
            control.cancel()
            inference.cancel()
            await asyncio.gather(control, inference, return_exceptions=True)
            if self.__executor is not None:
                self.__executor.shutdown()

    async def _run_control(self) -> None:
        # Retain the original queue loop for model updates and shutdown. The
        # ZeroMQ data loop has its own process-local sockets and lifetime.
        loop = asyncio.get_running_loop()
        # Multiprocessing exposes these descriptors for polling, although its
        # public Queue type stubs omit the private implementation attributes.
        request_reader = getattr(self._requests, "_reader")
        update_reader = getattr(self._model_updates, "_reader")
        while self._active:
            readable = await loop.run_in_executor(self._executor, self._select)
            for r in readable:
                if r is request_reader:
                    request = self._requests.get()

                    schedule_with_callback(
                        self._process_request(request), self._handle_response
                    )
                elif r is update_reader:
                    model_update = self._model_updates.get()
                    # If the queue gets terminated, detect the "sentinel value"
                    # and stop reading
                    if model_update is END_OF_QUEUE:
                        self._active = False
                        return

                    schedule_with_callback(
                        self._process_model_update(model_update),
                        self._handle_response,
                    )

    def _select(self):
        ready = {fd for fd, event in self._poller.poll() if event & select.POLLIN}
        readable = []
        for r in [self._requests._reader, self._model_updates._reader]:
            try:
                if r.fileno() in ready:
                    readable.append(r)
            except (ValueError, AttributeError):
                pass
        return readable

    async def _process_request(self, request) -> ModelResponseMessage:
        if self._settings.rest_worker_json or self._settings.rest_worker_binary:
            from ..rest.worker import RAW_INFER_METHOD, process_raw_request

            if request.method_name == RAW_INFER_METHOD:
                # Expose the dispatch id to worker-side batchers so a
                # remote cancellation can evict this request while
                # queued — the raw REST path goes through the DataPlane
                # and its batcher, which needs the same context.
                _CurrentDispatchId.set(request.id)
                try:
                    return await process_raw_request(self, request)
                finally:
                    _CurrentDispatchId.set(None)
        try:
            model = await self._model_registry.get_model(
                request.model_name, request.model_version
            )

            method = getattr(model, request.method_name)
            with model_context(model.settings):
                # Expose the dispatch id to worker-side batchers so a
                # remote cancellation can evict this request while queued.
                _CurrentDispatchId.set(request.id)
                # A single-shot stream fallback: the frontend's
                # task-local bypass mark cannot cross IPC, so the
                # request carries its meaning; hold the mark here so
                # the batcher-wrapped method runs the model directly.
                bypass_token = None
                if request.skip_batching:
                    bypass_token = _AdaptiveBatcherStreamingTask.set(
                        asyncio.current_task()
                    )
                try:
                    if (
                        _execution_logger.isEnabledFor(logging.DEBUG)
                        and request.method_name == "predict"
                        and request.method_args
                        and isinstance(request.method_args[0], InferenceRequest)
                    ):
                        identity = {
                            "message": request.id,
                            "request": request.method_args[0].id,
                            "model": model.name,
                            "version": model.version,
                            "pid": os.getpid(),
                        }

                        def observe(event: str) -> None:
                            _execution_logger.debug(
                                "worker_execution %s",
                                json.dumps(
                                    dict(identity, event=event, ns=monotonic_ns())
                                ),
                            )

                        observe("started")
                        try:
                            return_value = await method(
                                *request.method_args, **request.method_kwargs
                            )
                        except BaseException:
                            observe("raised")
                            raise
                        observe("returned")
                    else:
                        return_value = await method(
                            *request.method_args, **request.method_kwargs
                        )
                finally:
                    # Mirror the raw path: reset the task-local id so a
                    # reused task never observes a stale dispatch id.
                    _CurrentDispatchId.set(None)
                    if bypass_token is not None:
                        _AdaptiveBatcherStreamingTask.reset(bypass_token)
            return ModelResponseMessage(id=request.id, return_value=return_value)
        except (Exception, CancelledError) as e:
            logger.exception(
                f"An error occurred calling method '{request.method_name}' "
                f"from model '{request.model_name}'."
            )
            worker_error = WorkerError(e)
            return ModelResponseMessage(id=request.id, exception=worker_error)

    def _handle_response(self, process_task: Task):
        response_message = process_task.result()
        self._responses.put(response_message)

    async def _cancel_queued_request(
        self, model_name: str, model_version: str | None, request_id: str
    ) -> None:
        """Evict a still-queued request from the model version's batcher."""
        from ..batching.adaptive import AdaptiveBatcher
        from ..errors import ModelNotFound

        try:
            # The exact version's batcher: a versionless lookup would
            # evict against the default version and leave the queued
            # request computing anyway.
            model = await self._model_registry.get_model(model_name, model_version)
        except ModelNotFound:
            return
        batcher = AdaptiveBatcher.get_batcher(model)
        if batcher is not None:
            batcher.evict(request_id)

    async def _process_model_update(
        self, update: ModelUpdateMessage
    ) -> ModelResponseMessage:
        try:
            model_settings = update.model_settings
            if update.update_type == ModelUpdateType.Load:
                await self._model_registry.load(model_settings, True)
            elif update.update_type == ModelUpdateType.Unload:
                try:
                    await self._model_registry._unload_exact_version(
                        model_settings, update.rollback
                    )
                except ModelNotFound:
                    # Model not present on worker - idempotent operation
                    pass
            elif update.update_type == ModelUpdateType.Cancel:
                if update.request_id:
                    await self._cancel_queued_request(
                        model_settings.name,
                        model_settings.version,
                        update.request_id,
                    )
            else:
                logger.warning(
                    "Unknown model update message with type %s", update.update_type
                )

            return ModelResponseMessage(id=update.id)
        except (Exception, CancelledError) as e:
            logger.exception(
                "An error occurred processing a model update "
                f"of type '{update.update_type.name}'."
            )
            worker_error = WorkerError(e)
            return ModelResponseMessage(id=update.id, exception=worker_error)

    def send_request(self, request_message: ModelRequestMessage):
        """
        Send an inference request message to the worker.
        Note that this method should be both multiprocess- and thread-safe.
        """
        self._requests.put(request_message)

    def send_update(self, model_update: ModelUpdateMessage):
        """
        Send a model update to the worker.
        Note that this method should be both multiprocess- and thread-safe.
        """
        self._model_updates.put(model_update)

    def record_exit(self, exit_code: int) -> None:
        """Record a child exit already confirmed by the registry's waitpid.

        multiprocessing cannot poll the status again after SIGCHLD has reaped
        the child. Preserve that confirmed status for join and close callers.
        """
        popen = getattr(self, "_popen", None)
        if popen is not None:
            popen.returncode = exit_code

    def close_queues(self):
        """Close this worker's parent-side queues."""
        for queue in self._queues:
            queue.close()

    @property
    def queues_retired(self) -> bool:
        """Whether confirmed exit and parent queue retirement both completed."""
        return self._queues_retired

    async def retire_queues(self, timeout: float) -> None:
        """Release parent-side writers only after the consumer has exited."""
        if self._queues_retired:
            return
        if self.pid is not None and self.exitcode is None:
            raise RuntimeError("Cannot retire queues before confirmed worker exit")
        self.close_queues()
        # Queue's public API provides neither a bounded feeder join nor a way
        # to break a full pipe after consumer exit. Retire these CPython parent
        # handles explicitly; native queue/race regressions guard this boundary.
        failures = []
        for queue in self._queues:
            try:
                # Queue.close() alone only queues a sentinel behind buffered
                # data. A dead consumer cannot drain a full pipe. Closing its
                # obsolete parent reader releases any blocked feeder write.
                getattr(queue, "_reader").close()
                thread = getattr(queue, "_thread", None)
                if thread is not None:
                    await asyncio.to_thread(thread.join, timeout)
                    if thread.is_alive():
                        raise RuntimeError(
                            f"Queue writer for worker {self.pid} has not exited"
                        )
                getattr(queue, "_writer").close()
            except Exception as error:
                logger.error("Failed to retire worker queue", exc_info=True)
                failures.append(error)
        if failures:
            raise failures[0]
        self._queues_retired = True

    async def stop(self):
        """
        Close the worker's main loop.
        Note that this method should be both multiprocess- and thread-safe.
        """
        await terminate_queue(self._model_updates)
        self.close_queues()
        if self.__executor is not None:
            self.__executor.shutdown()
