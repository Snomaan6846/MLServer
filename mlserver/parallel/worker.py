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
from queue import Full

from ..registry import (
    MultiModelRegistry,
    _LoadOutcome,
    _is_load_interrupted,
    _contains_fatal_group_member,
)
from ..model import MLModel
from ..utils import install_uvloop_event_loop, schedule_with_callback
from ..logging import configure_logger
from ..settings import Settings
from ..metrics import configure_metrics
from ..context import model_context
from ..types import InferenceRequest
from ..env import Environment
from ..errors import ModelNotFound

from .messages import (
    ModelRequestMessage,
    ModelUpdateType,
    ModelUpdateMessage,
    ModelResponseMessage,
    ModelLoadSettlementMessage,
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
        self._zmq_reply_endpoint: str | None = None
        # Populated only inside the child; parent-side spawn owns no sockets.
        self._zmq_resources: tuple[Any, set[Any], set[Task]] | None = None
        if settings.parallel_inference_transport == "zmq":
            from .zmq import create_endpoint

            reply = getattr(responses, "_zmq_reply_endpoint", None)
            if not isinstance(reply, str) or not reply.startswith("ipc://"):
                raise ValueError("ZeroMQ worker requires its pool's reply endpoint")
            self._zmq_reply_endpoint = reply
            self._zmq_request_endpoint = create_endpoint(Path(reply[6:]).parent, "q")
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
        setattr(self._requests, "_on_queue_feeder_error", self._request_feeder_error)
        for queue in self._queues:
            _serialize_connection_close(getattr(queue, "_reader"))
            setattr(queue, "_ignore_epipe", True)

    def _request_feeder_error(self, error: Exception, item: object) -> None:
        # The feeder replaces the object with serialized bytes before writing.
        # Only an original message proves non-delivery.
        if isinstance(item, ModelRequestMessage):
            self._responses.put(
                ModelResponseMessage(id=item.id, exception=WorkerError(error))
            )
        else:
            logger.error("Worker request queue write failed", exc_info=error)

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
        # The compact-FP32 opt-in must match the serving processes:
        # workers can end up serialising responses themselves.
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
        self._model_registry = MultiModelRegistry(
            on_model_load=self._on_worker_load,
            on_model_unload=self._on_worker_unload,
            model_operation_timeout=self._settings.model_operation_timeout,
        )
        self._active = True
        self._poller = select.poll()
        self._poller.register(self._requests._reader, select.POLLIN)
        self._poller.register(self._model_updates._reader, select.POLLIN)

    async def coro_run(self):
        self.__inner_init__()
        # The response feeder runs in this child. A response which cannot be
        # serialized never reaches the frontend to settle its execution.
        setattr(self._responses, "_on_queue_feeder_error", self._response_feeder_error)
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
                return await process_raw_request(self, request)
        try:
            model = await self._model_registry.get_model(
                request.model_name, request.model_version
            )

            method = getattr(model, request.method_name)
            # The frontend's compact_floats state travels through a
            # dedicated field on the envelope — read it here (never
            # from method_kwargs, which flows verbatim to the model
            # method) and scope the ContextVar around the prediction
            # so the codec's compact size gate sees it.
            _compact_token = None
            if request.compact_floats is not None:
                from ..codecs.json import _CompactFloatsFlag

                _compact_token = _CompactFloatsFlag._override.set(
                    request.compact_floats
                )
            try:
                with model_context(model.settings):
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
                if _compact_token is not None:
                    _CompactFloatsFlag._override.reset(_compact_token)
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

    def _response_feeder_error(self, error: Exception, item: object) -> None:
        if isinstance(item, ModelResponseMessage):
            logger.error("Could not serialize worker response", exc_info=error)
            self._responses.put(
                ModelResponseMessage(
                    id=item.id,
                    exception=WorkerError(RuntimeError("Could not serialize response")),
                )
            )
        else:
            logger.error("Worker response queue write failed", exc_info=error)

    async def _process_model_update(
        self, update: ModelUpdateMessage
    ) -> ModelResponseMessage:
        load_cancelled = False
        settlement_pending = False

        def on_load_settlement_registered() -> None:
            nonlocal settlement_pending
            settlement_pending = True

        def on_load_settled(outcome: _LoadOutcome | None) -> None:
            error = None
            interrupted = outcome is None or outcome.interrupted
            if outcome is not None and outcome.error is not None:
                error = WorkerError(
                    outcome.error,
                    deadline_expired=outcome.interrupted,
                )
            self._responses.put(
                ModelLoadSettlementMessage(
                    id=update.settlement_id or update.id,
                    exception=error,
                    interrupted=interrupted,
                    worker_pid=self.pid,
                )
            )

        def on_load_cancel() -> None:
            nonlocal load_cancelled
            load_cancelled = True

        try:
            model_settings = update.model_settings
            if update.update_type == ModelUpdateType.Load:
                await self._model_registry.load(
                    model_settings,
                    True,
                    _on_cancel=on_load_cancel,
                    _on_settlement=on_load_settled,
                    _on_settlement_registered=on_load_settlement_registered,
                )
            elif update.update_type == ModelUpdateType.Unload:
                try:
                    await self._model_registry._unload_exact_version(
                        model_settings, update.rollback
                    )
                except ModelNotFound:
                    # Model not present on worker - idempotent operation
                    pass
            else:
                logger.warning(
                    "Unknown model update message with type %s", update.update_type
                )

            return ModelResponseMessage(id=update.id)
        except (Exception, CancelledError, BaseExceptionGroup) as e:
            # Groups may contain cancellation alongside ordinary errors. Reply
            # for those outcomes, but preserve propagation of fatal exceptions.
            if _contains_fatal_group_member(e):
                raise
            logger.exception(
                "An error occurred processing a model update "
                f"of type '{update.update_type.name}'."
            )
            worker_error = WorkerError(
                e,
                deadline_expired=_is_load_interrupted(e)
                or (load_cancelled and isinstance(e, TimeoutError)),
                settlement_pending=settlement_pending,
            )
            return ModelResponseMessage(id=update.id, exception=worker_error)

    def send_request(
        self,
        request_message: ModelRequestMessage,
        *,
        on_non_delivery: Callable[[], None] | None = None,
    ):
        """
        Send an inference request message to the worker.
        Note that this method should be both multiprocess- and thread-safe.
        """
        try:
            self._requests.put(request_message)
        except Exception as error:
            # Queue.put rejects closed/full queues before appending. A feeder
            # that never started cannot have delivered the request either.
            feeder = getattr(self._requests, "_thread", None)
            if on_non_delivery is not None and (
                isinstance(error, Full)
                or (
                    isinstance(error, ValueError) and getattr(self._requests, "_closed")
                )
                or feeder is None
                or feeder.ident is None
            ):
                on_non_delivery()
            raise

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
