import asyncio
from dataclasses import dataclass, field

from typing import cast, TYPE_CHECKING
from weakref import WeakKeyDictionary, WeakSet
from collections.abc import Awaitable, Callable, Iterator, Sequence
from itertools import cycle
from multiprocessing import Queue
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from asyncio import Future

from ..utils import (
    defer_cancellation,
    generate_uuid,
    schedule_with_callback,
    with_operation_lock,
)
from ..metrics import REGISTRY
from ..inference_lifetime import retain_inference

from .errors import WorkerError, WorkerStop, NoWorkersAvailable
from .worker import Worker
from .logging import logger
from .utils import END_OF_QUEUE, cancel_task
from ..settings import DEFAULT_MODEL_OPERATION_TIMEOUT, DEFAULT_WORKER_START_TIMEOUT
from ..registry import _LoadOutcome
from .messages import (
    Message,
    ModelUpdateMessage,
    ModelUpdateType,
    ModelRequestMessage,
    ModelResponseMessage,
    ModelLoadSettlementMessage,
)
from prometheus_client import Histogram


@dataclass
class DispatchUpdateSettlement:
    """Aggregated results from broadcasting one model update.

    ``primary_error`` is the first non-worker-stop error that the owning pool
    must expose to the caller. ``load_outcome`` is independent: it records the
    aggregate worker-side load result so deferred cancellation can distinguish
    a confirmed failure from an interrupted or successful load.
    ``deferred_loads`` counts outstanding diagnostic observations: workers
    retaining runtime preparation, or stopped workers whose queued results
    still need to drain. Their settlement is delivered separately.
    """

    successes: list[ModelResponseMessage]
    primary_error: BaseException | None = None
    load_outcome: _LoadOutcome | None = None
    deferred_loads: int = 0
    deferred_workers: set[int] = field(default_factory=set)


@dataclass
class _PendingLoadSettlement:
    callback: Callable[[_LoadOutcome], None]
    expected: int | None = None
    expected_workers: set[int] | None = None
    outcomes: list[_LoadOutcome] = field(default_factory=list)
    worker_outcomes: dict[int, _LoadOutcome] = field(default_factory=dict)
    response_ids: set[str] = field(default_factory=set)
    notified: bool = False

    def add(self, message: ModelLoadSettlementMessage) -> None:
        outcome = _LoadOutcome(
            error=message.exception,
            interrupted=message.interrupted,
        )
        if message.worker_pid is None:
            self.outcomes.append(outcome)
        else:
            previous = self.worker_outcomes.get(message.worker_pid)
            # Parent-generated exit notifications must not overwrite a result
            # already received. A confirmed rejection also survives duplicates.
            if previous is None or (
                not outcome.interrupted
                and (previous.error is None or previous.interrupted)
            ):
                self.worker_outcomes[message.worker_pid] = outcome

    @property
    def ready(self) -> bool:
        if self.expected_workers is not None:
            return self.expected_workers.issubset(self.worker_outcomes)
        if self.expected is None:
            return False
        return len(self.outcomes) >= self.expected

    def aggregate(self) -> _LoadOutcome:
        outcomes = list(self.worker_outcomes.values()) + self.outcomes
        confirmed = next(
            (
                outcome
                for outcome in outcomes
                if outcome.error is not None and not outcome.interrupted
            ),
            None,
        )
        if confirmed is not None:
            return confirmed
        interrupted = next(
            (outcome for outcome in outcomes if outcome.interrupted), None
        )
        if interrupted is not None:
            return interrupted
        return _LoadOutcome()


QUEUE_METRIC_NAME = "parallel_request_queue"

if TYPE_CHECKING:
    from .zmq import ParentTransport


class AsyncResponses:
    """Track response waiters independently of accepted execution ownership."""

    def __init__(self) -> None:
        # Registration, retirement and the Queue send decision can run on
        # different caller loops. Publish a worker's terminal outcome atomically
        # with its removal from routing.
        self._lock = RLock()
        self._futures: dict[str, Future[ModelResponseMessage]] = {}
        # A concurrent stop must not retain a waiter its caller already cleared.
        self._worker_stops: WeakSet[Future] = WeakSet()

        # Map each worker to the message IDs whose callers are still waiting.
        # Empty groups stay weakly keyed. Deleting after observing an empty
        # group can erase a request concurrently registered by a foreign loop.
        self._workers_map: WeakKeyDictionary[Worker, set[str]] = WeakKeyDictionary()
        # Map each response waiter back to its selected worker incarnation.
        self._futures_map: dict[str, Worker] = {}

        self.parallel_request_queue_size = self._get_or_create_metric()

    def _get_or_create_metric(self) -> Histogram:
        if QUEUE_METRIC_NAME in REGISTRY:
            return REGISTRY[QUEUE_METRIC_NAME]  # type: ignore

        return Histogram(
            QUEUE_METRIC_NAME,
            "Number of registered response waiters at scheduling time, including "
            "model updates.",
            registry=REGISTRY,
        )

    async def schedule_and_wait(
        self, message: Message, worker: Worker
    ) -> ModelResponseMessage:
        """
        Schedule a response and wait until it gets resolved.
        """
        message_id = message.id
        self._schedule(message, worker)
        return await self._wait(message_id)

    def _schedule(self, message: Message, worker: Worker) -> Future:
        """
        Schedule a response to be resolved in the future.
        """
        with self._lock:
            loop = asyncio.get_running_loop()
            future = loop.create_future()
            message_id = message.id
            self._futures[message_id] = future

            # Register the response waiter with its selected worker.
            self._track_message(message, worker)

            # Observe response waiters, including model updates, at scheduling time.
            in_flight_count = len(self._futures)
        self.parallel_request_queue_size.observe(in_flight_count)

        return future

    def _track_message(self, message: Message, worker: Worker) -> None:
        self._futures_map[message.id] = worker
        messages = self._workers_map.get(worker)
        if messages is None:
            messages = self._workers_map.setdefault(worker, set())
        messages.add(message.id)

    async def _wait(self, message_id: str) -> ModelResponseMessage:
        future = self._futures[message_id]

        try:
            response_message = await future
            return response_message
        finally:
            self._clear_message(message_id)

    def _clear_message(self, message_id: str) -> None:
        with self._lock:
            self._worker_stops.discard(self._futures[message_id])
            del self._futures[message_id]
            worker = self._futures_map.pop(message_id)
            messages = self._workers_map[worker]
            messages.remove(message_id)

    def resolve(self, response: ModelResponseMessage):
        """
        Resolve a previously scheduled response future.
        """
        message_id = response.id
        future = self._futures.get(message_id)
        if future is None or future.done():
            # Future already cancelled and cleared (e.g. worker crashed after
            # sending its response) — nothing left to resolve
            return

        # NOTE: Use call_soon_threadsafe to cover cases where `model.predict()`
        # (or other methods) get called from a separate thread (and a separate
        # AsyncIO loop)
        loop = future.get_loop()
        loop.call_soon_threadsafe(self._complete, future, response)

    @staticmethod
    def _complete(
        future: Future[ModelResponseMessage], response: ModelResponseMessage
    ) -> None:
        # Cancellation can run after resolve() schedules this callback. Check
        # at completion time, not only when the response first arrives.
        if future.done():
            return
        if response.exception:
            future.set_exception(response.exception)
        else:
            future.set_result(response)

    @staticmethod
    def _fail(future: Future[ModelResponseMessage], error: BaseException) -> None:
        if not future.done():
            future.set_exception(error)

    def fail_all(self, error: BaseException) -> None:
        """Wake inference waiters if the optional response transport fails."""
        for future in list(self._futures.values()):
            future.get_loop().call_soon_threadsafe(self._fail, future, error)

    def cancel(self, worker: Worker, exit_code: int):
        """
        Fail the response waiters assigned to a worker.
        """
        with self._lock:
            self._cancel(worker, exit_code)

    def _cancel(self, worker: Worker, exit_code: int) -> None:
        in_flight = self._workers_map.get(worker, set())
        if in_flight:
            logger.info(
                f"Cancelling {len(in_flight)} in-flight requests for "
                f"worker {worker.pid} which died unexpectedly with "
                f"exit code {exit_code}..."
            )
        # Foreign-loop waiters can clear entries as callbacks are delivered.
        for message_id in list(in_flight):
            err = WorkerStop(exit_code)
            future = self._futures.get(message_id)
            if future is None:
                continue
            # Publish assignment before queueing completion on the caller loop.
            # The Queue send guard must preserve this pending terminal outcome.
            self._worker_stops.add(future)
            loop = future.get_loop()
            loop.call_soon_threadsafe(self._fail, future, err)


class Dispatcher:
    def __init__(
        self,
        workers: dict[int, Worker],
        responses: Queue,
        model_operation_timeout: float = DEFAULT_MODEL_OPERATION_TIMEOUT,
        worker_start_timeout: float = DEFAULT_WORKER_START_TIMEOUT,
    ):
        self._responses = responses
        self._workers = workers
        self._model_operation_timeout = model_operation_timeout
        self._worker_start_timeout = worker_start_timeout
        self._ready_workers = dict(workers)
        self._workers_round_robin = self._reset_round_robin()
        self._worker_starting_lock = asyncio.Lock()
        self._active = False
        self._process_responses_task: asyncio.Task | None = None
        self._executor = ThreadPoolExecutor()
        self._async_responses = AsyncResponses()
        self._transport: ParentTransport | None = None
        self._executions: dict[str, tuple[Worker, Callable[[], None]]] = {}
        # The normal update response can settle before a worker's retained
        # model.load() task. These short-lived correlations deliver that final
        # outcome without making transport state the registry's diagnostic
        # authority.
        self._pending_load_settlements: dict[str, _PendingLoadSettlement] = {}
        # Ordinary update waiters can be failed by worker revocation before
        # their queued replies are read. Retain only observed load reply IDs
        # so their runtime outcomes still reach the same diagnostic owner.
        self._load_responses: dict[str, tuple[str, int]] = {}

    @property
    def has_ready_workers(self) -> bool:
        """Read routing eligibility without selecting a worker."""
        return bool(self._ready_workers) and (
            self._transport is None or self._transport.can_send
        )

    def _reset_round_robin(self) -> Iterator[int]:
        worker_pids = list(self._ready_workers.keys())
        self._workers_round_robin = cycle(worker_pids)
        return self._workers_round_robin

    @with_operation_lock(lambda self, *args, **kwargs: self._worker_starting_lock)
    @defer_cancellation(lambda self, *args, **kwargs: self._worker_start_timeout)
    async def on_worker_start(
        self,
        worker: Worker,
        init_coro: Awaitable[None] | None = None,
    ):
        """
        Handler for workers who have just started but are still not ready to
        receive traffic. Holds the lock throughout init_coro (Phase 1/2 model
        replay) so no concurrent dispatch_update can reach the worker in an
        inconsistent state during initialization.
        """
        self._workers[worker.pid] = worker  # type: ignore
        if init_coro is not None:
            await init_coro

    def on_worker_ready(self, worker: Worker):
        """
        Handler for workers who are now ready to receive traffic.
        """
        with self._async_responses._lock:
            self._ready_workers[worker.pid] = worker  # type: ignore
            self._reset_round_robin()

    def pause_routing(self) -> dict[int, Worker]:
        """Withdraw routing atomically with foreign-loop worker selection."""
        with self._async_responses._lock:
            workers = dict(self._ready_workers)
            self._ready_workers.clear()
            self._reset_round_robin()
            return workers

    def revoke_worker(self, worker: Worker, exit_code: int) -> None:
        """Remove a worker from routing without settling deferred loads."""
        pid = worker.pid
        with self._async_responses._lock:
            if pid is not None and self._workers.get(pid) is worker:
                del self._workers[pid]
            if pid is not None and self._ready_workers.get(pid) is worker:
                del self._ready_workers[pid]
            self._reset_round_robin()
            self._async_responses.cancel(worker, exit_code)
        # Transport retirement can invoke callbacks. Terminal outcomes are
        # already published, and no cross-loop bookkeeping lock is held here.
        if self._transport is not None and pid is not None:
            self._transport.forget_worker(worker, exit_code)

    def on_worker_stop(self, worker: Worker, exit_code: int):
        """
        Retire a confirmed worker exit from routing and fail its response waiters.
        The exit also settles accepted executions assigned to this incarnation.

        Process exit does not mean its queued responses have been consumed.
        Retire deferred obligations only after the reader reaches the marker
        placed behind those responses. Pool shutdown drains the whole channel.
        """
        pid = worker.pid
        try:
            self.revoke_worker(worker, exit_code)
        finally:
            self.confirm_worker_exit(worker)
            if pid is not None:
                self.retire_worker_load_settlements(pid)

    def confirm_worker_exit(self, worker: Worker) -> None:
        for message_id, (owner, _) in list(self._executions.items()):
            if owner is worker:
                self._finish_execution(message_id)

    def _finish_execution(self, message_id: str) -> None:
        execution = self._executions.pop(message_id, None)
        if execution is not None:
            execution[1]()

    def retire_worker_load_settlements(self, worker_pid: int) -> None:
        """After confirmed exit, enqueue retirement behind queued results."""
        for settlement_id, pending in list(self._pending_load_settlements.items()):
            if (
                pending.expected_workers is not None
                and worker_pid not in pending.expected_workers
            ):
                continue
            # Reuse the settlement channel as an ordered exit marker. Its
            # original update ID cannot retire a new incarnation's load,
            # even if that process reuses the same PID.
            self._responses.put(
                ModelLoadSettlementMessage(
                    id=settlement_id, worker_pid=worker_pid, interrupted=True
                )
            )

    def start(self):
        self._active = True
        reply = getattr(self._responses, "_zmq_reply_endpoint", None)
        if reply is not None and self._transport is None:
            from .zmq import ParentTransport

            self._transport = ParentTransport(reply)
        if self._transport is not None:
            self._transport.start(
                self._resolve_response, self._async_responses.fail_all
            )
        self._process_responses_task = schedule_with_callback(
            self._process_responses(), self._process_responses_cb
        )

    def _process_responses_cb(self, process_responses):
        try:
            process_responses.result()
        except asyncio.CancelledError:
            # NOTE: The response loop was cancelled from the outside, so don't
            # restart
            return
        except Exception:
            if not self._active:
                # A failure already queued when close started must not create
                # a new reader after its executor has been shut down.
                return
            logger.exception("Response processing loop crashed. Restarting the loop...")
            # If process loop crashed, restart it
            self.start()

    async def _process_responses(self):
        logger.debug("Starting response processing loop...")
        loop = asyncio.get_running_loop()
        # Shutdown disables restart via _active, but the reader must continue
        # through queued results until the terminal sentinel is consumed.
        while True:
            response = await loop.run_in_executor(self._executor, self._responses.get)

            # If the queue gets terminated, detect the "sentinel value" and
            # stop reading
            if response is END_OF_QUEUE:
                return

            self._resolve_response(response)

    def _resolve_response(
        self, response: ModelResponseMessage | ModelLoadSettlementMessage
    ) -> None:
        if isinstance(response, ModelLoadSettlementMessage):
            self._resolve_load_settlement(response)
        else:
            self._finish_execution(response.id)
            load = self._load_responses.pop(response.id, None)
            if load is not None:
                settlement_id, worker_pid = load
                pending = self._pending_load_settlements.get(settlement_id)
                if pending is not None:
                    pending.response_ids.discard(response.id)
                    error = response.exception
                    if not (
                        isinstance(error, WorkerError) and error._settlement_pending
                    ):
                        self._resolve_load_settlement(
                            ModelLoadSettlementMessage(
                                id=settlement_id,
                                worker_pid=worker_pid,
                                exception=error,
                                interrupted=(
                                    isinstance(error, asyncio.CancelledError)
                                    or getattr(error, "_interrupted", False)
                                ),
                            )
                        )
            self._async_responses.resolve(response)

    def register_load_settlement(
        self, settlement_id: str, callback: Callable[[_LoadOutcome], None]
    ) -> None:
        self._pending_load_settlements[settlement_id] = _PendingLoadSettlement(
            callback=callback
        )

    def configure_load_settlement(
        self,
        settlement_id: str,
        expected: int,
        workers: set[int] | None = None,
    ) -> None:
        pending = self._pending_load_settlements.get(settlement_id)
        if pending is None:
            return
        if expected <= 0:
            self.forget_load_settlement(settlement_id)
            return
        if workers is not None:
            pending.expected_workers = set(workers)
        else:
            pending.expected = expected
        self._finish_load_settlement(settlement_id, pending)

    def forget_load_settlement(self, settlement_id: str) -> None:
        pending = self._pending_load_settlements.pop(settlement_id, None)
        if pending is not None:
            for response_id in pending.response_ids:
                self._load_responses.pop(response_id, None)

    def invalidate_load_settlements(self) -> None:
        """Preserve received outcomes and interrupt missing ones at terminal close."""
        for settlement_id, pending in list(self._pending_load_settlements.items()):
            if pending.expected_workers is not None:
                for worker_pid in pending.expected_workers:
                    pending.worker_outcomes.setdefault(
                        worker_pid, _LoadOutcome(interrupted=True)
                    )
            else:
                if not pending.outcomes:
                    pending.outcomes.append(_LoadOutcome(interrupted=True))
                pending.expected = len(pending.outcomes)
            self._finish_load_settlement(settlement_id, pending)

    def _resolve_load_settlement(self, message: ModelLoadSettlementMessage) -> None:
        pending = self._pending_load_settlements.get(message.id)
        if pending is None:
            return
        pending.add(message)
        self._finish_load_settlement(message.id, pending)

    def _finish_load_settlement(
        self, settlement_id: str, pending: _PendingLoadSettlement
    ) -> None:
        if self._pending_load_settlements.get(settlement_id) is not pending:
            return
        outcome = pending.aggregate()
        if pending.ready:
            self.forget_load_settlement(settlement_id)
        elif (
            (pending.expected is None and pending.expected_workers is None)
            or outcome.error is None
            or outcome.interrupted
        ):
            return
        # A confirmed rejection is final for diagnostics, independently of
        # remaining worker obligations. Keep those tracked until all settle.
        if pending.notified:
            return
        pending.notified = True
        try:
            pending.callback(outcome)
        except Exception:
            logger.exception("Deferred model-load settlement callback failed")

    async def dispatch_request(
        self, request_message: ModelRequestMessage
    ) -> ModelResponseMessage:
        worker, pid = self._get_worker()
        message_id = request_message.id
        future = self._async_responses._schedule(request_message, worker)
        release = retain_inference()
        if release is not None:
            self._executions[message_id] = (worker, release)
        try:
            if self._transport is None:
                # Exit may race registration from a foreign loop. Once both
                # owners are registered, a later exit sees this execution.
                with self._async_responses._lock:
                    if self._workers.get(pid) is not worker:
                        self._finish_execution(message_id)
                        if future not in self._async_responses._worker_stops:
                            raise NoWorkersAvailable()
                    elif release is None:
                        worker.send_request(request_message)
                    else:
                        worker.send_request(
                            request_message,
                            on_non_delivery=lambda: self._finish_execution(message_id),
                        )
            elif release is None:
                await self._transport.send(worker, request_message)
            else:
                await self._transport.send(
                    worker,
                    request_message,
                    on_non_delivery=lambda: self._finish_execution(message_id),
                )
        except BaseException:
            if not future.cancel() and not future.cancelled():
                future.exception()
            self._async_responses._clear_message(message_id)
            raise
        return await self._async_responses._wait(message_id)

    def _get_worker(self) -> tuple[Worker, int]:
        """
        Get next available worker.
        By default, this is just a round-robin through all the workers.
        """
        with self._async_responses._lock:
            try:
                worker_pid = next(self._workers_round_robin)
            except StopIteration:
                raise NoWorkersAvailable() from None
            return self._ready_workers[worker_pid], worker_pid

    @with_operation_lock(lambda self, *args, **kwargs: self._worker_starting_lock)
    @defer_cancellation(lambda self, *args, **kwargs: self._model_operation_timeout)
    async def dispatch_update(
        self, model_update: ModelUpdateMessage
    ) -> DispatchUpdateSettlement:
        """Broadcast an update and return all outcomes in one settlement.

        Worker dispatch errors are returned rather than raised so callers that
        must continue observing the broadcast after cancellation can inspect
        the final worker results. The owning pool re-raises ``primary_error``
        for the normal caller path.
        """
        # Dispatch to all workers concurrently and wait for results
        # to ensure state is properly maintained
        worker_items = list(self._workers.items())
        results = await asyncio.gather(
            *[
                self.dispatch_update_to_worker(worker, model_update)
                for _, worker in worker_items
            ],
            return_exceptions=True,
        )
        non_stop = None
        successes = []
        for r in results:
            if isinstance(r, ModelResponseMessage):
                successes.append(r)
            elif not isinstance(r, WorkerStop):
                non_stop = non_stop or r

        load_outcome = self._load_outcome(
            model_update, results, has_non_stop=non_stop is not None
        )
        # Exit/shutdown revocation can replace an unread interrupted reply
        # with WorkerStop. It does not prove that no preparation was retained.
        # Keep that worker observed until its queued result or exit marker is
        # consumed (or channel shutdown invalidates the observation).
        deferred_workers = {
            worker_items[index][0]
            for index, result in enumerate(results)
            if model_update.update_type == ModelUpdateType.Load
            and (
                isinstance(result, WorkerStop)
                or (isinstance(result, WorkerError) and result._settlement_pending)
            )
        }
        deferred_loads = len(deferred_workers)

        # Preserve the first non-stop error for the owner to raise, while also
        # returning the complete load outcome for deferred cancellation handling.
        if non_stop:
            return DispatchUpdateSettlement(
                successes=successes,
                primary_error=non_stop,
                load_outcome=load_outcome,
                deferred_loads=deferred_loads,
                deferred_workers=deferred_workers,
            )
        # If every worker stopped without returning a successful response, a
        # load cannot establish model state and must fail so the caller can
        # roll back. Unload remains successful because the desired state is
        # already removal.
        if not successes and model_update.update_type == ModelUpdateType.Load:
            return DispatchUpdateSettlement(
                successes=successes,
                primary_error=NoWorkersAvailable(),
                load_outcome=load_outcome,
                deferred_loads=deferred_loads,
                deferred_workers=deferred_workers,
            )

        # If at least one result is a success, this means any workers that crashed
        # will properly recover on replay
        return DispatchUpdateSettlement(
            successes=cast(list[ModelResponseMessage], successes),
            load_outcome=load_outcome,
            deferred_loads=deferred_loads,
            deferred_workers=deferred_workers,
        )

    @staticmethod
    def _load_outcome(
        model_update: ModelUpdateMessage,
        results: Sequence[object],
        *,
        has_non_stop: bool,
    ) -> _LoadOutcome | None:
        if model_update.update_type != ModelUpdateType.Load:
            return None

        worker_errors = [
            result for result in results if isinstance(result, WorkerError)
        ]
        confirmed = next(
            (error for error in worker_errors if not error._interrupted), None
        )
        if confirmed is not None:
            return _LoadOutcome(error=confirmed)

        interrupted = next(
            (error for error in worker_errors if error._interrupted), None
        )
        if interrupted is not None:
            return _LoadOutcome(error=interrupted, interrupted=True)

        if not has_non_stop and any(
            isinstance(result, ModelResponseMessage) for result in results
        ):
            return _LoadOutcome()

        # A worker stop or transport exception does not prove that the runtime
        # rejected the model. Keep the outcome uncertain for diagnostics.
        return _LoadOutcome(interrupted=True)

    async def dispatch_update_to_worker(
        self, worker: Worker, model_update: ModelUpdateMessage
    ) -> ModelResponseMessage:
        # NOTE: Need to rewrite the UUID to ensure each worker sends back a
        # unique result
        worker_update = model_update.copy()
        worker_update.id = generate_uuid()
        # Worker response IDs are per-worker so normal replies cannot collide.
        # Retain the broadcast ID separately for a deferred load settlement,
        # which is emitted after the normal response has already completed.
        worker_update.settlement_id = model_update.settlement_id or model_update.id
        pending = self._pending_load_settlements.get(worker_update.settlement_id)
        if (
            model_update.update_type == ModelUpdateType.Load
            and pending is not None
            and worker.pid is not None
        ):
            pending.response_ids.add(worker_update.id)
            self._load_responses[worker_update.id] = (
                worker_update.settlement_id,
                worker.pid,
            )
        worker.send_update(worker_update)
        return await self._async_responses.schedule_and_wait(worker_update, worker)

    async def stop(self, timeout: float = 5):
        self._active = False
        self.pause_routing()
        failures: list[BaseException] = []
        if self._transport is not None:
            try:
                await self._transport.close()
            except (Exception, asyncio.CancelledError) as error:
                failures.append(error)
        if self._process_responses_task is not None:
            try:
                if not self._process_responses_task.done():
                    # Wake a blocked reader in every case. Only outstanding
                    # load observations require draining queued responses;
                    # otherwise retain immediate reader cancellation.
                    self._responses.put(END_OF_QUEUE)
                    if self._pending_load_settlements:
                        await asyncio.wait_for(
                            asyncio.shield(self._process_responses_task), timeout
                        )
            except (Exception, asyncio.CancelledError) as error:
                failures.append(error)
            finally:
                try:
                    await cancel_task(self._process_responses_task)
                except (Exception, asyncio.CancelledError) as error:
                    failures.append(error)
        # A killed writer can leave a broken queue. A drain deadline cancels
        # the coroutine, but not its native Queue.get(); retain the bounded
        # thread join and report incomplete cleanup rather than blocking here.
        self._executor.shutdown(wait=False)
        for thread in self._executor._threads:
            await asyncio.to_thread(thread.join, timeout)
            if thread.is_alive():
                failures.append(
                    RuntimeError(
                        "Response reader did not exit; "
                        "dispatcher resources remain owned"
                    )
                )
        # Reception has drained or been stopped after a cleanup failure.
        # Preserve confirmed results consumed during the drain and mark only
        # unanswered obligations interrupted.
        self.invalidate_load_settlements()
        if failures:
            raise failures[0]
