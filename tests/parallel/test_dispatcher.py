import pytest
import asyncio
from unittest.mock import Mock
from threading import Event
from typing import cast

from mlserver.types import InferenceResponse
from mlserver.parallel.errors import WorkerError, WorkerStop, NoWorkersAvailable
from mlserver.parallel.dispatcher import Dispatcher
from mlserver.parallel.messages import (
    ModelResponseMessage,
    ModelLoadSettlementMessage,
    ModelUpdateMessage,
    ModelRequestMessage,
)
from mlserver.parallel.worker import Worker
from mlserver.parallel.pool import InferencePool
from mlserver.parallel.utils import terminate_queue
from mlserver.settings import Settings


async def test_on_worker_stop(dispatcher: Dispatcher):
    worker = list(dispatcher._workers.values())[0]
    await worker.stop()
    dispatcher.on_worker_stop(worker, 255)

    assert worker.pid not in dispatcher._workers
    # Ensure worker is no longer in round robin rotation
    workers_count = len(dispatcher._workers)
    for _ in range(workers_count + 1):
        worker_pid = next(dispatcher._workers_round_robin)
        assert worker_pid != worker.pid


async def test_dispatch(
    dispatcher: Dispatcher,
    load_message: ModelUpdateMessage,
    inference_request_message: ModelRequestMessage,
):
    settlement = await dispatcher.dispatch_update(load_message)
    assert settlement.primary_error is None
    response_message = await dispatcher.dispatch_request(inference_request_message)

    assert response_message.exception is None
    inference_response = response_message.return_value
    assert isinstance(inference_response, InferenceResponse)
    assert len(inference_response.outputs) > 0


async def test_dispatch_request_no_ready_workers(
    dispatcher: Dispatcher,
    inference_request_message: ModelRequestMessage,
):
    dispatcher._ready_workers.clear()
    dispatcher._reset_round_robin()

    with pytest.raises(NoWorkersAvailable):
        await dispatcher.dispatch_request(inference_request_message)


@pytest.mark.parametrize("transition", ["stop", "recovery"])
async def test_routing_clear_is_atomic_with_foreign_selection(
    monkeypatch, load_message, transition
):
    # Purpose: A foreign-loop prediction may select a worker while the owner
    # loop withdraws routing for shutdown or model-update recovery.
    # Expect: Selection observes one complete routing snapshot, never a PID
    # whose dictionary entry has disappeared; later selections are rejected.
    # Method: Hold selection between the round-robin step and worker lookup.
    # A second thread starts the real transition. Observe either completion
    # or lock contention before releasing selection, so ordering uses barriers.
    worker = cast(Worker, Mock(spec=Worker, pid=42))
    dispatcher = Dispatcher({42: worker}, Mock())
    selected, release, contended = Event(), Event(), Event()
    lock = dispatcher._async_responses._lock

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(False):
                contended.set()
                lock.acquire()
            return self

        def __exit__(self, *args):
            lock.release()

    class PausedSelection:
        def __next__(self):
            selected.set()
            assert release.wait(5), "Selection was not released"
            return 42

    monkeypatch.setattr(dispatcher._async_responses, "_lock", ObservedLock())
    monkeypatch.setattr(dispatcher, "_workers_round_robin", PausedSelection())

    async def change_routing():
        if transition == "stop":
            await dispatcher.stop()
        else:
            # Pool construction owns no native resources until start(). Only
            # the real recovery handoff is needed to withdraw routing here.
            pool = InferencePool(Settings())
            pool._owned_dispatcher = dispatcher

            async def settled_recovery(*args):
                pass

            # Exercise the actual routing handoff without delivering model
            # updates to the Worker double or starting native resources.
            monkeypatch.setattr(pool, "_recover_update", settled_recovery)
            dispatch = asyncio.get_running_loop().create_future()
            dispatch.set_result(None)
            pool._begin_recovery(dispatch, load_message)
            assert pool._recovery_task is not None
            await pool._recovery_task

    selection = asyncio.create_task(asyncio.to_thread(dispatcher._get_worker))
    change = observation = None
    try:
        assert await asyncio.to_thread(selected.wait, 5)
        change = asyncio.create_task(
            asyncio.to_thread(lambda: asyncio.run(change_routing()))
        )
        observation = asyncio.create_task(asyncio.to_thread(contended.wait, 5))
        done, _ = await asyncio.wait(
            (change, observation), timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        assert done, "Routing transition did not reach its synchronization boundary"
        release.set()
        assert await asyncio.wait_for(selection, 5) == (worker, 42)
        await asyncio.wait_for(change, 5)
        with pytest.raises(NoWorkersAvailable):
            dispatcher._get_worker()
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (selection, change, observation) if task is not None),
            return_exceptions=True,
        )
        await dispatcher.stop()


async def test_dispatch_update_load_no_workers(
    responses,
    load_message: ModelUpdateMessage,
):
    dispatcher = Dispatcher({}, responses)
    dispatcher.start()
    try:
        settlement = await dispatcher.dispatch_update(load_message)
        assert isinstance(settlement.primary_error, NoWorkersAvailable)
    finally:
        await terminate_queue(responses)
        await dispatcher.stop()


async def test_cancel(dispatcher: Dispatcher, inference_request_message):
    worker = list(dispatcher._workers.values())[0]
    async_responses = dispatcher._async_responses
    async_responses._schedule(inference_request_message, worker)

    exit_code = 234
    async_responses.cancel(worker, exit_code)

    with pytest.raises(WorkerStop) as err:
        await async_responses._wait(inference_request_message.id)

    assert str(exit_code) in str(err)


async def test_response_loop_restarts_after_unexpected_error(dispatcher, mocker):
    process_responses = asyncio.get_running_loop().create_future()
    process_responses.set_exception(RuntimeError("response loop failed"))
    start = mocker.patch.object(dispatcher, "start")

    dispatcher._process_responses_cb(process_responses)

    start.assert_called_once_with()


async def test_response_loop_does_not_restart_after_cancellation(dispatcher, mocker):
    process_responses = asyncio.get_running_loop().create_future()
    process_responses.cancel()
    start = mocker.patch.object(dispatcher, "start")

    dispatcher._process_responses_cb(process_responses)

    start.assert_not_called()


async def test_readiness_observes_workers_without_advancing_routing(responses):
    first = cast(Worker, Mock(spec=Worker, pid=1234))
    second = cast(Worker, Mock(spec=Worker, pid=5678))
    dispatcher = Dispatcher({}, responses)
    assert not dispatcher.has_ready_workers
    dispatcher.on_worker_ready(first)
    dispatcher.on_worker_ready(second)
    for worker in (first, second):
        assert dispatcher.has_ready_workers
        assert dispatcher._get_worker() == (worker, worker.pid)
    dispatcher.on_worker_stop(first, 0)
    assert dispatcher.has_ready_workers
    assert dispatcher._get_worker() == (second, second.pid)
    dispatcher.on_worker_stop(second, 0)
    assert not dispatcher.has_ready_workers


async def test_dispatch_update_waits_for_worker_start(
    responses,
    load_message: ModelUpdateMessage,
    mocker,
):
    dispatcher = Dispatcher({}, responses)
    worker_pid = 1234
    worker = cast(Worker, Mock(spec=Worker, pid=worker_pid))
    dispatcher._workers[worker_pid] = worker
    init_started = asyncio.Event()
    release_init = asyncio.Event()

    async def init_worker():
        init_started.set()
        await release_init.wait()

    async def dispatch_to_worker(_worker, _message):
        return ModelResponseMessage()

    mocker.patch.object(
        dispatcher, "dispatch_update_to_worker", side_effect=dispatch_to_worker
    )

    start_task = asyncio.create_task(dispatcher.on_worker_start(worker, init_worker()))
    await init_started.wait()

    update_task = asyncio.create_task(dispatcher.dispatch_update(load_message))
    await asyncio.sleep(0)
    assert not update_task.done()

    release_init.set()
    await asyncio.gather(start_task, update_task)


async def test_dispatch_update_serializes_updates(
    responses,
    load_message: ModelUpdateMessage,
    mocker,
):
    worker_pid = 1234
    worker = cast(Worker, Mock(spec=Worker, pid=worker_pid))
    dispatcher = Dispatcher({worker_pid: worker}, responses)
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()

    async def dispatch_to_worker(_worker, _message):
        dispatch_started.set()
        await release_dispatch.wait()
        return ModelResponseMessage()

    mocker.patch.object(
        dispatcher, "dispatch_update_to_worker", side_effect=dispatch_to_worker
    )

    first_update = asyncio.create_task(dispatcher.dispatch_update(load_message))
    await dispatch_started.wait()
    second_update = asyncio.create_task(dispatcher.dispatch_update(load_message))
    await asyncio.sleep(0)

    assert not second_update.done()
    release_dispatch.set()
    await asyncio.gather(first_update, second_update)


@pytest.mark.parametrize(
    "second_reply, confirmed",
    [
        (ModelResponseMessage(), False),
        (WorkerError(TimeoutError()), True),
        (WorkerError(asyncio.CancelledError()), False),
        (WorkerError(ValueError("load failed")), True),
    ],
)
async def test_dispatch_update_returns_non_worker_error(
    responses,
    load_message: ModelUpdateMessage,
    mocker,
    second_reply,
    confirmed,
):
    first_pid = 1234
    second_pid = 5678
    first_worker = cast(Worker, Mock(spec=Worker, pid=first_pid))
    second_worker = cast(Worker, Mock(spec=Worker, pid=second_pid))
    dispatcher = Dispatcher(
        {first_pid: first_worker, second_pid: second_worker}, responses
    )
    mocker.patch.object(
        dispatcher,
        "dispatch_update_to_worker",
        side_effect=[RuntimeError("update failed"), second_reply],
    )

    settlement = await dispatcher.dispatch_update(load_message)
    assert isinstance(settlement.primary_error, RuntimeError)
    assert settlement.primary_error.args == ("update failed",)
    if confirmed:
        assert settlement.load_outcome is not None
        assert settlement.load_outcome.error is second_reply
        assert not settlement.load_outcome.interrupted
    else:
        assert settlement.load_outcome is not None
        assert settlement.load_outcome.interrupted


async def test_load_failure_is_scoped_to_one_broadcast(
    responses, load_message, unload_message, mocker
):
    pid = 1234
    worker = cast(Worker, Mock(spec=Worker, pid=pid))
    dispatcher = Dispatcher({pid: worker}, responses)
    failure = WorkerError(ValueError("worker update failed"))
    success = ModelResponseMessage()
    mocker.patch.object(
        dispatcher, "dispatch_update_to_worker", side_effect=[failure, success, failure]
    )

    settlement = await dispatcher.dispatch_update(load_message)
    assert settlement.primary_error is failure
    assert settlement.load_outcome is not None
    assert settlement.load_outcome.error is failure
    assert not settlement.load_outcome.interrupted

    settlement = await dispatcher.dispatch_update(load_message)
    assert settlement.successes == [success]
    assert settlement.primary_error is None
    assert settlement.load_outcome is not None
    assert settlement.load_outcome.error is None
    assert not settlement.load_outcome.interrupted

    settlement = await dispatcher.dispatch_update(unload_message)
    assert settlement.primary_error is failure
    assert settlement.load_outcome is None


async def test_deferred_load_settlement_is_buffered_and_aggregated(
    responses,
):
    dispatcher = Dispatcher({}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)

    dispatcher._resolve_response(
        ModelLoadSettlementMessage(
            id="broadcast",
            interrupted=True,
        )
    )
    assert observed == []

    dispatcher._resolve_response(
        ModelLoadSettlementMessage(
            id="broadcast",
            exception=WorkerError(ValueError("late load failed")),
        )
    )
    dispatcher.configure_load_settlement("broadcast", expected=2)

    assert len(observed) == 1
    assert observed[0].error is not None
    assert not observed[0].interrupted


async def test_worker_exit_retires_deferred_load_obligation(responses):
    first = cast(Worker, Mock(spec=Worker, pid=101))
    second = cast(Worker, Mock(spec=Worker, pid=202))
    dispatcher = Dispatcher({101: first, 202: second}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)

    # The worker can exit before the aggregate dispatch has configured the
    # expected worker set. Its retirement must be retained for that later
    # configuration rather than leaving the observer pending forever.
    dispatcher.on_worker_stop(second, 1)

    dispatcher._resolve_response(
        ModelLoadSettlementMessage(
            id="broadcast",
            worker_pid=101,
            exception=WorkerError(ValueError("late load failed")),
        )
    )
    assert observed == []

    dispatcher.configure_load_settlement("broadcast", 2, {101, 202})

    assert len(observed) == 1
    assert observed[0].error is not None
    assert not observed[0].interrupted


async def test_worker_exit_preserves_received_deferred_load_failure(responses):
    worker = cast(Worker, Mock(spec=Worker, pid=101))
    dispatcher = Dispatcher({101: worker}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)
    failure = WorkerError(ValueError("late load failed"))

    # The worker can report its confirmed result before the aggregate dispatch
    # has configured the expected worker set. Its later retirement must not
    # replace that result with an interrupted outcome.
    dispatcher._resolve_response(
        ModelLoadSettlementMessage(
            id="broadcast",
            worker_pid=101,
            exception=failure,
        )
    )
    dispatcher.on_worker_stop(worker, 1)
    dispatcher.configure_load_settlement("broadcast", 1, {101})

    assert len(observed) == 1
    assert observed[0].error is failure
    assert not observed[0].interrupted


@pytest.mark.parametrize("configure_at", ["before-exit", "before-read", "after-read"])
@pytest.mark.parametrize("outcome", ["failure", "success", "interrupted"])
async def test_worker_exit_drains_queued_settlement(responses, configure_at, outcome):
    worker = cast(Worker, Mock(spec=Worker, pid=101))
    dispatcher = Dispatcher({101: worker}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)
    if configure_at == "before-exit":
        dispatcher.configure_load_settlement("broadcast", 1, {101})
    failure = WorkerError(ValueError("rejected before exit"))
    # The process has sent its final response, but the parent reader has not
    # consumed it when the exit notification arrives.
    responses.put(
        ModelLoadSettlementMessage(
            id="broadcast",
            worker_pid=101,
            exception=failure if outcome == "failure" else None,
            interrupted=outcome == "interrupted",
        )
    )
    dispatcher.on_worker_stop(worker, 1)
    assert observed == []
    if configure_at == "before-read":
        dispatcher.configure_load_settlement("broadcast", 1, {101})
    dispatcher.start()
    try:
        if configure_at == "after-read":
            await terminate_queue(responses)
            await asyncio.wait_for(dispatcher._process_responses_task, 5)
            assert observed == []
            dispatcher.configure_load_settlement("broadcast", 1, {101})
        await asyncio.wait_for(dispatcher.stop(), 5)
        assert len(observed) == 1
        assert bool(observed[0].error) == (outcome == "failure")
        assert observed[0].interrupted == (outcome == "interrupted")
        assert not dispatcher._pending_load_settlements
    finally:
        await dispatcher.stop()


async def test_exit_marker_does_not_retire_a_new_incarnation(responses):
    worker = cast(Worker, Mock(spec=Worker, pid=101))
    dispatcher = Dispatcher({101: worker}, responses)
    old, new = [], []
    retired = asyncio.Event()

    def settled(outcome):
        old.append(outcome)
        retired.set()

    dispatcher.register_load_settlement("old", settled)
    dispatcher.configure_load_settlement("old", 1, {101})
    dispatcher.on_worker_stop(worker, 1)
    dispatcher.register_load_settlement("new", new.append)
    dispatcher.configure_load_settlement("new", 1, {101})
    dispatcher.start()
    try:
        await asyncio.wait_for(retired.wait(), 5)
        assert len(old) == 1 and old[0].interrupted
        assert new == []
        assert "new" in dispatcher._pending_load_settlements
    finally:
        await dispatcher.stop()


@pytest.mark.parametrize("configure_first", [False, True])
@pytest.mark.parametrize("remaining", ["success", "failure", "exit", "close"])
async def test_deferred_failure_notifies_before_remaining_worker(
    responses, configure_first, remaining
):
    worker = cast(Worker, Mock(spec=Worker, pid=202))
    dispatcher = Dispatcher({202: worker}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)
    if configure_first:
        dispatcher.configure_load_settlement("broadcast", 2, {101, 202})
    failure = WorkerError(ValueError("first deferred rejection"))
    dispatcher._resolve_response(
        ModelLoadSettlementMessage(id="broadcast", worker_pid=101, exception=failure)
    )
    if not configure_first:
        assert observed == []
        dispatcher.configure_load_settlement("broadcast", 2, {101, 202})
    try:
        assert len(observed) == 1
        assert observed[0].error is failure
        assert not observed[0].interrupted
        assert "broadcast" in dispatcher._pending_load_settlements
        if remaining == "exit":
            dispatcher.on_worker_stop(worker, 1)
            dispatcher.start()
            await asyncio.wait_for(dispatcher.stop(), 5)
        elif remaining == "close":
            await dispatcher.stop()
        else:
            dispatcher._resolve_response(
                ModelLoadSettlementMessage(
                    id="broadcast",
                    worker_pid=202,
                    exception=(
                        WorkerError(ValueError("second rejection"))
                        if remaining == "failure"
                        else None
                    ),
                )
            )
        assert len(observed) == 1
        assert not dispatcher._pending_load_settlements
    finally:
        await dispatcher.stop()


@pytest.mark.parametrize("configure_first", [False, True])
@pytest.mark.parametrize(
    "reply", ["success", "rejection", "cancelled", "deferred-rejection", "missing"]
)
async def test_stopped_load_observes_unread_reply(
    responses, load_message, mocker, configure_first, reply
):
    worker = cast(Worker, Mock(spec=Worker, pid=101))
    dispatcher = Dispatcher({101: worker}, responses)
    sent = asyncio.Event()
    updates = []

    def send(update):
        updates.append(update)
        sent.set()

    mocker.patch.object(worker, "send_update", side_effect=send)
    observed = []
    dispatcher.register_load_settlement(load_message.id, observed.append)
    operation = asyncio.create_task(dispatcher.dispatch_update(load_message))
    try:
        async with asyncio.timeout(10):
            await sent.wait()
            rejection = WorkerError(ValueError("queued runtime rejection"))
            if reply != "missing":
                error = None
                if reply == "rejection":
                    error = rejection
                elif reply == "cancelled":
                    error = WorkerError(asyncio.CancelledError())
                elif reply == "deferred-rejection":
                    error = WorkerError(
                        TimeoutError(), deadline_expired=True, settlement_pending=True
                    )
                responses.put(ModelResponseMessage(id=updates[0].id, exception=error))
                if reply == "deferred-rejection":
                    responses.put(
                        ModelLoadSettlementMessage(
                            id=load_message.id, worker_pid=101, exception=rejection
                        )
                    )
            dispatcher.on_worker_stop(worker, 1)
            settlement = await operation
            assert isinstance(settlement.primary_error, NoWorkersAvailable)
            assert settlement.deferred_loads == 1
            assert settlement.deferred_workers == {101}
            if configure_first:
                dispatcher.configure_load_settlement(load_message.id, 1, {101})
            dispatcher.start()
            await terminate_queue(responses)
            await dispatcher._process_responses_task
            if not configure_first:
                assert observed == []
                dispatcher.configure_load_settlement(load_message.id, 1, {101})
            assert len(observed) == 1
            assert bool(observed[0].error) == (
                reply in ("rejection", "deferred-rejection", "cancelled")
            )
            assert observed[0].interrupted == (reply in ("cancelled", "missing"))
            assert not dispatcher._pending_load_settlements
            assert not dispatcher._load_responses
    finally:
        if not operation.done():
            operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        await dispatcher.stop()


@pytest.mark.parametrize("finish", ["configure", "forget", "stop"])
async def test_load_reply_correlation_is_released(responses, load_message, finish):
    worker = cast(Worker, Mock(spec=Worker, pid=101))
    dispatcher = Dispatcher({101: worker}, responses)
    sent = asyncio.Event()
    worker.send_update.side_effect = lambda update: sent.set()
    observed = []
    dispatcher.register_load_settlement(load_message.id, observed.append)
    operation = asyncio.create_task(
        dispatcher.dispatch_update_to_worker(worker, load_message)
    )
    try:
        await asyncio.wait_for(sent.wait(), 5)
        assert len(dispatcher._load_responses) == 1
        response_id = next(iter(dispatcher._load_responses))
        if finish == "configure":
            dispatcher.configure_load_settlement(load_message.id, 0, set())
        elif finish == "forget":
            dispatcher.forget_load_settlement(load_message.id)
        else:
            await dispatcher.stop()
        assert not dispatcher._load_responses
        assert not dispatcher._pending_load_settlements
        notifications = len(observed)
        failure = WorkerError(ValueError("reply after diagnostic invalidation"))
        dispatcher._resolve_response(
            ModelResponseMessage(id=response_id, exception=failure)
        )
        with pytest.raises(WorkerError) as raised:
            await operation
        assert raised.value is failure
        assert len(observed) == notifications
    finally:
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        await dispatcher.stop()


async def test_worker_revoke_keeps_deferred_obligation_until_response_drains(responses):
    worker = cast(Worker, Mock(spec=Worker, pid=101))
    dispatcher = Dispatcher({101: worker}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)
    dispatcher.configure_load_settlement("broadcast", 1, {101})

    dispatcher.revoke_worker(worker, 1)
    assert observed == []

    failure = WorkerError(ValueError("late load failed"))
    dispatcher._resolve_response(
        ModelLoadSettlementMessage(
            id="broadcast",
            worker_pid=101,
            exception=failure,
        )
    )

    assert len(observed) == 1
    assert observed[0].error is failure
    assert not observed[0].interrupted


async def test_stop_settles_pending_load_observation(responses):
    dispatcher = Dispatcher({}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)
    dispatcher.configure_load_settlement("broadcast", 1, {101})

    await dispatcher.stop()

    assert len(observed) == 1
    assert observed[0].error is None
    assert observed[0].interrupted


async def test_stop_before_settlement_configuration_is_interrupted(responses):
    dispatcher = Dispatcher({}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)

    await dispatcher.stop()

    assert len(observed) == 1
    assert observed[0].error is None
    assert observed[0].interrupted


async def test_stop_preserves_received_deferred_load_failure(responses):
    dispatcher = Dispatcher({}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)
    dispatcher.configure_load_settlement("broadcast", 2, {101, 202})
    failure = WorkerError(ValueError("late load failed"))
    dispatcher._resolve_response(
        ModelLoadSettlementMessage(
            id="broadcast",
            worker_pid=101,
            exception=failure,
        )
    )

    await dispatcher.stop()

    assert len(observed) == 1
    assert observed[0].error is failure
    assert not observed[0].interrupted


@pytest.mark.parametrize("configured", [False, True])
async def test_stop_drains_queued_load_failure_before_invalidation(
    responses, configured
):
    dispatcher = Dispatcher({}, responses)
    observed = []
    dispatcher.register_load_settlement("broadcast", observed.append)
    if configured:
        dispatcher.configure_load_settlement("broadcast", 2, {101, 202})
    dispatcher.start()
    try:
        # Neither result has reached the dispatcher yet. The success forces the
        # reader to perform another receive after shutdown has started.
        responses.put(ModelLoadSettlementMessage(id="broadcast", worker_pid=101))
        responses.put(
            ModelLoadSettlementMessage(
                id="broadcast",
                worker_pid=202,
                exception=WorkerError(ValueError("queued load failure")),
            )
        )
        assert observed == []
        await asyncio.wait_for(dispatcher.stop(), 10)
        assert len(observed) == 1
        assert observed[0].error is not None
        assert "queued load failure" in str(observed[0].error)
        assert not observed[0].interrupted
        assert not dispatcher._pending_load_settlements
        assert dispatcher._process_responses_task.done()
        assert all(not thread.is_alive() for thread in dispatcher._executor._threads)
    finally:
        await dispatcher.stop()


@pytest.mark.parametrize("pending_load", [False, True])
async def test_stop_bounds_stalled_response_drain(responses, mocker, pending_load):
    dispatcher = Dispatcher({}, responses)
    entered, release = Event(), Event()
    original_get = responses.get

    def stalled_get():
        entered.set()
        release.wait()
        return original_get()

    mocker.patch.object(responses, "get", side_effect=stalled_get)
    observed = []
    if pending_load:
        dispatcher.register_load_settlement("broadcast", observed.append)
    dispatcher.start()
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 2), 3)
        expected_error = asyncio.TimeoutError if pending_load else RuntimeError
        with pytest.raises(expected_error):
            await asyncio.wait_for(dispatcher.stop(timeout=0.01), 2)
        assert dispatcher._process_responses_task.cancelled()
        if pending_load:
            assert len(observed) == 1
            assert observed[0].interrupted
            assert observed[0].error is None
        else:
            assert observed == []
        assert not dispatcher._active
    finally:
        # Cancellation cannot stop native Queue.get. Release the simulated
        # stall and join its actual thread before the fixture closes the queue.
        release.set()
        await dispatcher.stop()
        assert all(not thread.is_alive() for thread in dispatcher._executor._threads)


async def test_worker_update_retains_broadcast_id_for_deferred_settlement(
    responses, mocker, load_message
):
    worker = mocker.Mock()
    dispatcher = Dispatcher({1: worker}, responses)
    update = load_message

    operation = asyncio.create_task(
        dispatcher.dispatch_update_to_worker(worker, update)
    )
    await asyncio.sleep(0)
    sent = worker.send_update.call_args.args[0]
    assert sent.id != update.id
    assert sent.settlement_id == update.id

    dispatcher._resolve_response(ModelResponseMessage(id=sent.id))
    assert await operation == ModelResponseMessage(id=sent.id)


async def test_dispatch_update_returns_no_workers_error_for_load(
    responses,
    load_message: ModelUpdateMessage,
    mocker,
):
    first_pid = 1234
    second_pid = 5678
    first_worker = cast(Worker, Mock(spec=Worker, pid=first_pid))
    second_worker = cast(Worker, Mock(spec=Worker, pid=second_pid))
    dispatcher = Dispatcher(
        {first_pid: first_worker, second_pid: second_worker}, responses
    )
    mocker.patch.object(
        dispatcher,
        "dispatch_update_to_worker",
        side_effect=[WorkerStop(1), WorkerStop(2)],
    )

    settlement = await dispatcher.dispatch_update(load_message)
    assert isinstance(settlement.primary_error, NoWorkersAvailable)


async def test_dispatch_update_returns_successes_when_some_workers_stop(
    responses,
    load_message: ModelUpdateMessage,
    mocker,
):
    first_pid = 1234
    second_pid = 5678
    first_worker = cast(Worker, Mock(spec=Worker, pid=first_pid))
    second_worker = cast(Worker, Mock(spec=Worker, pid=second_pid))
    dispatcher = Dispatcher(
        {first_pid: first_worker, second_pid: second_worker}, responses
    )
    success = ModelResponseMessage()
    mocker.patch.object(
        dispatcher,
        "dispatch_update_to_worker",
        side_effect=[WorkerStop(1), success],
    )

    settlement = await dispatcher.dispatch_update(load_message)
    assert settlement.successes == [success]
    assert settlement.primary_error is None


async def test_dispatch_update_allows_all_workers_to_stop_during_unload(
    responses,
    unload_message: ModelUpdateMessage,
    mocker,
):
    first_pid = 1234
    second_pid = 5678
    first_worker = cast(Worker, Mock(spec=Worker, pid=first_pid))
    second_worker = cast(Worker, Mock(spec=Worker, pid=second_pid))
    dispatcher = Dispatcher(
        {first_pid: first_worker, second_pid: second_worker}, responses
    )
    mocker.patch.object(
        dispatcher,
        "dispatch_update_to_worker",
        side_effect=[WorkerStop(1), WorkerStop(2)],
    )

    settlement = await dispatcher.dispatch_update(unload_message)
    assert settlement.successes == []
    assert settlement.primary_error is None


async def test_on_worker_start_defers_cancellation_until_initialization_finishes(
    responses,
):
    dispatcher = Dispatcher({}, responses)
    worker = cast(Worker, Mock(spec=Worker, pid=1234))
    init_started = asyncio.Event()
    release_init = asyncio.Event()

    async def init_worker():
        init_started.set()
        await release_init.wait()

    start_task = asyncio.create_task(dispatcher.on_worker_start(worker, init_worker()))
    await init_started.wait()

    start_task.cancel()
    await asyncio.sleep(0)
    assert not start_task.done()

    release_init.set()
    await start_task

    assert dispatcher._workers[worker.pid] is worker


async def test_dispatch_update_defers_cancellation_until_broadcast_finishes(
    responses, load_message, mocker
):
    worker = cast(Worker, Mock(spec=Worker, pid=1234))
    dispatcher = Dispatcher({worker.pid: worker}, responses)
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()

    async def dispatch_to_worker(_worker, _message):
        dispatch_started.set()
        await release_dispatch.wait()
        return ModelResponseMessage()

    mocker.patch.object(
        dispatcher, "dispatch_update_to_worker", side_effect=dispatch_to_worker
    )

    update_task = asyncio.create_task(dispatcher.dispatch_update(load_message))
    await dispatch_started.wait()

    update_task.cancel()
    await asyncio.sleep(0)
    assert not update_task.done()

    release_dispatch.set()
    await update_task


async def test_stop_cleans_up_response_processing(responses, mocker):
    worker_pid = 1234
    worker = cast(Worker, Mock(spec=Worker, pid=worker_pid))
    workers = {worker_pid: worker}
    dispatcher = Dispatcher(workers, responses)
    shutdown_executor = mocker.patch.object(
        dispatcher._executor, "shutdown", wraps=dispatcher._executor.shutdown
    )
    dispatcher.start()
    response_task = dispatcher._process_responses_task
    await terminate_queue(responses)

    await dispatcher.stop()

    assert not dispatcher._ready_workers
    assert dispatcher._workers == workers
    assert workers == {worker_pid: worker}
    assert response_task is not None
    assert response_task.done()
    shutdown_executor.assert_called_once_with(wait=False)
    with pytest.raises(NoWorkersAvailable):
        dispatcher._get_worker()


async def test_late_response_cannot_resolve_newer_request(event_loop, load_message):
    # Purpose: Exercise a late reply for a cancelled operation alongside a newer request
    # to the same worker.
    # Expect: The old reply cannot resolve the newer UUID or raise an unhandled callback
    # error.
    # Method: Schedule two controlled futures, cancel the old one, deliver each response
    # separately and inspect future completion plus the loop exception handler.
    from mlserver.parallel.dispatcher import AsyncResponses

    responses = AsyncResponses()
    worker = cast(Worker, Mock(spec=Worker, pid=1234))
    older = responses._schedule(load_message, worker)
    newer_message = load_message.model_copy(update={"id": "newer-operation"})
    newer = responses._schedule(newer_message, worker)
    errors = []
    original_handler = event_loop.get_exception_handler()
    event_loop.set_exception_handler(lambda loop, context: errors.append(context))
    try:
        older.cancel()
        responses.resolve(ModelResponseMessage(id=load_message.id))
        await asyncio.sleep(0)
        assert older.cancelled()
        assert not newer.done()
        responses.resolve(ModelResponseMessage(id=newer_message.id))
        await asyncio.sleep(0)
        assert newer.done()
        assert not errors
    finally:
        newer.cancel()
        event_loop.set_exception_handler(original_handler)


async def test_stopped_dispatcher_does_not_restart_failed_reader(responses, mocker):
    # Purpose: Exercise a response-reader failure callback arriving after dispatcher
    # shutdown begins.
    # Expect: The callback must not restart a reader against a stopped
    # dispatcher/executor.
    # Method: Supply a settled failing task to the callback on an inactive dispatcher
    # and assert its mocked start method was not called.
    dispatcher = Dispatcher({}, responses)
    start = mocker.patch.object(dispatcher, "start")

    async def fail():
        raise RuntimeError("reader failed as shutdown started")

    task = asyncio.create_task(fail())
    await asyncio.gather(task, return_exceptions=True)
    dispatcher._process_responses_cb(task)
    start.assert_not_called()
    await dispatcher.stop()


async def test_cancel_after_response_resolution_is_queued():
    # Purpose: Exercise caller cancellation after reply handling queues completion onto
    # the future's loop.
    # Expect: The callback rechecks completion state and avoids InvalidStateError on the
    # cancelled future.
    # Method: Call resolve before cancel, yield to run the queued callback and inspect
    # the loop's captured exception contexts.
    from mlserver.parallel.dispatcher import AsyncResponses

    responses = AsyncResponses()
    worker = cast(Worker, Mock(spec=Worker, pid=12345))
    message = ModelResponseMessage()
    future = responses._schedule(message, worker)
    loop = asyncio.get_running_loop()
    errors = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: errors.append(context))
    try:
        responses.resolve(message)
        # Exercise the handoff race, after resolve queued its loop callback.
        future.cancel()
        await asyncio.sleep(0)
        assert not errors
    finally:
        responses._clear_message(message.id)
        loop.set_exception_handler(previous)
