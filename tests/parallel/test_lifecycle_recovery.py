import asyncio
from copy import deepcopy
from pathlib import Path
import os

import pytest

from mlserver.handlers.dataplane import DataPlane
from mlserver.errors import ModelLoadError, ModelNotFound
from mlserver.handlers.model_repository import ModelRepositoryHandlers
from mlserver.parallel.errors import NoWorkersAvailable, WorkerError
from mlserver.parallel.dispatcher import Dispatcher, DispatchUpdateSettlement
from mlserver.parallel.pool import InferencePool
from mlserver.parallel.messages import (
    ModelLoadSettlementMessage,
    ModelRequestMessage,
    ModelUpdateType,
)
from mlserver.registry import MultiModelRegistry
from mlserver.settings import ModelSettings, ModelParameters
from mlserver.types import RepositoryIndexRequest, State
from tests.fixtures import ErrorModel
from tests.utils import wait_for_event_or_task


async def test_timeout_quarantines_until_rollback(
    inference_pool, sum_model, monkeypatch
):
    # Purpose: Exercise frontend timeout while a delivered worker update remains
    # unsettled.
    # Expect: The candidate is excluded from replay and workers are unroutable until
    # owned recovery permits retry.
    # Method: Replace update dispatch with an event-held acknowledgement, await the
    # deadline, check routing rejection, then release and retry the load.
    entered, release = asyncio.Event(), asyncio.Event()
    pool = inference_pool
    pool._settings.model_operation_timeout = 0.05

    async def dispatch(message):
        entered.set()
        await release.wait()
        return DispatchUpdateSettlement([])

    monkeypatch.setattr(pool._dispatcher, "dispatch_update", dispatch)
    operation = asyncio.create_task(pool.load_model(sum_model))
    try:
        await wait_for_event_or_task(entered, operation)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(operation), 5)
        assert not pool.has_model(sum_model.settings)
        with pytest.raises(NoWorkersAvailable):
            pool._dispatcher._get_worker()
        release.set()
        pool._settings.model_operation_timeout = 5
        retry = await asyncio.wait_for(pool.load_model(sum_model), 10)
        assert retry is not None
        assert pool.has_model(sum_model.settings)
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)


async def controlled_worker_load(model):
    """Pause before the runtime's load method using files visible across spawn."""
    directory = model.settings.parameters.extra.get("lifecycle_barrier")
    if directory:
        path = Path(directory)
        (path / f"entered-{os.getpid()}").touch()
        while not (path / f"release-{os.getpid()}").exists():
            await asyncio.sleep(0.01)
        if (path / f"fail-{os.getpid()}").exists():
            raise ValueError("late worker failure")
    return model


async def wait_until(predicate):
    while not predicate():
        await asyncio.sleep(0.01)


async def wait_for_entry_or_operation(
    predicate, operation: asyncio.Task, timeout: float
) -> None:
    """Require worker entry before the operation can reach its deadline."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if operation.done():
            try:
                operation.result()
            except BaseException as error:
                raise AssertionError(
                    "frontend operation completed before worker entry"
                ) from error
            raise AssertionError("frontend operation completed before worker entry")
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError("worker did not enter before the watchdog")
        await asyncio.sleep(min(0.01, remaining))

    # The barrier is the ordering handshake: it is touched before the runtime
    # load can proceed. Check the operation after observing that handshake so a
    # completed-task set cannot hide the actual event order.
    if operation.done():
        try:
            operation.result()
        except BaseException as error:
            raise AssertionError(
                "frontend operation completed before worker entry"
            ) from error
        raise AssertionError("frontend operation completed before worker entry")


@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_only_registry_hook_calls_stage_pool_loads(
    settings, sum_model, transport
):
    if transport == "zmq":
        pytest.importorskip("zmq")
    settings.parallel_inference_transport = transport
    settings.parallel_workers = 1
    pool = InferencePool(settings)
    managed = sum_model.settings.model_copy(deep=True, update={"name": "managed"})

    async def check_staged(model):
        assert not pool.has_model(model.settings)
        return model

    class Hooks(list):
        def __iter__(self):
            # This independent task inherits the context used to enumerate hooks.
            tasks.create_task(pool.load_model(sum_model))
            return super().__iter__()

    registry = MultiModelRegistry(on_model_load=Hooks([pool.load_model, check_staged]))
    async with asyncio.timeout(30):
        await pool.start()
        try:
            async with asyncio.TaskGroup() as tasks:
                await registry.load(managed)
            assert pool.has_model(managed)
            assert pool.has_model(sum_model.settings)
            assert not pool._staged
        finally:
            await pool.close()


@pytest.mark.parametrize(
    "delegation",
    ["await", "handled", "handled-same-candidate", "completed-hook", "outlives-hook"],
)
async def test_load_hook_attributes_only_its_own_worker_failure(
    settings, sum_model, load_error_model, tmp_path, delegation
):
    settings.parallel_workers = 1
    settings.model_operation_timeout = 15
    pool = InferencePool(settings, on_worker_load=[controlled_worker_load])
    load_error_model.settings.parameters.extra["lifecycle_barrier"] = str(tmp_path)
    waiting = asyncio.Event()
    target = load_error_model.settings.model_copy(deep=True)
    target.parameters.version = "requested"
    worker_load = None

    async with asyncio.timeout(30):
        await pool.start()
        (pid,) = pool._workers
        release = tmp_path / f"release-{pid}"
        try:

            async def cancel_worker_load():
                assert worker_load is not None
                worker_load.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await worker_load

            async def first_hook(model):
                nonlocal worker_load
                if delegation == "await":
                    # The hook delegates its own preparation to a different instance.
                    return await pool.load_model(load_error_model)
                candidate = (
                    model
                    if delegation == "handled-same-candidate"
                    else load_error_model
                )
                worker_load = asyncio.create_task(pool.load_model(candidate))
                await wait_until((tmp_path / f"entered-{pid}").exists)
                if delegation == "outlives-hook":
                    return model
                await cancel_worker_load()
                if delegation == "completed-hook":
                    return model
                return await later_hook(model)

            async def later_hook(model):
                if delegation == "outlives-hook":
                    await cancel_worker_load()
                waiting.set()
                await asyncio.Event().wait()

            registry = MultiModelRegistry(
                on_model_load=[first_hook, later_hook],
                model_operation_timeout=1,
            )
            # Warm the worker before applying the frontend deadline.
            await pool.load_model(sum_model)
            with pytest.raises(asyncio.TimeoutError):
                await registry.load(target)
            assert (tmp_path / f"entered-{pid}").exists()
            assert waiting.is_set() is (delegation != "await")
            assert not registry.has_load_failure(target)
            release.touch()
            await pool._settle_recovery()
            assert registry.has_load_failure(target) is (delegation == "await")
            assert not registry.has_load_failure(load_error_model.settings)
        finally:
            release.touch()
            await pool.close()


async def test_cancelled_task_group_reports_already_settled_worker_load(
    settings, sum_model, load_error_model, tmp_path
):
    settings.parallel_workers = 1
    settings.model_operation_timeout = 15
    pool = InferencePool(settings, on_worker_load=[controlled_worker_load])
    candidate = load_error_model.settings
    candidate.parameters.extra["lifecycle_barrier"] = str(tmp_path)

    async def load_in_group(model):
        try:
            async with asyncio.TaskGroup() as group:
                load = group.create_task(pool.load_model(model))
        except asyncio.CancelledError:
            # Let the worker fail and rollback finish before the task group
            # passes its own cancellation back to the registry.
            assert entered.exists()
            release.touch()
            await pool._settle_recovery()
            assert not registry.has_load_failure(candidate)
            raise
        return load.result()

    registry = MultiModelRegistry(
        on_model_load=[load_in_group], on_model_unload=[pool.unload_model]
    )
    async with asyncio.timeout(30):
        await pool.start()
        (pid,) = pool._workers
        entered = tmp_path / f"entered-{pid}"
        release = tmp_path / f"release-{pid}"
        try:
            await registry.load(sum_model.settings)
            registry._model_operation_timeout = 1
            with pytest.raises(asyncio.TimeoutError):
                await registry.load(candidate)
            await registry._models[candidate.name]._drain_cleanup()
            assert registry.has_load_failure(candidate)
            assert not registry.has_load_failure(sum_model.settings)
            assert not pool.has_model(candidate)
        finally:
            release.touch()
            await pool.close()


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize(
    "outcome",
    ["exception", "runtime-timeout", "false", "success", "removed", "worker-timeout"],
)
async def test_abandoned_worker_load_index_reason(
    settings,
    sum_model_settings,
    model_repository,
    inference_request,
    tmp_path,
    mocker,
    caplog,
    transport,
    outcome,
):
    if transport == "zmq":
        pytest.importorskip("zmq")
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    settings.model_operation_timeout = 5 if outcome == "worker-timeout" else 15
    pool = InferencePool(settings, on_worker_load=[controlled_worker_load])
    registry = MultiModelRegistry(
        on_model_load=[pool.load_model],
        on_model_unload=[pool.unload_model],
        model_operation_timeout=15,
    )
    candidate = ModelSettings(
        name=sum_model_settings.name,
        implementation=ErrorModel,
        parameters=ModelParameters(
            version="candidate",
            extra={"lifecycle_barrier": str(tmp_path)},
            load_error=outcome in ("exception", "removed"),
            load_timeout=outcome == "runtime-timeout",
            load_returns_false=outcome == "false",
        ),
    )
    catalog = [sum_model_settings, candidate]
    mocker.patch.object(model_repository, "list", return_value=catalog)
    repository = ModelRepositoryHandlers(model_repository, registry)

    async def index():
        return {
            item.version: (item.state, item.reason)
            for item in await repository.index(RepositoryIndexRequest())
        }

    async with asyncio.timeout(45):
        await pool.start()
        (pid,) = pool._workers
        release = tmp_path / f"release-{pid}"
        operation = None
        try:
            original = await registry.load(sum_model_settings)
            # The pool is warmed above.  The short value is the frontend
            # deadline under test; the worker keeps its independently configured
            # deadline and settles later during recovery.
            registry._model_operation_timeout = 1
            operation = asyncio.create_task(registry.load(candidate))
            await wait_for_entry_or_operation(
                (tmp_path / f"entered-{pid}").exists,
                operation,
                10,
            )
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.shield(operation)
            assert (await index())[candidate.version] == (State.UNAVAILABLE, "")
            assert pool._recovery_task is not None
            single = registry._models[candidate.name]
            (cleanup,) = single._cleanup_tasks.values()
            if outcome == "removed":
                catalog.remove(candidate)
                assert candidate.version not in await index()
                catalog.append(candidate)
            if outcome != "worker-timeout":
                release.touch()
            # Recovery joins the Load reply and the rollback acknowledgement.
            await pool._settle_recovery()
            await asyncio.shield(cleanup)

            reason = ""
            if outcome in ("exception", "runtime-timeout", "false"):
                reason = (
                    "Model failed to load. See the load response and server logs "
                    "for details."
                )
            assert await index() == {
                candidate.version: (State.UNAVAILABLE, reason),
                original.version: (State.READY, ""),
            }
            if outcome in ("exception", "removed"):
                assert ErrorModel.error_message in caplog.text
            elif outcome == "false":
                assert "returned False" in caplog.text
            elif outcome == "runtime-timeout":
                assert (
                    "builtins.TimeoutError: runtime artifact read timed out"
                    in caplog.text
                )
            with pytest.raises(ModelNotFound):
                await registry.get_model(candidate.name, candidate.version)
            assert not pool.has_model(candidate)
            assert await registry.get_model(original.name, original.version) is original
            response = await original.predict(inference_request)
            assert response.outputs[0].data.root == [6]
            if reason:
                retry = sum_model_settings.model_copy(deep=True)
                retry.parameters.version = candidate.version
                registry._model_operation_timeout = 15
                await registry.load(retry)
                assert (await index())[candidate.version] == (State.READY, "")
                assert not registry.has_load_failure(candidate)
        finally:
            release.touch()
            if operation is not None:
                await asyncio.gather(operation, return_exceptions=True)
            await pool.close()


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize(
    "worker_first,grouped",
    [(False, False), (True, False), (True, True)],
    ids=["frontend-first", "worker-first", "worker-first-group"],
)
@pytest.mark.parametrize(
    "outcome", ["exception", "runtime-timeout", "false", "success", "cancelled"]
)
async def test_worker_deadline_forwards_late_runtime_settlement(
    settings,
    sum_model_settings,
    model_repository,
    tmp_path,
    mocker,
    transport,
    outcome,
    worker_first,
    grouped,
    inference_request,
):
    """A worker-owned load reports its final result after its deadline."""
    if transport == "zmq":
        pytest.importorskip("zmq")
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    # Hold actual runtime preparation beyond the worker deadline. Independently
    # configured internal owners exercise both possible deadline orderings.
    settings.model_operation_timeout = 3 if worker_first else 8
    pool = InferencePool(settings)

    async def load_in_task_group(model):
        async with asyncio.TaskGroup() as tasks:
            task = tasks.create_task(pool.load_model(model))
        return task.result()

    registry = MultiModelRegistry(
        on_model_load=[load_in_task_group if grouped else pool.load_model],
        on_model_unload=[pool.unload_model],
        model_operation_timeout=15,
    )
    candidate = ModelSettings(
        name=sum_model_settings.name,
        implementation=ErrorModel,
        parameters=ModelParameters(
            version="late-worker",
            extra={"runtime_load_barrier": str(tmp_path)},
            load_error=outcome == "exception",
            load_timeout=outcome == "runtime-timeout",
            load_returns_false=outcome == "false",
            load_cancelled=outcome == "cancelled",
        ),
    )
    sibling_settings = sum_model_settings.model_copy(deep=True)
    sibling_settings.name = "independent-model"
    sibling_settings.parameters.version = "sibling"
    catalog = [sum_model_settings, sibling_settings, candidate]
    mocker.patch.object(model_repository, "list", return_value=catalog)
    repository = ModelRepositoryHandlers(model_repository, registry)

    async def index():
        return {
            item.version: (item.state, item.reason)
            for item in await repository.index(RepositoryIndexRequest())
        }

    worker_pids = []
    operation = None
    dispatch_settled = asyncio.Event()
    late_settled = asyncio.Event()
    worker_settlements = []
    late_outcomes = []
    dispatch_update = None

    async def observe_dispatch(message):
        settlement = await dispatch_update(message)
        if (
            message.update_type == ModelUpdateType.Load
            and message.model_settings.version == candidate.version
        ):
            worker_settlements.append(settlement)
            dispatch_settled.set()
        return settlement

    async def wait_for_index(expected):
        while (await index())[candidate.version] != expected:
            await asyncio.sleep(0.01)

    async with asyncio.timeout(90):
        try:
            await pool.start()
            worker_pids = list(pool._workers)
            # Warm the pool before observing the candidate settlement.  The
            # initial load is ordinary setup and must not be included in the
            # deferred-settlement assertions below.
            original = await registry.load(sum_model_settings)
            sibling = await registry.load(sibling_settings)
            dispatch_update = pool._dispatcher.dispatch_update
            mocker.patch.object(
                pool._dispatcher, "dispatch_update", side_effect=observe_dispatch
            )

            register_settlement = pool._dispatcher.register_load_settlement

            def observe_settlement(settlement_id, callback):
                def on_settled(outcome):
                    late_outcomes.append(outcome)
                    late_settled.set()
                    callback(outcome)

                register_settlement(settlement_id, on_settled)

            mocker.patch.object(
                pool._dispatcher,
                "register_load_settlement",
                side_effect=observe_settlement,
            )
            # Leave enough margin for worker entry under CI scheduling load,
            # with explicit independent boundaries for the reverse ordering.
            registry._model_operation_timeout = 15 if worker_first else 3
            if worker_first:
                # The spawned worker retains its own three-second setting.
                pool._settings.model_operation_timeout = 15
                pool._dispatcher._model_operation_timeout = 15
            operation = asyncio.create_task(registry.load(candidate))
            await wait_for_entry_or_operation(
                lambda: len(list(tmp_path.glob("runtime-entered-*"))) == 1,
                operation,
                10,
            )

            if not worker_first:
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.shield(operation)
                assert (await index())[candidate.version] == (State.UNAVAILABLE, "")

            await asyncio.wait_for(
                dispatch_settled.wait(),
                10,
            )
            # The worker's own deadline has now produced the interrupted response;
            # its retained ErrorModel.load task still owns the candidate.
            assert len(worker_settlements) == 1
            assert worker_settlements[0].deferred_loads == 1
            assert worker_settlements[0].load_outcome is not None
            assert worker_settlements[0].load_outcome.interrupted
            if worker_first:
                # The caller may await frontend cleanup, which itself joins
                # rollback and retained runtime preparation. Observe the bridge
                # transfer before release, rather than waiting on that caller.
                single = registry._models[candidate.name]
                await asyncio.wait_for(
                    wait_until(
                        lambda: any(
                            attempt.observing_worker_load
                            for state in single._initial_loads.values()
                            for attempt in state.pending
                        )
                    ),
                    1,
                )
                assert (await index())[candidate.version] == (State.UNAVAILABLE, "")
            for pid in worker_pids:
                (tmp_path / f"runtime-release-{pid}").touch()
            recovery_error = None
            try:
                await pool._settle_recovery()
            except BaseException as error:
                recovery_error = error

            # A runtime cancellation leaves preparation ownership uncertain.
            # Its cleanup diagnostic is separate from model-load failure
            # bookkeeping and must remain observable.
            if outcome == "cancelled":
                assert recovery_error is not None
                assert "Preparation was cancelled before settlement" in str(
                    recovery_error
                )
            elif recovery_error is not None:
                raise recovery_error

            if worker_first:
                if outcome == "cancelled":
                    # Cancellation leaves a separate cleanup failure; the
                    # wrapper must retain the original interrupted cause.
                    with pytest.raises(ModelLoadError) as raised:
                        await asyncio.shield(operation)
                    if grouped:
                        assert isinstance(raised.value.__cause__, ExceptionGroup)
                        assert raised.value.__cause__.exceptions == (
                            worker_settlements[0].primary_error,
                        )
                    else:
                        assert (
                            raised.value.__cause__
                            is worker_settlements[0].primary_error
                        )
                    assert raised.value.cleanup_error is not None
                    assert raised.value._interrupted
                elif grouped:
                    with pytest.raises(ExceptionGroup) as grouped_error:
                        await asyncio.shield(operation)
                    assert grouped_error.value.exceptions == (
                        worker_settlements[0].primary_error,
                    )
                else:
                    with pytest.raises(WorkerError) as raised:
                        await asyncio.shield(operation)
                    assert raised.value is worker_settlements[0].primary_error
                    assert raised.value._interrupted

            await asyncio.wait_for(late_settled.wait(), 10)
            assert len(late_outcomes) == 1
            late_outcome = late_outcomes[0]
            if outcome in ("exception", "runtime-timeout", "false"):
                assert late_outcome.error is not None
                assert not late_outcome.interrupted
            elif outcome == "cancelled":
                assert late_outcome.error is None
                assert late_outcome.interrupted
            else:
                assert late_outcome.error is None
                assert not late_outcome.interrupted

            expected_reason = (
                ""
                if outcome in ("success", "cancelled")
                else (
                    "Model failed to load. See the load response and server logs "
                    "for details."
                )
            )
            await asyncio.wait_for(
                wait_for_index((State.UNAVAILABLE, expected_reason)),
                10,
            )
            assert registry.has_load_failure(candidate) == bool(expected_reason)
            assert await registry.get_model(original.name, original.version) is original
            assert await registry.get_model(sibling.name, sibling.version) is sibling
            if outcome != "cancelled":
                await registry._models[candidate.name]._drain_cleanup()
                assert not pool.has_model(candidate)
                with pytest.raises(ModelNotFound):
                    await registry.get_model(candidate.name, candidate.version)
                assert await original.predict(inference_request)
                assert await sibling.predict(inference_request)
        finally:
            for pid in worker_pids:
                (tmp_path / f"runtime-release-{pid}").touch()
            if operation is not None:
                await asyncio.gather(operation, return_exceptions=True)
            try:
                await pool.close()
            except BaseException as error:
                if outcome != "cancelled":
                    raise
                assert "Preparation was cancelled before settlement" in str(error)


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("deferred", [False, True], ids=["ordinary", "deferred"])
@pytest.mark.parametrize("termination", ["exit", "close"])
@pytest.mark.parametrize("rejected", [False, True], ids=["success", "rejection"])
async def test_worker_retirement_preserves_unread_load_outcome(
    settings,
    model_repository,
    tmp_path,
    mocker,
    transport,
    deferred,
    termination,
    rejected,
):
    """Revocation cannot erase an unread ordinary or deferred runtime result."""
    if transport == "zmq":
        pytest.importorskip("zmq")
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    settings.model_operation_timeout = 3 if deferred else 10
    pool = InferencePool(settings)
    registry = MultiModelRegistry(
        on_model_load=[pool.load_model],
        # Without an unload hook, frontend cleanup does not join recovery.
        # This lets close overlap the still-owned load dispatch.
        on_model_unload=[pool.unload_model] if termination == "exit" else [],
        model_operation_timeout=3,
    )
    candidate = ModelSettings(
        name="unread-worker-outcome",
        implementation=ErrorModel,
        parameters=ModelParameters(
            version="1",
            load_error=rejected,
            extra={"runtime_load_barrier": str(tmp_path)},
        ),
    )
    mocker.patch.object(model_repository, "list", return_value=[candidate])
    repository = ModelRepositoryHandlers(model_repository, registry)
    initial_received = asyncio.Event()
    runtime_received = asyncio.Event()
    release_reader = asyncio.Event()
    drained = asyncio.Event()
    process_responses = Dispatcher._process_responses
    buffered = []

    async def hold_responses(dispatcher):
        # Read the real pipe, but hold delivery until revocation has failed
        # the ordinary waiter. This controls scheduling without fabricating
        # worker results or bypassing pool recovery.
        loop = asyncio.get_running_loop()
        initial = await loop.run_in_executor(
            dispatcher._executor, dispatcher._responses.get
        )
        buffered.append(initial)
        initial_received.set()
        if (
            isinstance(initial.exception, WorkerError)
            and initial.exception._settlement_pending
        ):
            buffered.append(
                await loop.run_in_executor(
                    dispatcher._executor, dispatcher._responses.get
                )
            )
        runtime_received.set()
        await release_reader.wait()
        for response in buffered:
            dispatcher._resolve_response(response)
        drained.set()
        await process_responses(dispatcher)

    mocker.patch.object(Dispatcher, "_process_responses", hold_responses)
    workers = []
    operation = close = None
    async with asyncio.timeout(45):
        try:
            await pool.start()
            workers = list(pool._workers.values())
            worker = workers[0]
            operation = asyncio.create_task(registry.load(candidate))
            await wait_for_entry_or_operation(
                lambda: (tmp_path / f"runtime-entered-{worker.pid}").exists(),
                operation,
                10,
            )
            with pytest.raises(TimeoutError):
                await asyncio.shield(operation)
            if deferred:
                await initial_received.wait()
                assert buffered[0].exception._settlement_pending
            (tmp_path / f"runtime-release-{worker.pid}").touch()
            await runtime_received.wait()
            if deferred:
                assert isinstance(buffered[-1], ModelLoadSettlementMessage)
            else:
                assert len(buffered) == 1
            assert bool(buffered[-1].exception) == rejected
            assert not registry.has_load_failure(candidate)

            if termination == "exit":
                await worker.stop()
                await asyncio.to_thread(worker.join, 5)
                assert worker.exitcode is not None
                await pool.on_worker_stop(worker.pid, worker.exitcode)
                await pool._settle_recovery()
            else:
                revoked = asyncio.Event()
                revoke = pool._dispatcher.revoke_worker

                def observe_revoke(*args):
                    try:
                        return revoke(*args)
                    finally:
                        revoked.set()

                mocker.patch.object(
                    pool._dispatcher, "revoke_worker", side_effect=observe_revoke
                )
                close = asyncio.create_task(pool.close())
                await revoked.wait()
                await pool._settle_recovery()
            assert not registry.has_load_failure(candidate)
            release_reader.set()
            await drained.wait()
            if close is not None:
                await close
            assert registry.has_load_failure(candidate) == rejected
            rows = await repository.index(RepositoryIndexRequest())
            assert len(rows) == 1 and rows[0].version == "1"
            assert rows[0].state == State.UNAVAILABLE
            assert rows[0].reason == (
                "Model failed to load. See the load response and server logs "
                "for details."
                if rejected
                else ""
            )
            with pytest.raises(ModelNotFound):
                await registry.get_model(candidate.name, candidate.version)
            assert not pool.has_model(candidate)
        finally:
            release_reader.set()
            for worker in workers:
                (tmp_path / f"runtime-release-{worker.pid}").touch()
            if operation is not None:
                await asyncio.gather(operation, return_exceptions=True)
            if close is not None:
                await asyncio.gather(close, return_exceptions=True)
            await pool.close()
            if candidate.name in registry._models:
                await registry.unload(candidate.name)
            if pool._owned_dispatcher is not None:
                assert not pool._dispatcher._pending_load_settlements
                assert not pool._dispatcher._load_responses
            assert not pool._restart_tasks
            for worker in workers:
                assert worker.exitcode is not None
                assert worker.queues_retired


@pytest.mark.parametrize("outcome", ["success", "failure", "death"])
@pytest.mark.usefixtures("prometheus_registry")
async def test_multiprocess_partial_load_recovery(
    settings, sum_model_settings, inference_request, model_repository, tmp_path, outcome
):
    # Purpose: Exercise a replacement timeout after one of two real workers acknowledges
    # while the other later succeeds, fails or dies.
    # Expect: Committed identity/replay survive, the shared pool is quarantined while
    # uncertain, and recovery/retry restores correct actual serving.
    # Method: Use per-process file barriers to release acknowledgements separately, then
    # query prediction and worker metadata after settlement and replacement.
    # Worker deadlines are generous. Only the frontend deadline expires, after
    # both worker hooks have entered and one worker has acknowledged its load.
    settings.model_operation_timeout = 10
    pool = InferencePool(settings, on_worker_load=[controlled_worker_load])
    await pool.start()
    original_workers = list(pool._workers.values())
    registry = MultiModelRegistry(
        on_model_load=[pool.load_model],
        on_model_unload=[pool.unload_model],
        model_operation_timeout=10,
    )
    probes = DataPlane(settings, registry)
    probes.startup_complete()
    repository = ModelRepositoryHandlers(model_repository, registry)
    ready_only = RepositoryIndexRequest(ready=True, include_registry_models=True)
    replacement = deepcopy(sum_model_settings)
    replacement.platform = "abandoned-platform"
    replacement.parameters.extra["lifecycle_barrier"] = str(tmp_path)
    operation = None
    retry = None
    try:
        old = await registry.load(sum_model_settings)
        unrelated_settings = deepcopy(sum_model_settings)
        unrelated_settings.name = "unrelated-model"
        unrelated = await registry.load(unrelated_settings)
        registry._model_operation_timeout = 0.5
        operation = asyncio.create_task(registry.load(replacement))
        await asyncio.wait_for(
            wait_until(lambda: len(list(tmp_path.glob("entered-*"))) == 2), 5
        )
        first, second = original_workers
        (tmp_path / f"release-{first.pid}").touch()
        await asyncio.wait_for(
            wait_until(lambda: len(pool._dispatcher._async_responses._futures) == 1), 5
        )
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(operation), 5)
        assert await registry.get_model(old.name, old.version) is old
        assert old.ready
        with pytest.raises(NoWorkersAvailable):
            pool._dispatcher._get_worker()
        with pytest.raises(NoWorkersAvailable):
            await unrelated.predict(inference_request)
        for strict in (True, False):
            settings.strict_readiness = strict
            for _ in range(2):
                assert await probes.ready() is (not strict)
                assert not await probes.model_ready(old.name, old.version)
                assert not await probes.model_ready(unrelated.name, unrelated.version)
            for model in (old, unrelated):
                item = await repository._to_item(model.settings)
                assert item.state == State.UNAVAILABLE
                assert item.reason == "Model is loaded but has no eligible worker."
            assert not (await repository.index(ready_only)).root
        assert list(pool._worker_registry.models) == [old.settings, unrelated.settings]
        assert not pool._pending_reload
        registry._model_operation_timeout = 10
        retry = asyncio.create_task(registry.load(sum_model_settings))
        await asyncio.sleep(0)
        assert not retry.done()
        if outcome == "failure":
            (tmp_path / f"fail-{second.pid}").touch()
        if outcome == "death":
            second.kill()
            await asyncio.to_thread(second.join, 5)
            await pool.on_worker_stop(second.pid, -9)
        else:
            (tmp_path / f"release-{second.pid}").touch()
        current = await asyncio.wait_for(retry, 15)
        assert current.ready
        assert current is not old
        settings.strict_readiness = True
        assert await probes.ready()
        assert await probes.model_ready(current.name, current.version)
        assert await probes.model_ready(unrelated.name, unrelated.version)
        assert {row.name: row.reason for row in await repository.index(ready_only)} == {
            current.name: "",
            unrelated.name: "",
        }
        response = await asyncio.wait_for(current.predict(inference_request), 5)
        assert response.model_name == old.name
        assert len(response.outputs) == 1
        unaffected = await unrelated.predict(inference_request)
        assert unaffected.model_name == unrelated.name
        assert await registry.get_model(unrelated.name, unrelated.version) is unrelated
        if outcome == "death":
            await asyncio.wait_for(
                wait_until(lambda: len(pool._dispatcher._ready_workers) == 2), 10
            )
        for _ in range(2):
            metadata = await current._send("metadata")
            assert metadata.platform == sum_model_settings.platform
    finally:
        for worker in original_workers:
            (tmp_path / f"release-{worker.pid}").touch()
        pending = [task for task in (operation, retry) if task is not None]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await pool.close()
        assert all(not worker.is_alive() for worker in original_workers)


async def test_later_hook_timeout_cannot_enter_replay(
    inference_pool, sum_model_settings
):
    # Purpose: Exercise a frontend hook deadline after workers have prepared a
    # replacement.
    # Expect: The old instance/replay settings survive, abandoned staging is removed and
    # acknowledged recovery restores routing.
    # Method: Pause the later hook with events, inspect replay before timeout, then
    # await recovery and explicitly unload the committed model.
    pool = inference_pool
    registry = MultiModelRegistry(
        on_model_load=[pool.load_model],
        on_model_unload=[pool.unload_model],
        model_operation_timeout=10,
    )
    old = await registry.load(sum_model_settings)
    entered, release = asyncio.Event(), asyncio.Event()

    async def later_hook(model):
        entered.set()
        await release.wait()
        return model

    registry._models[old.name]._on_model_load = [pool.load_model, later_hook]
    registry._model_operation_timeout = 0.1
    operation = asyncio.create_task(registry.load(sum_model_settings))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert list(pool._worker_registry.models) == [old.settings]
        assert not pool._pending_reload
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(operation), 5)
        assert await registry.get_model(old.name, old.version) is old
        assert not pool._staged
        assert not pool._pending_reload
        await asyncio.wait_for(pool._settle_recovery(), 5)
        assert len(pool._dispatcher._ready_workers) == 2
        await registry.unload(old.name)
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)


async def test_environment_extraction_retains_ownership(
    inference_pool_registry, monkeypatch
):
    # Purpose: Exercise a cancelled extraction waiter followed by another request for
    # the same environment.
    # Expect: The second request joins the original extraction rather than reusing
    # partial work or starting a duplicate.
    # Method: Hold a controlled from_tarball coroutine with events, cancel the first
    # waiter and count calls when the second completes.
    from mlserver.env import Environment

    registry = inference_pool_registry
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def extract(tarball, env_path, env_hash):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return Environment(env_path, env_hash)

    monkeypatch.setattr(Environment, "from_tarball", extract)
    first = asyncio.create_task(registry._extract_tarball("owned", "unused"))
    second = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(registry._extract_tarball("owned", "unused"))
        await asyncio.sleep(0)
        assert not second.done()
        release.set()
        env = await asyncio.wait_for(second, 5)
        assert env.env_hash == "owned"
        assert calls == 1
    finally:
        release.set()
        await asyncio.gather(
            first, *([second] if second else []), return_exceptions=True
        )


async def test_incomplete_extraction_is_not_reused_after_owner_exit(
    inference_pool_registry,
):
    # Purpose: Check persistent incomplete-extraction detection after the original task
    # owner is gone.
    # Expect: A directory carrying the incomplete marker must be rejected rather than
    # treated as an activated environment.
    # Method: Create that marker at the registry's environment path and call extraction
    # through a new request, expecting an explicit failure.
    registry = inference_pool_registry
    directory = Path(registry._get_env_path("incomplete"))
    directory.mkdir()
    (directory / ".mlserver-extraction-incomplete").touch()
    with pytest.raises(RuntimeError, match="incomplete extraction"):
        await registry._extract_tarball("incomplete", "unused")


async def assert_worker_models(pool, model):
    # Address every actual process explicitly; frontend metadata is cached and
    # round-robin sampling alone would not establish which worker was checked.
    for worker in list(pool._workers.values()):
        request = ModelRequestMessage(
            model_name=model.name, model_version=model.version, method_name="metadata"
        )
        worker.send_request(request)
        response = await asyncio.wait_for(
            pool._dispatcher._async_responses.schedule_and_wait(request, worker), 5
        )
        metadata = response.return_value
        assert metadata.name == model.name
        assert metadata.versions == model.settings.versions
        assert metadata.platform == model.settings.platform


@pytest.mark.parametrize(
    "old_version,failed_version",
    [("1", None), ("1", "2"), (None, "2"), (None, None), ("1", "1")],
)
async def test_failed_load_preserves_every_committed_worker(
    settings, sum_model_settings, old_version, failed_version
):
    # Purpose: Exercise ordinary load failure across versioned/unversioned and same-
    # version identity combinations.
    # Expect: Compensating cleanup must preserve the exact committed model and an
    # unrelated model on every worker, with routing restored.
    # Method: Load trusted models on two real workers, fail ErrorModel preparation,
    # await recovery and address each worker directly for metadata.
    settings.model_operation_timeout = 10
    pool = InferencePool(settings)
    await pool.start()
    registry = MultiModelRegistry(
        on_model_load=[pool.load_model],
        on_model_unload=[pool.unload_model],
        model_operation_timeout=10,
    )
    committed = sum_model_settings.model_copy(deep=True)
    committed.parameters.version = old_version
    try:
        old = await registry.load(committed)
        unrelated_settings = committed.model_copy(deep=True)
        unrelated_settings.name = "unrelated-version-control"
        unrelated = await registry.load(unrelated_settings)
        failing = ModelSettings(
            name=old.name,
            implementation=ErrorModel,
            parameters=ModelParameters(version=failed_version, load_error=True),
        )
        with pytest.raises(Exception):
            await registry.load(failing)
        await asyncio.wait_for(pool._settle_recovery(), 10)
        assert await registry.get_model(old.name, old.version) is old
        assert old.ready
        assert pool.has_model(old.settings)
        assert len(pool._dispatcher._ready_workers) == 2
        await assert_worker_models(pool, old)
        await assert_worker_models(pool, unrelated)
    finally:
        await pool.close()


@pytest.mark.parametrize("outcome", ["error", "late-success", "late-failure"])
async def test_unversioned_partial_load_preserves_versioned_workers(
    settings, sum_model_settings, tmp_path, outcome
):
    # Purpose: Exercise partial unversioned preparation with ordinary error or late
    # success/failure after timeout.
    # Expect: Exact rollback cannot fall through to the healthy versioned default; every
    # worker retains committed configuration and accepts a later retry.
    # Method: Use two real workers and per-PID file barriers, release one
    # acknowledgement first, then settle the other and inspect each process explicitly.
    settings.model_operation_timeout = 10
    pool = InferencePool(settings, on_worker_load=[controlled_worker_load])
    await pool.start()
    registry = MultiModelRegistry(
        on_model_load=[pool.load_model],
        on_model_unload=[pool.unload_model],
        model_operation_timeout=10,
    )
    workers = list(pool._workers.values())
    attempt = None
    try:
        committed = sum_model_settings.model_copy(deep=True)
        committed.parameters.version = "1"
        old = await registry.load(committed)
        unrelated_settings = committed.model_copy(deep=True)
        unrelated_settings.name = "unrelated-partial-control"
        unrelated = await registry.load(unrelated_settings)
        incoming = committed.model_copy(deep=True)
        incoming.parameters.version = None
        incoming.platform = "abandoned-unversioned-platform"
        incoming.parameters.extra["lifecycle_barrier"] = str(tmp_path)
        if outcome != "error":
            registry._model_operation_timeout = 0.5
        attempt = asyncio.create_task(registry.load(incoming))
        await asyncio.wait_for(
            wait_until(lambda: len(list(tmp_path.glob("entered-*"))) == 2), 5
        )
        first, second = workers
        (tmp_path / f"release-{first.pid}").touch()
        await asyncio.wait_for(
            wait_until(lambda: len(pool._dispatcher._async_responses._futures) == 1), 5
        )
        if outcome != "error":
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(attempt), 5)
            with pytest.raises(NoWorkersAvailable):
                pool._dispatcher._get_worker()
        if outcome != "late-success":
            (tmp_path / f"fail-{second.pid}").touch()
        (tmp_path / f"release-{second.pid}").touch()
        if outcome == "error":
            with pytest.raises(Exception) as error:
                await asyncio.wait_for(asyncio.shield(attempt), 10)
            assert not isinstance(error.value, asyncio.TimeoutError)
        await asyncio.wait_for(pool._settle_recovery(), 10)
        assert await registry.get_model(old.name) is old
        assert old.ready
        assert list(pool._worker_registry.models) == [old.settings, unrelated.settings]
        assert len(pool._dispatcher._ready_workers) == 2
        await assert_worker_models(pool, old)
        await assert_worker_models(pool, unrelated)
        registry._model_operation_timeout = 10
        current = await registry.load(committed.model_copy(deep=True))
        assert current.ready
        await assert_worker_models(pool, current)
    finally:
        for worker in workers:
            (tmp_path / f"release-{worker.pid}").touch()
        if attempt is not None:
            await asyncio.gather(attempt, return_exceptions=True)
        await pool.close()
        assert all(not worker.is_alive() for worker in workers)
