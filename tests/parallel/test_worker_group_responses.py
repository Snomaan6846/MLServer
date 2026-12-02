import asyncio

import pytest

from mlserver.model import MLModel
from mlserver.parallel.errors import WorkerError
from mlserver.parallel.messages import ModelUpdateMessage, ModelUpdateType
from mlserver.parallel.pool import InferencePool
from mlserver.parallel.worker import Worker
from mlserver.registry import MultiModelRegistry


OUTCOMES = [
    "interrupted-group",
    "cancelled-group",
    "mixed-base-group",
    "success",
    "rejection",
    "mixed-group",
]
INTERRUPTED = {"interrupted-group", "cancelled-group"}


def worker_hook_error(outcome: str) -> BaseException | None:
    interrupted = WorkerError(asyncio.CancelledError())
    if outcome == "interrupted-group":
        return ExceptionGroup("load", [ExceptionGroup("nested", [interrupted])])
    if outcome == "cancelled-group":
        return BaseExceptionGroup("load", [asyncio.CancelledError()])
    if outcome == "mixed-base-group":
        return BaseExceptionGroup(
            "load", [asyncio.CancelledError(), ValueError("rejected")]
        )
    if outcome == "rejection":
        return ValueError("rejected")
    if outcome == "mixed-group":
        return ExceptionGroup("load", [interrupted, ValueError("rejected")])
    assert outcome == "success"
    return None


async def grouped_worker_load(model: MLModel) -> MLModel:
    """Exercise real worker hooks without introducing another runtime fixture."""
    await asyncio.sleep(0)
    parameters = model.settings.parameters
    assert parameters is not None
    error = worker_hook_error((parameters.extra or {})["worker_hook_outcome"])
    if error is not None:
        raise error
    return model


@pytest.mark.parametrize("outcome", OUTCOMES)
async def test_model_update_group_reply(
    settings, responses, sum_model_settings, mocker, outcome
):
    candidate = None
    unload = None
    error = worker_hook_error(outcome)

    async def load_hook(model):
        nonlocal candidate, unload
        candidate = model
        unload = mocker.spy(model, "unload")
        await asyncio.sleep(0)
        if error is not None:
            raise error
        return model

    registry = MultiModelRegistry(on_model_load=[load_hook])
    worker = Worker(settings, responses)
    worker._model_registry = registry
    update = ModelUpdateMessage(
        update_type=ModelUpdateType.Load, model_settings=sum_model_settings
    )
    async with asyncio.timeout(10):
        try:
            reply = await worker._process_model_update(update)
            assert reply.id == update.id
            assert candidate is not None
            assert unload is not None
            if error is None:
                assert reply.exception is None
                assert list(await registry.get_models()) == [candidate]
                unload.assert_not_awaited()
            else:
                assert isinstance(reply.exception, WorkerError)
                assert reply.exception._interrupted is (outcome in INTERRUPTED)
                assert not reply.exception._settlement_pending
                assert not list(await registry.get_models())
                assert not registry._models
                unload.assert_awaited_once()
        finally:
            if sum_model_settings.name in registry._models:
                await registry.unload(sum_model_settings.name)
        assert not registry._models


@pytest.mark.parametrize("fatal_type", [SystemExit, KeyboardInterrupt, GeneratorExit])
@pytest.mark.parametrize("grouped", [False, True])
async def test_model_update_preserves_fatal_errors(
    settings, responses, sum_model_settings, mocker, fatal_type, grouped
):
    fatal = fatal_type("fatal")
    error = (
        BaseExceptionGroup("fatal load", [ValueError("rejected"), fatal])
        if grouped
        else fatal
    )
    worker = Worker(settings, responses)
    worker._model_registry = MultiModelRegistry()
    mocker.patch.object(worker._model_registry, "load", side_effect=error)
    update = ModelUpdateMessage(
        update_type=ModelUpdateType.Load, model_settings=sum_model_settings
    )
    with pytest.raises(type(error)) as raised:
        await worker._process_model_update(update)
    assert raised.value is error


@pytest.mark.parametrize("fatal_stage", ["load", "cleanup"])
async def test_fatal_group_propagates_when_load_and_cleanup_fail(
    settings, responses, sum_model_settings, mocker, fatal_stage
):
    fatal = BaseExceptionGroup(fatal_stage, [ValueError("failed"), GeneratorExit()])
    primary = fatal if fatal_stage == "load" else ValueError("rejected")
    secondary = fatal if fatal_stage == "cleanup" else ValueError("unload failed")
    unload = mocker.AsyncMock(side_effect=[secondary, True])

    async def hook(model):
        mocker.patch.object(model, "unload", unload)
        raise primary

    registry = MultiModelRegistry(on_model_load=[hook])
    worker = Worker(settings, responses)
    worker._model_registry = registry
    update = ModelUpdateMessage(
        update_type=ModelUpdateType.Load, model_settings=sum_model_settings
    )
    try:
        with pytest.raises(BaseExceptionGroup) as raised:
            await worker._process_model_update(update)
        assert raised.value is fatal
        assert not list(await registry.get_models())
        owner = registry._models[sum_model_settings.name]
        (cleanup,) = owner._cleanup_tasks.values()
        assert cleanup.exception() is secondary
        unload.assert_awaited_once()
    finally:
        if sum_model_settings.name in registry._models:
            await registry.unload(sum_model_settings.name)
    assert unload.await_count == 2
    assert not registry._models


@pytest.mark.parametrize("transport", ["queue", "zmq"])
@pytest.mark.parametrize("outcome", OUTCOMES)
async def test_frontend_acknowledges_worker_group_reply(
    settings, sum_model_settings, transport, outcome
):
    if transport == "zmq":
        pytest.importorskip("zmq")
    settings.parallel_workers = 1
    settings.parallel_inference_transport = transport
    settings.model_operation_timeout = 10
    candidate = sum_model_settings.model_copy(deep=True)
    assert candidate.parameters is not None
    candidate.parameters.extra = {"worker_hook_outcome": outcome}
    pool = InferencePool(settings, on_worker_load=[grouped_worker_load])
    registry = MultiModelRegistry(
        on_model_load=[pool.load_model], on_model_unload=[pool.unload_model]
    )
    workers = []
    async with asyncio.timeout(45):
        try:
            await pool.start()
            workers = list(pool._workers.values())
            if outcome == "success":
                await registry.load(candidate)
                assert pool.has_model(candidate)
            else:
                with pytest.raises(WorkerError) as raised:
                    await registry.load(candidate)
                assert raised.value._interrupted is (outcome in INTERRUPTED)
                assert not raised.value._settlement_pending
                await pool._settle_recovery()
                assert not pool.has_model(candidate)
                assert not list(await registry.get_models())
            assert registry.has_load_failure(candidate) is (
                outcome != "success" and outcome not in INTERRUPTED
            )
            assert not pool._dispatcher._pending_load_settlements
        finally:
            try:
                if candidate.name in registry._models:
                    await registry.unload(candidate.name)
            finally:
                await pool.close()
        assert not registry._models
        assert all(worker.exitcode is not None for worker in workers)
        assert all(worker.queues_retired for worker in workers)
