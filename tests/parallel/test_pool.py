import os
import pytest
import asyncio
from unittest.mock import Mock

from mlserver.settings import Settings
from mlserver.parallel.pool import InferencePool


def check_pid(pid):
    """
    Check For the existence of a unix pid.

    From https://stackoverflow.com/a/568285/5015573
    """
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    else:
        return True


async def _wait_for_workers(pool: InferencePool, expected: int):
    while len(pool._workers) < expected:
        await asyncio.sleep(0.1)


async def test_get_ready_worker_endpoints_empty_before_activation():
    """A pool retained by the registry but not yet started has no
    dispatcher: the supervisor's restart replay must see an empty set,
    not an assertion failure (which would abort the replay and consume
    a restart attempt)."""
    from mlserver.parallel.pool import InferencePool
    from mlserver.settings import Settings

    settings = Settings(parallel_workers=1)
    pool = InferencePool(settings)

    assert pool.get_ready_worker_endpoints() == {}


async def test_get_ready_worker_endpoints_snapshots_ready_set():
    """After activation the accessor returns the dispatcher's ready
    workers as a snapshot copy."""
    from mlserver.parallel.pool import InferencePool
    from mlserver.settings import Settings

    settings = Settings(parallel_workers=1)
    pool = InferencePool(settings)
    worker = Mock(pid=101)
    pool._owned_dispatcher = Mock()
    pool._owned_dispatcher._ready_workers = {101: worker}

    ready = pool.get_ready_worker_endpoints()

    assert ready == {101: worker}
    # A copy: later dispatcher mutations do not leak into the snapshot.
    pool._owned_dispatcher._ready_workers[202] = Mock(pid=202)
    assert 202 not in ready


async def test_supervisor_path_reload_commits_ready_replacement():
    """A supervisor-driven reload (no registry hook chain) must commit
    the replacement as ready, so the retiring unload PUBLISHES the
    staged version instead of rolling it back."""
    from unittest.mock import AsyncMock

    from mlserver.parallel.messages import ModelUpdateType
    from mlserver.parallel.pool import InferencePool
    from mlserver.settings import ModelSettings, Settings
    from tests.fixtures import SumModel

    settings = Settings(
        parallel_workers=2,
        parallel_inference_transport="zmq",
        frontend_workers=2,
    )
    pool = InferencePool(settings)
    pool._owned_dispatcher = Mock()
    pool._owned_dispatcher._ready_workers = {}
    pool._owned_dispatcher.dispatch_update = AsyncMock(return_value=[])

    model_settings = ModelSettings(name="spr", implementation="tests.fixtures.SumModel")
    first = SumModel(model_settings)
    second = SumModel(model_settings.model_copy(deep=True))

    # Fresh load (no hooks active — the supervisor path).
    await pool.load_model(first)
    assert pool._worker_registry.has_model(model_settings)

    # The reload stages the replacement as READY: the no-hooks commit
    # is final, exactly like the hook-driven one.
    await pool.load_model(second)
    key = pool._model_key(model_settings)
    pending = pool._pending_reload[key]
    assert pending.ready, "the no-hooks commit must mark the replacement ready"

    # The retiring unload publishes the replacement: dispatched as a
    # commit (rollback=False), never a rollback of the staged version.
    await pool.unload_model(first)
    assert key not in pool._pending_reload
    assert pool._worker_registry.has_model(model_settings)
    unload_call = pool._owned_dispatcher.dispatch_update.call_args_list[-1]
    assert unload_call.args[0].update_type == ModelUpdateType.Unload
    assert unload_call.args[0].rollback is False


async def test_retry_after_deadline_outlived_unload_publishes_new_replacement():
    """A retiring unload whose cleanup outlives the caller's deadline
    completes in the background: the replacement is published and the
    old instance retired, but the caller saw a timeout and retries
    with a NEW staged replacement. The retry must publish and promote
    the new replacement — previously it returned early through
    _retired_models and reported success while the PREVIOUS
    replacement still served."""
    from mlserver.parallel.messages import ModelUpdateType
    from mlserver.parallel.pool import InferencePool
    from mlserver.settings import ModelSettings, Settings
    from tests.fixtures import SumModel

    settings = Settings(
        parallel_workers=2,
        parallel_inference_transport="zmq",
        frontend_workers=2,
        model_operation_timeout=0.1,
    )
    pool = InferencePool(settings)
    pool._owned_dispatcher = Mock()
    pool._owned_dispatcher._ready_workers = {}
    release = asyncio.Event()
    dispatched = []

    async def slow_then_fast_dispatch(message):
        # The retiring unload's dispatch outlives the deadline; later
        # dispatches (the retry's promotion) confirm immediately.
        dispatched.append(message)
        if message.update_type == ModelUpdateType.Unload and not release.is_set():
            await release.wait()
        return []

    pool._owned_dispatcher.dispatch_update = slow_then_fast_dispatch

    def tagged(tag):
        return ModelSettings(
            name="spr2",
            implementation="tests.fixtures.SumModel",
            parameters={"extra": {"gen": tag}},
        )

    settings_a, settings_b, settings_c = tagged("A"), tagged("B"), tagged("C")
    a = SumModel(settings_a)
    b = SumModel(settings_b)
    c = SumModel(settings_c)

    # Fresh load of A, then a reload staging B as the ready
    # replacement (the supervisor path commits immediately).
    await pool.load_model(a)
    await pool.load_model(b)
    key = pool._model_key(settings_a)
    assert pool._pending_reload[key].ready

    # The retiring unload of A outlives the deadline: the caller
    # (supervisor) sees the timeout, but publication and retirement
    # already committed locally, and the shielded dispatch finishes in
    # the background.
    with pytest.raises(TimeoutError):
        await pool.unload_model(a)
    assert pool._worker_registry._models[key].parameters.extra["gen"] == "B"
    release.set()
    await pool._settle_recovery()

    # The retry reloads C; the supervisor still holds the stale
    # displaced instance A.
    await pool.load_model(c)
    assert pool._pending_reload[key].settings.parameters.extra["gen"] == "C"

    # The retry's unload of the already-retired A publishes and
    # promotes C instead of silently returning.
    await pool.unload_model(a)

    assert key not in pool._pending_reload
    assert pool._worker_registry._models[key].parameters.extra["gen"] == "C"
    # The promotion is an Unload dispatched as a commit (no rollback).
    promotion_calls = [
        message
        for message in dispatched
        if message.update_type == ModelUpdateType.Unload
    ]
    assert promotion_calls[-1].rollback is False
    assert promotion_calls[-1].model_settings.name == "spr2"


async def test_retry_with_unready_pending_leaves_it_staged():
    """A retired-instance retry whose staged replacement is not yet
    ready must not publish or dispatch: the pending stays staged for
    the operation that can settle it."""
    from unittest.mock import AsyncMock

    from mlserver.parallel.pool import InferencePool
    from mlserver.settings import ModelSettings, Settings
    from tests.fixtures import SumModel

    settings = Settings(
        parallel_workers=2,
        parallel_inference_transport="zmq",
        frontend_workers=2,
    )
    pool = InferencePool(settings)
    pool._owned_dispatcher = Mock()
    pool._owned_dispatcher._ready_workers = {}
    pool._owned_dispatcher.dispatch_update = AsyncMock(return_value=[])

    model_settings = ModelSettings(
        name="spr3", implementation="tests.fixtures.SumModel"
    )
    model = SumModel(model_settings)

    await pool.load_model(model)
    await pool.unload_model(model)  # retired, no pending

    # A staged-but-not-ready pending (a hook-driven load mid-flight).
    pending = Mock(ready=False)
    pool._pending_reload[pool._model_key(model_settings)] = pending

    dispatch_count = pool._owned_dispatcher.dispatch_update.call_count
    await pool.unload_model(model)

    # No publication, no dispatch — the pending survives untouched.
    assert pool._pending_reload[pool._model_key(model_settings)] is pending
    assert pool._owned_dispatcher.dispatch_update.call_count == dispatch_count

    # And with NO pending at all, the retry stays a silent no-op.
    pool._pending_reload.clear()
    await pool.unload_model(model)
    assert pool._owned_dispatcher.dispatch_update.call_count == dispatch_count


async def test_inference_timeout_reaches_owned_dispatcher(tmp_path):
    """The inference_timeout setting must reach the pool's owned
    dispatcher: a wiring break would silently leave every request
    unbounded (or wrongly bounded) with no test noticing."""
    settings = Settings(
        parallel_workers=1,
        inference_timeout=7.5,
        environments_dir=str(tmp_path),
    )
    pool = InferencePool(settings)
    try:
        await pool.start()
        assert pool._dispatcher._inference_timeout == 7.5
    finally:
        await pool.close()


async def test_inference_timeout_defaults_to_unbounded(tmp_path):
    """Without the setting, the owned dispatcher keeps the historical
    unbounded reply wait (None), not an implicit default."""
    settings = Settings(parallel_workers=1, environments_dir=str(tmp_path))
    pool = InferencePool(settings)
    try:
        await pool.start()
        assert pool._dispatcher._inference_timeout is None
    finally:
        await pool.close()
