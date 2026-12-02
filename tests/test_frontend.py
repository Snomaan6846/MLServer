"""Tests for the frontend_workers setting and supervisor."""

import pytest

from mlserver.settings import Settings


def test_frontend_workers_defaults_to_zero():
    """Default is 0 — the single-process behaviour, no supervisor."""
    settings = Settings()
    assert settings.frontend_workers == 0


def test_frontend_workers_accepts_zero():
    """0 is the direct server: no supervisor, any transport, any pool."""
    settings = Settings(frontend_workers=0)
    assert settings.frontend_workers == 0


def test_frontend_workers_accepts_positive():
    settings = Settings(frontend_workers=4, parallel_inference_transport="zmq")
    assert settings.frontend_workers == 4


def test_frontend_workers_rejects_negative():
    with pytest.raises(Exception):
        Settings(frontend_workers=-1)


def test_frontend_workers_ge1_with_queue_raises():
    """queue + any supervised topology is a startup validation error."""
    with pytest.raises(ValueError, match="frontend_workers=4.*requires.*zmq"):
        Settings(
            frontend_workers=4,
            parallel_inference_transport="queue",
        )


def test_frontend_workers_1_with_queue_raises():
    """frontend_workers=1 is the supervised topology, so the queue transport is
    rejected there exactly as at any higher count."""
    with pytest.raises(ValueError, match="frontend_workers=1.*requires.*zmq"):
        Settings(
            frontend_workers=1,
            parallel_inference_transport="queue",
        )


def test_frontend_workers_ge1_with_zmq_valid():
    """zmq + supervised topology is a valid configuration."""
    settings = Settings(
        frontend_workers=4,
        parallel_inference_transport="zmq",
    )
    assert settings.frontend_workers == 4
    assert settings.parallel_inference_transport == "zmq"


def test_frontend_workers_0_with_queue_valid():
    """frontend_workers=0 (direct server) works with any transport."""
    settings = Settings(
        frontend_workers=0,
        parallel_inference_transport="queue",
    )
    assert settings.frontend_workers == 0


def test_frontend_workers_env_var():
    """MLSERVER_FRONTEND_WORKERS env var works (with zmq transport)."""
    import os

    os.environ["MLSERVER_FRONTEND_WORKERS"] = "3"
    os.environ["MLSERVER_PARALLEL_INFERENCE_TRANSPORT"] = "zmq"
    try:
        settings = Settings()
        assert settings.frontend_workers == 3
    finally:
        del os.environ["MLSERVER_FRONTEND_WORKERS"]
        del os.environ["MLSERVER_PARALLEL_INFERENCE_TRANSPORT"]


def test_frontend_workers_ge1_without_pool_raises():
    """Any supervised topology with parallel_workers=0 is a startup error.

    Without a shared pool every frontend would load its own in-process
    copy of each model, multiplying memory and fragmenting batching.
    """
    with pytest.raises(Exception, match="parallel_workers >= 1"):
        Settings(
            frontend_workers=2,
            parallel_workers=0,
            parallel_inference_transport="zmq",
        )


def test_frontend_workers_1_without_pool_raises():
    """frontend_workers=1 is the supervised topology, so the shared pool is required
    there exactly as at any higher count."""
    with pytest.raises(Exception, match="parallel_workers >= 1"):
        Settings(
            frontend_workers=1,
            parallel_workers=0,
            parallel_inference_transport="zmq",
        )


def test_frontend_workers_ge1_with_pool_valid():
    settings = Settings(
        frontend_workers=3,
        parallel_workers=2,
        parallel_inference_transport="zmq",
    )
    assert settings.frontend_workers == 3


def test_frontend_workers_0_without_pool_valid():
    """Direct server with in-process models keeps working as before."""
    settings = Settings(frontend_workers=0, parallel_workers=0)
    assert settings.parallel_workers == 0


def test_frontend_workers_ge1_without_pool_and_queue_raises_both():
    """Both validators fire; the queue one is checked first."""
    with pytest.raises(Exception):
        Settings(frontend_workers=2, parallel_workers=0)


def test_frontend_max_restarts_defaults_and_validation():
    assert Settings().frontend_max_restarts == 5
    assert Settings(frontend_max_restarts=0).frontend_max_restarts == 0
    with pytest.raises(Exception):
        Settings(frontend_max_restarts=-1)


def test_frontend_workers_upper_bound():
    with pytest.raises(Exception):
        Settings(frontend_workers=65, parallel_inference_transport="zmq")
    assert (
        Settings(
            frontend_workers=64, parallel_inference_transport="zmq"
        ).frontend_workers
        == 64
    )


def test_frontend_workers_one_rejected():
    """A single supervised frontend runs the supervisor and control
    plane without any frontend parallelism — rejected with an
    actionable message."""
    with pytest.raises(ValueError, match="frontend_workers must be 0"):
        Settings(
            frontend_workers=1,
            parallel_workers=1,
            parallel_inference_transport="zmq",
        )


def test_frontend_workers_above_parallel_workers_warns(caplog):
    """More frontends than workers is a valid but wasteful topology:
    the extras add serving CPU without execution capacity and split
    adaptive-batching traffic into smaller batches. A startup warning
    makes the cost visible instead of silent."""
    import logging

    with caplog.at_level(logging.WARNING, logger="mlserver.settings"):
        Settings(
            frontend_workers=4,
            parallel_workers=1,
            parallel_inference_transport="zmq",
        )
    assert any(
        "exceeds parallel_workers" in message for message in caplog.messages
    ), "fw > pw must warn"


def test_frontend_workers_within_parallel_workers_no_warning(caplog):
    """Frontends at or below the worker count is the intended
    supervised shape — no warning."""
    import logging

    with caplog.at_level(logging.WARNING, logger="mlserver.settings"):
        Settings(
            frontend_workers=2,
            parallel_workers=4,
            parallel_inference_transport="zmq",
        )
    assert not any(
        "exceeds parallel_workers" in message for message in caplog.messages
    ), "fw <= pw must not warn"


def test_supervisor_boundary_rejects_frontend_workers_1():
    """The supervisor itself refuses frontend_workers=1: a bypassed
    Settings object (built programmatically, skipping the settings
    validators) must not spawn a zero-parallelism supervisor."""
    from mlserver.frontend import FrontendSupervisor

    # model_construct bypasses every validator: only the supervisor's
    # own boundary check stands between it and an fw=1 spawn.
    bypassed = Settings.model_construct(frontend_workers=1)
    with pytest.raises(ValueError, match="frontend_workers must be 0"):
        FrontendSupervisor(bypassed)


def test_supervisor_boundary_accepts_0_and_2():
    """The boundary check must not over-reject: 0 (the supervisor is
    never used there) and 2 (a valid supervised count) construct
    without error — construction alone spawns nothing."""
    from mlserver.frontend import FrontendSupervisor

    FrontendSupervisor(Settings())
    FrontendSupervisor(Settings.model_construct(frontend_workers=2))
