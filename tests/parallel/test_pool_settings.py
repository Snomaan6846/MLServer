"""Exercise pool settings isolation across native worker replacement."""

import asyncio
import json
import multiprocessing
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest

from mlserver.model import MLModel
from mlserver.parallel.registry import InferencePoolRegistry
from mlserver.parallel.worker import Worker
from mlserver.settings import CORSSettings, ModelSettings, Settings
from mlserver.types import InferenceRequest

from ..fixtures import SumModel


@pytest.fixture
def restore_start_method() -> Iterator[None]:
    previous = multiprocessing.get_start_method(allow_none=True)
    yield
    multiprocessing.set_start_method(previous, force=True)


async def _record_worker_settings(model: MLModel) -> MLModel:
    # Read the child's actual configuration, rather than its parent's Worker
    # object: only a native replacement can expose settings passed at respawn.
    worker = multiprocessing.current_process()
    assert isinstance(worker, Worker)
    parameters = model.settings.parameters
    assert parameters is not None and parameters.extra is not None
    directory = Path(parameters.extra["settings_snapshot_directory"])
    snapshot = worker._settings.model_dump(
        mode="json",
        include={
            "parallel_workers",
            "debug",
            "cors_settings",
            "model_operation_timeout",
        },
    )
    (directory / f"{model.name}-{os.getpid()}.json").write_text(json.dumps(snapshot))
    return model


@pytest.mark.usefixtures("restore_start_method")
@pytest.mark.parametrize("transport", ["queue", "zmq"])
async def test_replacement_retains_independent_pool_settings(
    tmp_path: Path,
    sum_model_settings: ModelSettings,
    inference_request: InferenceRequest,
    transport: Literal["queue", "zmq"],
) -> None:
    # Purpose: Protect construction-time settings snapshots through real restart.
    # Expected: A's replacement uses its original scalar and nested settings;
    # B and the idle default pool retain their workers, and A/B still infer.
    # Method: Record settings inside trusted SumModel worker hooks, mutate the
    # caller's Settings and B's nested settings, kill A's worker, then wait for
    # confirmed replay/readiness and compare the replacement's native receipt.
    # These mutations exercise isolation, not a public live-reconfiguration API.
    if transport == "zmq":
        pytest.importorskip("zmq")

    settings = Settings(
        parallel_workers=1,
        parallel_inference_transport=transport,
        debug=False,
        model_operation_timeout=10,
        cors_settings=CORSSettings(allow_headers=["x-initial"]),
        environments_dir=str(tmp_path / "environments"),
        metrics_dir=str(tmp_path / "metrics"),
    )
    registry = InferencePoolRegistry(settings, on_worker_load=[_record_worker_settings])
    workers: list[Worker] = []
    try:
        async with asyncio.timeout(45):
            models: dict[str, MLModel] = {}
            for name in ("model-a", "model-b"):
                config = sum_model_settings.model_copy(deep=True)
                assert config.parameters is not None
                config.name = name
                config.parameters.inference_pool_gid = name
                config.parameters.extra = {"settings_snapshot_directory": str(tmp_path)}
                models[name] = await registry.load_model(SumModel(config))

            default = registry._default_pool
            assert default is not None
            pools = {"default": default, **registry._pools}
            before = {name: set(pool._workers) for name, pool in pools.items()}
            assert set(before) == {"default", "model-a", "model-b"}
            assert all(len(pids) == 1 for pids in before.values())
            assert len(set().union(*before.values())) == 3
            workers.extend(
                worker for pool in pools.values() for worker in pool._workers.values()
            )
            stopped = next(iter(before["model-a"]))
            original = json.loads((tmp_path / f"model-a-{stopped}.json").read_text())
            assert original["parallel_workers"] == 1
            assert original["debug"] is False
            assert original["model_operation_timeout"] == 10
            assert original["cors_settings"]["allow_headers"] == ["x-initial"]

            settings.parallel_workers = 2
            settings.debug = True
            settings.model_operation_timeout = 17
            assert settings.cors_settings is not None
            assert settings.cors_settings.allow_headers is not None
            settings.cors_settings.allow_headers.append("x-caller")
            sibling = pools["model-b"]._settings.cors_settings
            assert sibling is not None and sibling.allow_headers is not None
            sibling.allow_headers.append("x-sibling")

            pool = pools["model-a"]
            pool._workers[stopped].kill()
            while True:
                ready = set(pool._dispatcher._ready_workers)
                if (
                    stopped not in ready
                    and len(ready) == 1
                    and ready == set(pool._workers)
                ):
                    break
                await asyncio.sleep(0.01)
            workers.extend(pool._workers.values())
            replacement = next(iter(ready))
            assert (
                json.loads((tmp_path / f"model-a-{replacement}.json").read_text())
                == original
            )
            assert set(pools["model-b"]._workers) == before["model-b"]
            assert set(default._workers) == before["default"]
            assert len(pool._workers) == 1

            for name, model in models.items():
                response = await model.predict(inference_request)
                assert response.model_name == name
                assert response.model_version == sum_model_settings.version
                assert response.outputs[0].data.root == [6]
    finally:
        await registry.close()

    assert all(worker.exitcode is not None for worker in workers)
    assert all(worker.queues_retired for worker in workers)
