"""Batcher-in-frontend placement tests.

The batcher runs in the frontend process for every topology: formed
batches dispatch least-in-flight across the pool, the worker never
installs a batcher, and raw-REST worker delegation composes with
adaptive batching (the raw path's routing only applies to models
without batching, so batched requests always reach the frontend
batcher).
"""

import asyncio
import pathlib

from collections.abc import AsyncGenerator

import pytest
from httpx import AsyncClient

from mlserver import ModelSettings, Settings
from mlserver.batching import load_batching, unload_batching
from mlserver.batching.adaptive import AdaptiveBatcher
from mlserver.handlers import DataPlane, ModelRepositoryHandlers
from mlserver.registry import MultiModelRegistry
from mlserver.repository import SchemalessModelRepository
from mlserver.rest import RESTServer


def _batched_model_settings() -> ModelSettings:
    return ModelSettings(
        name="batched-model",
        implementation="tests.fixtures.SumModel",
        max_batch_size=4,
        max_batch_time=0.005,
    )


class TestFrontendBatchingPlacement:
    async def test_batched_model_requests_spread_across_workers(self, inference_pool):
        """With the frontend batcher, formed batches dispatch
        least-in-flight like every other request — a batched model's
        traffic spreads across the pool's workers. Each response
        records the pid of the worker that executed it, so the
        assertion observes the actual distribution, not an API's
        absence."""
        from mlserver.batching import load_batching, unload_batching
        from mlserver.types import InferenceRequest, RequestInput
        from tests.fixtures import SlowPidModel

        # The worker rebuilds the model from its serialised settings,
        # so the implementation must name an importable fixture class
        # (a locally-defined class never executes in workers).
        model = SlowPidModel(
            ModelSettings(
                name="batched-model",
                implementation="tests.fixtures.SlowPidModel",
                max_batch_size=4,
                max_batch_time=0.005,
            )
        )
        loaded = await inference_pool.load_model(model)
        # Install the frontend batcher exactly as the server does:
        # wrap the pool's wrapper AFTER load (the server's _pool_load).
        loaded = await load_batching(loaded)
        try:
            request = InferenceRequest(
                inputs=[RequestInput(name="x", datatype="INT64", shape=[1], data=[1])]
            )
            # The batcher's queue monitor reads metric labels from the
            # model context — the server's request paths (REST handler,
            # worker processing) always establish it.
            from mlserver.context import model_context

            with model_context(model.settings):
                # Dispatch concurrently: with sequential awaited
                # requests each reply completes before the next request
                # forms, so a correct least-in-flight implementation may
                # legitimately route all of them to one worker. The
                # model's brief predict delay keeps a formed batch in
                # flight while the next batch selects its worker.
                responses = await asyncio.gather(
                    *(loaded.predict(request) for _ in range(8))
                )
            pids = {response.outputs[0].data[0] for response in responses}
            # Least-in-flight dispatch spreads a batched model's
            # requests across the pool's workers; concentration on a
            # single worker would mean the batch path regained
            # model-affine routing.
            assert len(pids) > 1, (
                f"all {len(responses)} batched requests executed on one "
                f"worker (pids={pids}) — the batch path concentrated on a "
                f"single worker instead of least-in-flight dispatch"
            )
        finally:
            await unload_batching(loaded)
            await inference_pool.unload_model(model)


def _request_body() -> dict:
    return {
        "inputs": [
            {
                "name": "input-0",
                "shape": [1, 2],
                "datatype": "FP32",
                "parameters": {"content_type": "np"},
                "data": [1.0, 2.0],
            }
        ]
    }


@pytest.fixture
def batcher_spy(monkeypatch) -> dict:
    """Count AdaptiveBatcher.predict invocations in this process."""
    calls = {"count": 0}
    original = AdaptiveBatcher.predict

    async def counting(self, payload):
        calls["count"] += 1
        return await original(self, payload)

    monkeypatch.setattr(AdaptiveBatcher, "predict", counting)
    return calls


@pytest.fixture
async def worker_json_batched_client(
    settings: Settings,
    inference_pool_registry,
    prometheus_registry,
) -> AsyncGenerator[AsyncClient, None]:
    """A direct-server REST app with rest_worker_json=True holding one
    batched model — the composition under test. If the raw worker
    path's routing condition stopped excluding batched models, this
    app's requests would delegate to a worker and never reach the
    frontend batcher."""
    settings = settings.model_copy(update={"rest_worker_json": True})
    registry = MultiModelRegistry(
        on_model_load=[inference_pool_registry.load_model, load_batching],
        on_model_unload=[unload_batching, inference_pool_registry.unload_model],
        model_initialiser=inference_pool_registry.model_initialiser,
    )
    await registry.load(_batched_model_settings())
    try:
        data_plane = DataPlane(settings=settings, model_registry=registry)
        data_plane.startup_complete()
        repo_handlers = ModelRepositoryHandlers(
            repository=SchemalessModelRepository(str(pathlib.Path(__file__).parent)),
            model_registry=registry,
        )
        server = RESTServer(
            settings,
            data_plane=data_plane,
            model_repository_handlers=repo_handlers,
        )
        async with AsyncClient(app=server._app, base_url="http://test") as ac:
            yield ac
    finally:
        try:
            await registry.unload("batched-model")
        except Exception:
            pass


class TestRawRestAndBatchingCompose:
    async def test_worker_json_with_batched_model_loads_and_batches(
        self, worker_json_batched_client: AsyncClient, batcher_spy: dict
    ):
        """rest_worker_json never applies to batched models — the raw
        worker path's routing condition excludes them (rest/worker.py
        checks max_batch_size / max_batch_time), so batched requests
        parse in the frontend and reach the frontend batcher."""
        response = await worker_json_batched_client.post(
            "/v2/models/batched-model/infer", json=_request_body()
        )
        assert response.status_code == 200, response.text
        assert batcher_spy["count"] >= 1, (
            "rest_worker_json routed a batched model's request to the raw "
            "worker path — batched requests must parse in the frontend and "
            "reach the frontend batcher"
        )
        outputs = response.json()["outputs"]
        assert outputs[0]["data"] == [3.0], response.text
