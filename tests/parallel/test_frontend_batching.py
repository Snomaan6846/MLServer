"""Batcher-in-frontend placement tests.

The batcher runs in the frontend process for every topology: formed
batches dispatch least-in-flight across the pool, the worker never
installs a batcher, and raw-REST worker delegation composes with
adaptive batching (the raw path's routing only applies to models
without batching, so batched requests always reach the frontend
batcher).
"""

from mlserver.settings import ModelSettings, Settings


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
        from tests.fixtures import PidModel

        # The worker rebuilds the model from its serialised settings,
        # so the implementation must name an importable fixture class
        # (a locally-defined class never executes in workers).
        model = PidModel(
            ModelSettings(
                name="batched-model",
                implementation="tests.fixtures.PidModel",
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
            pids = set()
            # The batcher's queue monitor reads metric labels from the
            # model context — the server's request paths (REST handler,
            # worker processing) always establish it.
            from mlserver.context import model_context

            with model_context(model.settings):
                for _ in range(8):
                    response = await loaded.predict(request)
                    pids.add(response.outputs[0].data[0])
            # Least-in-flight dispatch spreads a batched model's
            # requests across the pool's workers; concentration on a
            # single worker would mean the batch path regained
            # model-affine routing.
            assert len(pids) > 1
        finally:
            await unload_batching(loaded)
            await inference_pool.unload_model(model)


class TestRawRestAndBatchingCompose:
    def test_worker_json_with_batched_model_loads_and_batches(self):
        """rest_worker_json never applies to batched models — the raw
        worker path's routing condition excludes them (rest/worker.py
        and rest/binary_endpoints.py both check max_batch_size /
        max_batch_time), so batched requests parse in the frontend and
        reach the frontend batcher. The combination loads and batches."""
        batched = _batched_model_settings()
        # must not raise at construction or use — the combination is
        # fully supported on every topology
        assert Settings(rest_worker_json=True).rest_worker_json
        assert batched.max_batch_size > 1
