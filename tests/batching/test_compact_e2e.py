"""End-to-end mixed-batch compact regression: two concurrent predict()
calls — one compact, one default — through the real batcher collector,
prediction, split, and JSON rendering. Verifies the batch ran as ONE
prediction with compact active, and each response renders with its
own application's setting.
"""

import asyncio

import numpy as np

from mlserver.codecs.json import _CompactFloatsFlag
from mlserver.codecs.numpy import NumpyCodec
from mlserver.types import (
    InferenceRequest,
    InferenceResponse,
    Parameters,
    RequestInput,
)
from mlserver.utils import extract_headers


def _fp32_request(req_id: str) -> InferenceRequest:
    return InferenceRequest(
        id=req_id,
        inputs=[RequestInput(name="i", datatype="FP32", shape=[1, 2], data=[1.1, 2.2])],
    )


async def test_mixed_batch_predict_split_and_render(
    sum_model,
) -> None:
    """Drives AdaptiveBatcher.predict() with two concurrent requests
    (compact + default), verifies ONE batch prediction saw compact=True,
    and asserts each response renders with its own compact setting."""
    from mlserver.batching.adaptive import AdaptiveBatcher

    _CompactFloatsFlag.set_default(False)

    batcher = AdaptiveBatcher(sum_model)
    batcher._max_batch_time = 0.5

    compact_observed: list[bool] = []

    async def predict_merged(payload: InferenceRequest):
        """Returns batch-sized FP32 output — the compact setting
        determines whether the root stays ndarray or becomes a list."""
        compact_observed.append(_CompactFloatsFlag.get())
        # Output sized for the whole batch: 2 rows × 2 elements
        values = np.array([[1.1, 2.2], [3.3, 4.4]], dtype=np.float32)
        output = NumpyCodec.encode_output("o", values)
        return InferenceResponse(
            model_name="test",
            outputs=[output],
        )

    batcher._predict_fn = predict_merged

    # ── Concurrent predict: A (default), B (compact) ──
    req_a = _fp32_request("plain-request")
    req_b = _fp32_request("compact-request")

    # Fire A first (starts the collector), then B with compact
    task_a = asyncio.create_task(batcher.predict(req_a))
    await asyncio.sleep(0)  # yield: task A queues and starts collector

    token = _CompactFloatsFlag._override.set(True)
    task_b = asyncio.create_task(batcher.predict(req_b))
    _CompactFloatsFlag._override.reset(token)

    resp_a = await asyncio.wait_for(task_a, timeout=10.0)
    resp_b = await asyncio.wait_for(task_b, timeout=10.0)

    # ── Single-batch assertion: ONE prediction call with compact ──
    assert len(compact_observed) == 1, (
        f"both requests must be in the SAME batch (one prediction call). "
        f"Got {len(compact_observed)} calls: {compact_observed}"
    )
    assert compact_observed[0] is True, (
        f"the batch prediction must have seen compact=True "
        f"from the mixed-batch detection. Saw: {compact_observed}"
    )

    # ── Split: each request gets its own ndarray slice ──
    root_a = resp_a.outputs[0].data.root
    root_b = resp_b.outputs[0].data.root
    assert isinstance(root_a, np.ndarray), (
        f"both roots must be ndarray (compact preserved for batch), "
        f"A got: {type(root_a).__name__}"
    )
    assert isinstance(root_b, np.ndarray), (
        f"both roots must be ndarray (compact preserved for batch), "
        f"B got: {type(root_b).__name__}"
    )

    # ── JSON rendering: each response with its own app setting ──
    from mlserver.rest.utils import encode_inference_response_bytes

    def render(resp: InferenceResponse, compact: bool) -> bytes:
        resp.parameters = Parameters(headers={"Ce-Id": "x"})
        extract_headers(resp)
        t = _CompactFloatsFlag._override.set(compact)
        try:
            return encode_inference_response_bytes(resp)
        finally:
            _CompactFloatsFlag._override.reset(t)

    # B (compact=True): renders its own row [3.3, 4.4] with short repr
    body_b = render(resp_b, compact=True)
    tail_b = body_b[-80:].decode("utf-8", "replace")
    assert (
        b"3.3," in body_b or b"3.3]" in body_b or b"3.3}" in body_b
    ), f"compact response must show short 3.3, got: {tail_b}"
    assert (
        b"3.299999952316284" not in body_b
    ), "compact response must NOT show the widened repr"

    # A (compact=False): renders its own row [1.1, 2.2] with wide repr
    body_a = render(resp_a, compact=False)
    tail_a = body_a[-80:].decode("utf-8", "replace")
    assert (
        b"1.100000023841858" in body_a
    ), f"default response must show widened 1.1, got: {tail_a}"
    assert (
        b"2.200000047683716" in body_a
    ), f"default response must show widened 2.2, got: {tail_a}"

    # ── Cleanup ──
    batcher._request_compact.clear()
    batcher._async_responses.clear()
    _CompactFloatsFlag.set_default(False)
