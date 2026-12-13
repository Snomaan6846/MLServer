"""Regression: the batcher saves each request's compact rendering state
at enqueue time so co-batched requests with different compact settings
are detected correctly during prediction.
"""

import pytest

from mlserver.codecs.json import _CompactFloatsFlag
from mlserver.batching.adaptive import AdaptiveBatcher


@pytest.fixture(autouse=True)
def compact_defaults():
    """Reset compact state before and after each test with proper
    token-based reset — a bare _override.set() would leave the override
    non-None and mask the _default for subsequent tests."""
    _CompactFloatsFlag.set_default(False)
    token = _CompactFloatsFlag._override.set(False)
    yield
    _CompactFloatsFlag._override.reset(token)
    _CompactFloatsFlag.set_default(False)


async def test_real_batcher_saves_compact_per_enqueue(
    sum_model,
) -> None:
    """The batcher's enqueue path records each request's compact setting;
    a regression in the save (missing dict, wrong flag read, no write)
    breaks the mixed-batch detection during prediction."""
    batcher = AdaptiveBatcher(sum_model)

    from mlserver.types import InferenceRequest, RequestInput

    req_a = InferenceRequest(
        inputs=[RequestInput(name="i", datatype="FP32", shape=[1, 2], data=[1.0, 2.0])],
    )
    id_a, _ = await batcher._queue_request(req_a)
    assert batcher._request_compact[id_a] is False

    # A request from a different application with compact enabled
    token = _CompactFloatsFlag._override.set(True)
    req_b = InferenceRequest(
        inputs=[RequestInput(name="i", datatype="FP32", shape=[1, 2], data=[3.0, 4.0])],
    )
    id_b, _ = await batcher._queue_request(req_b)
    _CompactFloatsFlag._override.reset(token)
    assert batcher._request_compact[id_b] is True

    # The mixed-batch consumption path (any() detection → ContextVar
    # scope → per-request rendering) is e2e-tested in
    # test_compact_e2e.py through the real predict() flow.

    # cleanup
    batcher._request_compact.clear()
