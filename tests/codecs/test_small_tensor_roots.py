"""Small-tensor wire roots: the codec's wiring of representation by
payload size.

Non-BYTES payloads of at most _WIRE_SMALL_TENSOR_BYTES degrade to the plain
element list (the pre-ndarray representation); larger payloads keep the
native buffer. Both representations render byte-identically on the wire.
"""

import numpy as np
import pytest

from mlserver.codecs.numpy import NumpyCodec, _WIRE_SMALL_TENSOR_BYTES
from mlserver.rest.utils import encode_inference_response_bytes
from mlserver.types import InferenceResponse, TensorData


def _encode_root(payload: np.ndarray) -> tuple:
    output = NumpyCodec.encode_output(name="o", payload=payload)
    return output.data.root, output


@pytest.mark.parametrize(
    "payload",
    [
        np.array([[True, False]], dtype=np.bool_),
        np.array([[1, 2]], dtype=np.int64),
        np.array([[-1, 2]], dtype=np.int32),
        np.array([[1.5, 2.5]], dtype=np.float64),
        np.array([[1.5, 2.5]], dtype=np.float32),
        np.array([[1.5, 2.5]], dtype=np.float16),
        np.zeros((0, 2), dtype=np.float32),
        np.asfortranarray(np.arange(16, dtype=np.float32).reshape(4, 4)),
    ],
)
def test_small_root_degrades_to_list(payload: np.ndarray) -> None:
    assert payload.nbytes <= _WIRE_SMALL_TENSOR_BYTES
    root, _ = _encode_root(payload)
    assert type(root) is list
    assert root == payload.reshape(-1).tolist()


def test_boundary_is_inclusive() -> None:
    # 64 float32 elements == exactly 256 bytes: the threshold is inclusive
    payload = np.zeros(64, dtype=np.float32)
    assert payload.nbytes == _WIRE_SMALL_TENSOR_BYTES
    root, _ = _encode_root(payload)
    assert type(root) is list


def test_above_threshold_keeps_ndarray() -> None:
    payload = np.zeros(65, dtype=np.float32)
    assert payload.nbytes > _WIRE_SMALL_TENSOR_BYTES
    root, _ = _encode_root(payload)
    assert isinstance(root, np.ndarray)


def test_compact_scope_is_fp32_only() -> None:
    """The documented contract scopes rest_json_compact_floats to FP32
    (performance.md: "applies to NumPy-backed FP32 tensor data"). Non-FP32
    dtypes always take the list conversion regardless of the flag — the
    ndarray root for a small INT32 or FP64 has no compact benefit and a
    larger IPC payload."""
    from mlserver.codecs.json import _CompactFloatsFlag

    non_fp32_cases: list[tuple[np.ndarray]] = [
        (np.array([1.1, 2.2], dtype=np.float64),),
        (np.array([1, 2], dtype=np.int32),),
        (np.array([1, 2], dtype=np.int64),),
        (np.array([True, False], dtype=np.bool_),),
    ]
    for compact in (False, True):
        _CompactFloatsFlag.set_default(compact)
        try:
            for (arr,) in non_fp32_cases:
                root, _ = _encode_root(arr)
                root_type = type(root).__name__
                assert type(root) is list, (
                    f"compact={compact}, dtype={arr.dtype}: expected list, "
                    f"got {root_type} — the compact feature's documented "
                    f"scope is FP32 only"
                )
        finally:
            _CompactFloatsFlag.set_default(False)


def test_bytes_inputs_take_the_bytes_branch_unchanged() -> None:
    # BYTES-declared inputs return from the codec's dedicated BYTES handling
    # before the size gate applies (encode_str converts each str element to
    # utf-8 bytes; byte arrays pack their whole buffer)
    strings = np.array([["foo"]], dtype=np.str_)
    root, _ = _encode_root(strings)
    assert root == [b"foo"]

    raw = np.array([[b"ab"]], dtype=np.bytes_)
    root, _ = _encode_root(raw)
    assert root == [b"ab"]


def test_small_input_root_is_list() -> None:
    payload = np.array([[1.0, 2.0]], dtype=np.float32)
    request_input = NumpyCodec.encode_input(name="i", payload=payload)
    assert type(request_input.data.root) is list


def test_canonical_nan_list_root_renders_null() -> None:
    # A noncanonical NaN bit pattern must canonicalise before the small-root
    # conversion: build the payload by bit-viewing uint32 words (np.float32(int)
    # would construct an ordinary float, not a NaN)
    payload = np.array([[0x7FC00000, 0x7FC00001]], dtype=np.uint32).view(np.float32)
    assert np.isnan(payload).all()
    output = NumpyCodec.encode_output(name="o", payload=payload)
    assert type(output.data.root) is list
    response = InferenceResponse(model_name="m", outputs=[output])
    body = encode_inference_response_bytes(response).decode()
    assert '"data":[null,null]' in body


def test_list_and_native_roots_render_byte_identically() -> None:
    tiny = InferenceResponse(
        model_name="m",
        outputs=[NumpyCodec.encode_output("o", np.zeros((1, 2), np.float32))],
    )
    with_list_root = tiny.model_copy(deep=True)
    output = with_list_root.outputs[0]
    output.data = TensorData(root=[0.0, 0.0])
    assert encode_inference_response_bytes(tiny) == encode_inference_response_bytes(
        with_list_root
    )


def test_source_array_not_mutated_by_small_encode() -> None:
    payload = np.array([[1.0, 2.0]], dtype=np.float32)
    root, _ = _encode_root(payload)
    assert root == [1.0, 2.0]
    assert np.array_equal(payload, np.array([[1.0, 2.0]], dtype=np.float32))
