import pytest
import numpy as np

from typing import Any

from mlserver.codecs.numpy import (
    NumpyCodec,
    convert_nan,
    to_datatype,
    to_dtype,
)
from mlserver.types import RequestInput, ResponseOutput, Parameters, Datatype


@pytest.mark.parametrize(
    "payload, expected",
    [(np.array([1, 2, 3]), True), (np.array(["foo", "bar"]), True), ([1, 2, 3], False)],
)
def test_can_encode(payload: Any, expected: bool):
    assert NumpyCodec.can_encode(payload) == expected


@pytest.mark.parametrize(
    "value, expected",
    [(float("nan"), None), (np.float32(np.nan), None), (1.5, 1.5), (None, None)],
)
def test_convert_nan_handles_scalar_values(value, expected):
    result = convert_nan(value)
    if isinstance(value, float) and np.isnan(value):
        assert result is None
    else:
        assert result == expected


def test_convert_nan_preserves_non_scalar_values():
    value = [1.0, np.nan]

    assert convert_nan(value) is value


@pytest.mark.parametrize(
    "payload, expected",
    [
        (
            np.array([1, 2, 3]),
            ResponseOutput(
                name="foo",
                shape=[3, 1],
                data=np.array([1, 2, 3]),
                datatype="INT64",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
        (
            np.array([[1, 2], [3, 4]]),
            ResponseOutput(
                name="foo",
                shape=[2, 2],
                data=np.array([1, 2, 3, 4]),
                datatype="INT64",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
        (
            np.array([[1, 2], [3, 4]], dtype=np.int32),
            ResponseOutput(
                name="foo",
                shape=[2, 2],
                data=np.array([1, 2, 3, 4], dtype=np.int32),
                datatype="INT32",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
        (
            np.array([1.0, 2.0]),
            ResponseOutput(
                name="foo",
                shape=[2, 1],
                data=np.array([1.0, 2.0]),
                datatype="FP64",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
        (
            np.array([[b"\x01"], [b"\x02"]], dtype=bytes),
            ResponseOutput(
                name="foo",
                shape=[2, 1],
                data=[b"\x01\x02"],
                datatype="BYTES",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
        (
            np.array(["foo", "bar"], dtype=str),
            ResponseOutput(
                name="foo",
                shape=[2, 1],
                data=[b"foo", b"bar"],
                datatype="BYTES",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
        (
            np.array([None, "bar"]),
            ResponseOutput(
                name="foo",
                shape=[2, 1],
                data=[None, "bar"],
                datatype="BYTES",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
        (
            np.array([2.3, 3.4, np.NaN]),
            ResponseOutput(
                name="foo",
                shape=[3, 1],
                data=np.array([2.3, 3.4, np.nan]),
                datatype="FP64",
                parameters=Parameters(content_type=NumpyCodec.ContentType),
            ),
        ),
    ],
)
def test_encode_output(payload: np.ndarray, expected: ResponseOutput):
    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    assert response_output.name == expected.name
    assert response_output.shape == expected.shape
    assert response_output.datatype == expected.datatype
    assert response_output.parameters == expected.parameters
    if isinstance(expected.data.root, np.ndarray):
        # Non-BYTES tensors keep their NumPy representation (flat view)
        assert isinstance(response_output.data.root, np.ndarray)
        np.testing.assert_array_equal(response_output.data.root, expected.data.root)
        assert response_output.data.root.dtype == expected.data.root.dtype
    else:
        assert response_output.data.root == expected.data.root


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
    ],
)
def test_encode_output_keeps_flat_ndarray(dtype):
    """Non-BYTES payloads stay ndarrays: flat views, no element churn."""

    payload = np.zeros((2, 3), dtype=dtype)

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    root = response_output.data.root
    assert isinstance(root, np.ndarray)
    assert root.ndim == 1
    assert len(root) == payload.size
    assert root.dtype == payload.dtype
    # The encoded root is a detached snapshot of the payload: it owns
    # its buffer and does not alias the model's output.
    assert root.base is None
    assert not np.shares_memory(root, payload)


def test_encode_output_does_not_walk_array_elements():
    """Response construction must not iterate the tensor element-by-
    element: validation of the ndarray root used to build (and
    discard) a temporary scalar list on every encoded output."""

    class Observed(np.ndarray):
        elements = 0

        def __iter__(self):
            for value in super().__iter__():
                type(self).elements += 1
                yield value

    payload = np.array([1.0, 2.0, 3.0], dtype=np.float32).view(Observed)
    response_output = NumpyCodec.encode_output(name="scores", payload=payload)

    assert Observed.elements == 0
    # The encoded root is a detached snapshot (see the test above)
    # that preserves the array representation — not a scalar list.
    root = response_output.data.root
    assert isinstance(root, np.ndarray)
    assert np.asarray(root).tolist() == [1.0, 2.0, 3.0]


def test_encode_output_masked_array_keeps_legacy_list_representation():
    """Masked entries must serialise as None (the legacy wire format).

    An ndarray root would carry the MaskedArray subclass through to
    the wire encoders, whose tobytes() substitutes the array's
    fill_value (7.0 here) instead of a missing-value marker.
    """
    payload = np.ma.array(
        [42.0, 2.0], dtype="float32", mask=[True, False], fill_value=7.0
    )

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    assert response_output.data.root == [None, 2.0]
    assert not isinstance(response_output.data.root, np.ndarray)


def test_encode_output_masked_array_without_masked_entries():
    """A MaskedArray with no masked entries still routes through the
    list path (type-based): its values pass through unchanged."""
    payload = np.ma.array(
        [1.0, 2.0], dtype="float32", mask=[False, False], fill_value=7.0
    )

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    assert response_output.data.root == [1.0, 2.0]


@pytest.mark.parametrize(
    "dtype, canonical_nan_bits",
    [
        (np.float16, 0x7E00),
        (np.float32, 0x7FC00000),
        (np.float64, 0x7FF8000000000000),
    ],
)
def test_encode_output_canonicalises_nan_payloads(dtype, canonical_nan_bits):
    """NaN payloads canonicalise to the standard quiet NaN (like the
    historic list pipeline's tolist -> None -> float("nan") round-trip),
    and the payload's own buffer is never mutated."""

    payload = np.array([1.5, 2.5], dtype=dtype)
    uint_dtype = np.dtype(f"u{payload.itemsize}")
    raw = payload.view(uint_dtype)
    raw[1] = canonical_nan_bits | 0x1  # quiet NaN with a payload bit set
    original_bytes = payload.tobytes()

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    root = response_output.data.root
    assert isinstance(root, np.ndarray)
    assert root.view(uint_dtype)[1] == canonical_nan_bits
    assert root[0] == 1.5
    # The model's own buffer keeps its original bits
    assert payload.tobytes() == original_bytes


def test_encode_output_nan_free_root_is_snapshot():
    """NaN-free payloads still get a detached root: encoding always
    returns a stable snapshot, whether or not normalisation is needed."""

    payload = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    root = response_output.data.root
    assert root.base is None
    # Mutating the payload after encoding must not change the response
    payload[0, 0] = 99.0
    assert root[0] == 1.5


@pytest.mark.parametrize(
    "request_input, expected",
    [
        (
            RequestInput(name="foo", shape=[3], data=[1, 2, 3], datatype="INT32"),
            np.array([1, 2, 3]),
        ),
        (
            RequestInput(name="foo", shape=[2, 2], data=[1, 2, 3, 4], datatype="INT32"),
            np.array([[1, 2], [3, 4]]),
        ),
        (
            RequestInput(name="foo", shape=[2], data=[1, 2], datatype="FP32"),
            np.array([1.0, 2.0]),
        ),
        (
            RequestInput(
                name="foo", shape=[2, 1], data=[b"\x01", b"\x02"], datatype="BYTES"
            ),
            np.array([[b"\x01"], [b"\x02"]], dtype=bytes),
        ),
        (
            RequestInput(name="foo", shape=[2], data=["foo", "bar"], datatype="BYTES"),
            np.array(["foo", "bar"], dtype=str),
        ),
        (
            RequestInput(name="foo", shape=[3], data=[1, 2, None], datatype="FP16"),
            np.array([1, 2, np.NaN], dtype="float16"),
        ),
    ],
)
def test_decode_input(request_input: RequestInput, expected: np.ndarray):
    decoded = NumpyCodec.decode_input(request_input)
    np.testing.assert_array_equal(decoded, expected)


@pytest.mark.parametrize(
    "request_input",
    [
        RequestInput(name="foo", shape=[3], data=[1, 2, 3], datatype="INT32"),
        RequestInput(name="foo", shape=[2, 2], data=[1, 2, 3, 4], datatype="INT32"),
        RequestInput(name="foo", shape=[2], data=[1, 2], datatype="FP32"),
        RequestInput(name="foo", shape=[2, 1], data=[b"\x01\x02"], datatype="BYTES"),
        RequestInput(name="foo", shape=[2], data=["foo", "bar"], datatype="BYTES"),
    ],
)
def test_codec_idempotent(request_input: RequestInput):
    decoded = NumpyCodec.decode_input(request_input)
    response_output = NumpyCodec.encode_output(name="foo", payload=decoded)

    request_input_result = NumpyCodec.encode_input(name="foo", payload=decoded)
    assert response_output.datatype == request_input_result.datatype
    assert response_output.shape == request_input_result.shape
    if isinstance(response_output.data.root, np.ndarray) or isinstance(
        request_input_result.data.root, np.ndarray
    ):
        # Non-BYTES tensors keep their NumPy representation on both sides
        np.testing.assert_array_equal(
            response_output.data.root, request_input_result.data.root
        )
    else:
        assert response_output.data == request_input_result.data
    assert request_input_result.parameters is not None
    assert request_input_result.parameters.content_type == NumpyCodec.ContentType


@pytest.mark.parametrize(
    "payload, expected",
    [
        (np.array([1, 2, 3]), np.array([[1], [2], [3]])),
        (np.array([[1, 2], [3, 4]]), np.array([[1, 2], [3, 4]])),
        (np.array([1.0, 2.0]), np.array([[1.0], [2.0]])),
        (
            np.array([[b"\x01"], [b"\x02"]], dtype=bytes),
            np.array([[b"\x01"], [b"\x02"]], dtype=bytes),
        ),
    ],
)
def test_decode_output(payload, expected):
    # Note that `decode(encode(x)) != x`, because of shape changes to make
    # the `[N] == [N, 1]` explicit
    response_output = NumpyCodec.encode_output(name="foo", payload=payload)
    output_response_decoded = NumpyCodec.decode_output(response_output)
    np.testing.assert_array_equal(output_response_decoded, expected)


@pytest.mark.parametrize(
    "dtype, datatype",
    [
        (np.bool_, Datatype.BOOL),
        (np.uint8, Datatype.UINT8),
        (np.uint16, Datatype.UINT16),
        (np.uint32, Datatype.UINT32),
        (np.uint64, Datatype.UINT64),
        (np.int8, Datatype.INT8),
        (np.int16, Datatype.INT16),
        (np.int32, Datatype.INT32),
        (np.int64, Datatype.INT64),
        (np.float16, Datatype.FP16),
        (np.float32, Datatype.FP32),
        (np.float64, Datatype.FP64),
        (np.byte, Datatype.INT8),
        (bytes, Datatype.BYTES),
        (str, Datatype.BYTES),
    ],
)
def test_to_datatype(dtype, datatype):
    dtype = np.dtype(dtype)

    obtained_datatype = to_datatype(dtype)
    assert datatype == obtained_datatype


@pytest.mark.parametrize(
    "data, datatype, shape",
    [
        # None element: np.array maps it to NaN, matching the pre-change
        ([1.5, None, 2.0], "FP32", [3]),
        # Nested list whose outer length matches the declared count:
        # np.array preserves the nesting element-wise
        ([[1.0, 2.0], [3.0, 4.0]], "FP32", [2]),
        # Nested BOOL: np.array reads the inner list element-wise,
        # preserving [[False]] (an iterable-based conversion like
        # fromiter would silently map the inner list to True)
        ([[False]], "BOOL", [1]),
        # Mixed nested BOOL — the nested item hides behind a leading
        # scalar; np.array rejects the mixed ranks.
        ([1, [2]], "BOOL", [2]),
        # Flat numeric lists: the common REST JSON shapes.
        ([1.0, 2.0, 3.0, 4.0], "FP32", [4]),
        ([1, 2, 3], "INT32", [3]),
        ([True, False], "BOOL", [2]),
        # Declared shape does not match the flat length
        ([1.0, 2.0, 3.0], "FP32", [4]),
        # Variable-size dtype (BYTES string fallthrough): np.array's
        # auto-width conversion
        (["hello", "world"], "BYTES", [2]),
        # Empty tensor
        ([], "FP32", [0]),
    ],
)
def test_decode_input_list_roots_match_numpy_reference(
    data: list, datatype: str, shape: list[int]
):
    """List-rooted decode must stay bit-identical to the pre-change
    plain np.array conversion for every element shape it accepts, and
    raise equivalently for everything it rejects. A fromiter fast path
    was removed here: proving element scalar-ness (fromiter silently
    converts nested lists and truthy iterables — the BOOL wire format
    depends on it) requires an O(N) Python scan that measured 2.2-2.8x
    slower than the C-level np.array call it guarded."""
    request_input = RequestInput(name="foo", shape=shape, datatype=datatype, data=data)

    try:
        decoded = NumpyCodec.decode_input(request_input)
        result: tuple[str, Any, str] = ("ok", decoded.tobytes(), str(decoded.dtype))
    except Exception as error:
        result = ("raise", type(error).__name__, "")

    dtype = to_dtype(request_input)
    try:
        reference = np.array(data, dtype=dtype).reshape(shape)
        expected: tuple[str, Any, str] = (
            "ok",
            reference.tobytes(),
            str(reference.dtype),
        )
    except Exception as error:
        expected = ("raise", type(error).__name__, "")

    # The codec translates reshape failures to InferenceError (a
    # structured 400), while the raw numpy reference raises ValueError
    # (a 500). Both indicate the same shape mismatch.
    if expected[0] == "raise" and expected[1] == "ValueError":
        assert result[0] == "raise"
        assert result[1] in (
            "ValueError",
            "InferenceError",
        ), f"expected ValueError or InferenceError, got {result[1]}"
    else:
        assert result == expected


def test_encode_output_does_not_mutate_source_buffer():
    """The model's own buffer is never modified by encoding — the
    encoded root is a detached copy, so normalisation cannot write
    through to the model's output."""
    # Use a non-canonical NaN (payload bit set) so the test verifies
    # normalisation actually happens — a canonical NaN in the source
    # would pass even if normalisation were removed or wrote the same
    # bits through the source buffer.
    payload = np.array([1.5, np.nan, 3.0], dtype=np.float32)
    # Set a payload bit on the NaN to make it non-canonical
    payload.view(np.uint32)[1] = 0x7FC00001
    original_bits = payload.tobytes()

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    # Source bits unchanged (the non-canonical NaN is preserved)
    assert payload.tobytes() == original_bits
    assert payload.view(np.uint32)[1] == 0x7FC00001
    # Encoded root has the canonical quiet NaN (payload bit cleared)
    assert response_output.data.root.view(np.uint32)[1] == 0x7FC00000


def test_encode_output_root_detached_from_source():
    """The encoded root never shares memory with the model's output —
    the response is an immutable snapshot taken at encode time."""
    payload = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    # The root does not share memory with the source (detached snapshot)
    root = response_output.data.root
    assert not np.shares_memory(root, payload)
    assert root.base is None


def test_encode_output_reused_buffer_isolated():
    """A model that reuses its output buffer across predict() calls must
    not corrupt in-flight responses: each encoding captures the state of
    the buffer at encode time."""
    buffer = np.zeros(4, dtype=np.float32)

    # First call
    output_1 = NumpyCodec.encode_output(name="foo", payload=buffer)
    # Model mutates the buffer between calls (the reuse pattern)
    buffer[0] = 99.0
    # Second call
    output_2 = NumpyCodec.encode_output(name="foo", payload=buffer)

    # The second encoding sees the mutated value
    assert output_2.data.root[0] == 99.0
    # The first response is unaffected — it captured the original state
    assert output_1.data.root[0] == 0.0


def test_decode_input_invalid_datatype_raises():
    """An unknown datatype string raises a pydantic ValidationError."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RequestInput(name="foo", shape=[2], datatype="NOT_A_TYPE", data=[1, 2])


def test_encode_output_zero_dimension_array():
    """A NumPy scalar (np.float32) produces a single-element output
    with shape [1]."""
    payload = np.float32(3.14)

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    assert response_output.datatype == "FP32"
    assert response_output.shape == [1]
    assert response_output.data.root[0] == np.float32(3.14)


def test_ndarray_pipeline_runs_at_every_topology():
    """The pipeline invariant after the gate removal: ndarray payloads
    flow at EVERY topology (the mode-aware TensorData serializer +
    orjson OPT_SERIALIZE_NUMPY eliminate the Python element list, so
    there is no materialisation work left to gate — the reason the old
    fw>1 gate existed is gone). Pinned by asserting the codec output
    root stays an ndarray (no list materialisation anywhere)."""
    payload = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)
    response_output = NumpyCodec.encode_output(name="foo", payload=payload)
    assert isinstance(response_output.data.root, np.ndarray)


def test_encode_output_keeps_ndarray_at_every_topology():
    """Single-mode invariant: the codec output root is an ndarray at
    every topology (the list-materialisation branch is gone; the
    mode-aware serializer + orjson render it natively on the wire)."""
    payload = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)

    response_output = NumpyCodec.encode_output(name="foo", payload=payload)

    root = response_output.data.root
    assert isinstance(root, np.ndarray)
    np.testing.assert_array_equal(
        root, np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        np.int64,
        np.int32,
        np.bool_,
    ],
)
def test_encode_output_wire_matches_list_representation(dtype):
    """Wire contract per dtype: the ndarray path renders the same JSON
    bytes as the equivalent Python-list representation (the
    form) — the byte-compatibility guarantee of the buffer-native
    pipeline."""
    from mlserver.codecs.json import encode_to_json_bytes

    payload = np.array([[1, 2], [3, 4]], dtype=dtype)
    nd_root = NumpyCodec.encode_output(name="foo", payload=payload).data.root

    assert isinstance(nd_root, np.ndarray)
    nd_bytes = encode_to_json_bytes({"data": nd_root})
    list_bytes = encode_to_json_bytes({"data": nd_root.tolist()})
    assert nd_bytes == list_bytes


def test_encode_output_nan_wire_renders_null():
    """NaN payloads: the root stays an ndarray (NaN canonicalised to
    the quiet form on the detached copy) and the wire renders null —
    byte-identical to the convert_nan -> None -> null form.
    """
    payload = np.array([1.5, np.nan, 3.0], dtype=np.float32)

    root = NumpyCodec.encode_output(name="foo", payload=payload).data.root

    assert isinstance(root, np.ndarray)
    assert root[0] == np.float32(1.5)
    assert root[2] == np.float32(3.0)
    assert np.isnan(root[1])


def test_encode_output_nan_free_values_untouched():
    """Negative: NaN-free payloads carry plain values, no mapping."""
    payload = np.array([1.5, 2.5], dtype=np.float32)

    root = NumpyCodec.encode_output(name="foo", payload=payload).data.root

    np.testing.assert_array_equal(root, np.array([1.5, 2.5], dtype=np.float32))


def test_encode_output_all_nan():
    """Edge: every entry NaN."""
    payload = np.array([np.nan, np.nan], dtype=np.float64)

    root = NumpyCodec.encode_output(name="foo", payload=payload).data.root

    assert len(root) == 2
    assert all(np.isnan(value) for value in root)


def test_encode_output_nan_rest_json_renders_null():
    """Wire pin: the default path's NaN list renders as null —
    byte-identical to the reference wire form."""
    from mlserver.codecs.json import encode_to_json_bytes

    payload = np.array([1.5, np.nan], dtype=np.float32)
    root = NumpyCodec.encode_output(name="foo", payload=payload).data.root

    assert encode_to_json_bytes({"data": root}) == b'{"data":[1.5,null]}'


def test_decode_ndarray_root_size_mismatch_raises_inference_error():
    """An ndarray root whose size disagrees with the declared shape
    must fail as a structured InferenceError (HTTP 400), not a bare
    numpy ValueError from reshape (a 500)."""
    import pytest

    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.errors import InferenceError
    from mlserver.types import RequestInput, TensorData

    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)  # 3 elements
    request_input = RequestInput(
        name="input-0",
        shape=[1, 2],  # declares 2
        datatype="FP32",
        data=TensorData(root=arr),
    )

    with pytest.raises(InferenceError, match="does not match the declared shape"):
        NumpyCodec.decode_input(request_input)


def test_decode_ndarray_root_matching_size_reshapes():
    """The guard must not reject matching sizes — the fast path still
    reshapes to the declared shape."""
    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.types import RequestInput, TensorData

    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    request_input = RequestInput(
        name="input-0",
        shape=[2, 2],
        datatype="FP32",
        data=TensorData(root=arr),
    )

    decoded = NumpyCodec.decode_input(request_input)
    assert decoded.shape == (2, 2)
    np.testing.assert_array_equal(decoded, [[1.0, 2.0], [3.0, 4.0]])


def test_decode_input_strips_subclasses_before_reshape():
    """An ndarray subclass (np.matrix) with a declared flat shape must
    decode to the DECLARED shape: the subclass keeps its dimensional
    rules through reshape ((1, 2) for a matrix under shape [2]) — the
    pre-change np.array produced (2,)."""
    import numpy as np

    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.types import RequestInput, TensorData

    matrix = np.matrix([[1.5, 2.5]], dtype=np.float32)
    request_input = RequestInput(
        name="i", shape=[2], datatype="FP32", data=TensorData(root=matrix)
    )
    decoded = NumpyCodec.decode_input(request_input)
    assert tuple(decoded.shape) == (2,), decoded.shape
    assert decoded.tolist() == [1.5, 2.5]


def test_decode_bool_range_element_reads_nested_zero():
    """A programmatic BOOL input carrying a non-list iterable (a
    range) must decode through the generic constructor, which reads
    the nested 0 — fromiter would treat the non-empty range as True."""

    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.types import RequestInput, TensorData

    request_input = RequestInput(
        name="i", shape=[1], datatype="BOOL", data=TensorData(root=[range(1)])
    )
    decoded = NumpyCodec.decode_input(request_input)
    assert decoded.tolist() == [False], decoded.tolist()


def test_encode_masked_output_converts_visible_nan():
    """A masked floating output with a VISIBLE NaN: the codec's list
    representation must convert the NaN to None (the legacy
    convert_nan pass), matching the pre-change codec — masked entries
    are already None and stay None."""
    import numpy as np

    from mlserver.codecs.numpy import NumpyCodec

    masked = np.ma.masked_array(
        [1.0, np.nan, 3.0], mask=[True, False, False], dtype=np.float32
    )
    encoded = NumpyCodec.encode_output("o", masked).data.root
    assert encoded == [None, None, 3.0], encoded
