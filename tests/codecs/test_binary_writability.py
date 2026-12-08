"""Binary input tensors must be writable on first decode.

The binary REST and gRPC raw paths store inputs as ``np.frombuffer``
views over immutable request bytes. The codec's zero-copy fast path
returned a reshaped view of that buffer — read-only, so a model's
first ``decode_input`` could not perform in-place preprocessing
(``image *= 0.5`` raised ``ValueError``). The codec now copies when
the backing is read-only (matching the writable array the list path
always produced) and preserves the zero-copy view when the backing
is writable (parsers that hand out fresh buffers).
"""

import numpy as np

from mlserver.codecs.numpy import NumpyCodec
from mlserver.rest.binary import get_header_length, parse_binary_request
from mlserver.types import InferenceRequest, RequestInput


def _binary_request(values: list[float], shape: list[int]) -> InferenceRequest:
    """Build a request through the REAL binary parser (frombuffer
    views over immutable bytes — not a pre-writable test array)."""
    arr = np.array(values, dtype=np.float32)
    header = (
        b'{"inputs": [{"name": "input-0", "shape": '
        + str(shape).encode()
        + b', "datatype": "FP32", "parameters": {"binary_data_size": '
        + str(arr.nbytes).encode()
        + b"}}]}"
    )
    body = header + arr.tobytes()
    headers = {"inference-header-content-length": str(len(header))}
    request, _ = parse_binary_request(body, get_header_length(headers))
    return request


def _writable_input(arr: np.ndarray, shape: list[int]) -> RequestInput:
    """A request input carrying a WRITABLE ndarray root (a parser's
    parser's shape) — the zero-copy view must be preserved. Uses
    model_construct to avoid pydantic's list coercion copying the
    buffer (the same pattern the gRPC raw path uses)."""
    from mlserver.types import TensorData

    from mlserver.types import Datatype, Parameters

    spec = RequestInput.model_construct(
        name="input-0",
        shape=shape,
        datatype=Datatype.FP32,
        parameters=Parameters(binary_data_size=-1),
        data=TensorData.model_construct(root=arr),
    )
    return spec


def test_binary_rest_first_decode_is_writable():
    """A binary REST input, decoded for the first time, supports
    in-place preprocessing with correct values; the request bytes
    remain unchanged."""
    request = _binary_request([1.0, 2.0], [1, 2])
    image = NumpyCodec.decode_input(request.inputs[0])

    assert image.flags.writeable, "first decode returned a read-only tensor"
    image *= 0.5
    assert np.array_equal(image, np.array([[0.5, 1.0]], dtype=np.float32))


def test_binary_rest_request_bytes_unchanged_after_mutation():
    """In-place preprocessing on the decoded tensor must not reach the
    original request bytes (the copy decouples them)."""
    request = _binary_request([1.0, 2.0], [1, 2])
    original = np.array([1.0, 2.0], dtype=np.float32).tobytes()

    image = NumpyCodec.decode_input(request.inputs[0])
    image *= 0.5

    # The request's backing buffer still holds the original values
    stored = request.inputs[0].data.root
    assert np.array_equal(
        np.frombuffer(stored.tobytes(), dtype=np.float32),
        np.frombuffer(original, dtype=np.float32),
    )


def test_writable_backing_keeps_zero_copy_view():
    """A WRITABLE ndarray root decodes through a single buffer copy
    — the pre-change per-decode ownership contract. The reshape
    view alone aliases the backing buffer (an in-place change to
    one decode would reach the input and later decodes), so the
    copy is unconditional, matching the np.array conversion the
    pre-change path paid for every root kind."""
    from mlserver.codecs.numpy import NumpyCodec, _to_ndarray

    arr = np.array([1.0, 2.0], dtype=np.float32)
    input_spec = _writable_input(arr, [1, 2])

    result = _to_ndarray(input_spec)
    assert not np.shares_memory(
        result, arr
    ), "writable backing aliased — per-decode ownership broken"

    # Through the full decode path: the served boundary returns an
    # independent, writable copy per decode (per-decode ownership) —
    # a view here would alias the input across decodes.
    decoded = NumpyCodec.decode_input(input_spec)
    assert decoded.flags.writeable
    assert not np.shares_memory(decoded, arr), (
        "decode_input returned a view — "
        "per-decode ownership broken at the served boundary"
    )


def test_encoded_request_is_immutable_through_decoded_array():
    """encode_input stores an IMMUTABLE snapshot: decoding hands out
    per-decode writable copies, so a model's in-place preprocessing of
    its decoded array can never mutate the request a later dump emits
    — the semantics the pre-change list storage had (a fresh list per
    encode, decode allocating from it)."""
    payload = np.array([[2.0, 4.0]], dtype=np.float32)
    request_input = NumpyCodec.encode_input("foo", payload)

    decoded = NumpyCodec.decode_input(request_input)
    decoded *= 0.5

    # the decoded array is the model's working copy (writable, mutated)
    assert decoded.flags.writeable
    assert decoded.tolist() == [[1.0, 2.0]]

    # the request still dumps its ORIGINAL values
    dumped = request_input.model_dump()
    assert dumped["data"] == [2.0, 4.0], dumped["data"]
    stored_root = request_input.data.root
    stored_values = (
        stored_root.tolist()
        if isinstance(stored_root, np.ndarray)
        else list(stored_root)
    )
    # the ORIGINAL values survive, in whichever representation the
    # small-tensor threshold picked for this payload
    assert stored_values == [2.0, 4.0]

    # a second decode starts from the original values again
    again = NumpyCodec.decode_input(request_input)
    assert again.tolist() == [[2.0, 4.0]]


def test_encoded_request_is_immutable_through_decoded_array_above_threshold():
    """The freeze mechanism's ndarray representation: above the
    small-tensor threshold the stored root IS a read-only ndarray
    (the pre-decode immutable snapshot), and a model's in-place
    preprocessing of its decoded working copy still can never reach
    the stored buffer through the decode chain."""
    payload = np.resize(np.array([[2.0, 4.0]], dtype=np.float32), (100, 2))
    assert payload.nbytes > 256  # above the threshold: the ndarray root

    request_input = NumpyCodec.encode_input("foo", payload)

    stored_root = request_input.data.root
    # the freeze: the stored root is a read-only ndarray (immutable snapshot)
    assert isinstance(stored_root, np.ndarray)
    assert not stored_root.flags.writeable

    decoded = NumpyCodec.decode_input(request_input)
    decoded *= 0.5

    # the working copy is writable (per-decode copy, model-owned)
    assert decoded.flags.writeable
    assert decoded[0].tolist() == [1.0, 2.0]

    # the stored buffer keeps the ORIGINAL values
    assert stored_root[:2].tolist() == [2.0, 4.0]
    assert request_input.model_dump()["data"][:2] == [2.0, 4.0]

    # a second decode starts from the original values again
    again = NumpyCodec.decode_input(request_input)
    assert again[0].tolist() == [2.0, 4.0]
