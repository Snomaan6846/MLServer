import pytest
import struct

import math

import numpy as np

from mlserver.types import RequestInput, ResponseOutput, TensorData
from mlserver.raw import (
    _pack_bytes,
    _pack_tensor,
    _unpack_bytes,
    _unpack_tensor,
    extract_raw,
    inject_raw,
)
from mlserver.codecs.numpy import NumpyCodec


def test_unpack_bytes():
    raw = b"\x03\x00\x00\x00one\x03\x00\x00\x00two\x05\x00\x00\x00three"
    expected = [b"one", b"two", b"three"]

    unpacked = _unpack_bytes(raw)
    assert unpacked == expected


@pytest.mark.parametrize(
    "unpacked",
    [
        [b"one", b"two", b"three"],
        ["one", "two", "three"],
    ],
)
def test_pack_bytes(unpacked: list[bytes | str]):
    expected = b"\x03\x00\x00\x00one\x03\x00\x00\x00two\x05\x00\x00\x00three"

    packed = _pack_bytes(unpacked)
    assert packed == expected


@pytest.mark.parametrize(
    "tensor",
    [
        # bool
        np.array([[True, False, True]]),
        # uint8
        np.array([[1, 2], [3, 4]], dtype=np.ubyte),
        # uint16
        np.array([[1, 2], [3, 4]], dtype=np.ushort),
        # uint32
        np.array([[1, 2], [3, 4]], dtype=np.uintc),
        # uint64
        np.array([[1, 2], [3, 4]], dtype=np.uint),
        # int8
        np.array([[1], [-2], [3]], dtype=np.byte),
        # int16
        np.array([[1], [-2], [3]], dtype=np.short),
        # int32
        np.array([[1], [-2], [3]], dtype=np.intc),
        # int64
        np.array([[1], [-2], [3]], dtype=np.int_),
        # fp16
        np.array([[1.2, 3.3]], dtype=np.half),
        # fp32
        np.array([[1.2, 3.3]], dtype=np.single),
        # fp64
        np.array([[1.2, 3.3]], dtype=np.double),
    ],
)
def test_unpack_tensor(tensor: np.ndarray):
    request_input = NumpyCodec.encode_input(name="foo", payload=tensor)
    request_input.data = TensorData([])
    raw = tensor.tobytes()

    unpacked = _unpack_tensor(request_input, raw)
    request_input.data = TensorData(unpacked)
    decoded = NumpyCodec.decode_input(request_input)

    np.testing.assert_allclose(decoded, tensor)


@pytest.mark.parametrize(
    "tensor",
    [
        # bool
        np.array([True, False, True]),
        # uint8
        np.array([[1, 2], [3, 4]], dtype=np.ubyte),
        # uint16
        np.array([[1, 2], [3, 4]], dtype=np.ushort),
        # uint32
        np.array([[1, 2], [3, 4]], dtype=np.uintc),
        # uint64
        np.array([[1, 2], [3, 4]], dtype=np.uint),
        # int8
        np.array([[1], [-2], [3]], dtype=np.byte),
        # int16
        np.array([[1], [-2], [3]], dtype=np.short),
        # int32
        np.array([[1], [-2], [3]], dtype=np.intc),
        # int64
        np.array([[1], [-2], [3]], dtype=np.int_),
        # fp16
        np.array([[1.2, 3.3]], dtype=np.half),
        # fp32
        np.array([[1.2, 3.3]], dtype=np.single),
        # fp64
        np.array([[1.2, 3.3]], dtype=np.double),
    ],
)
def test_pack_tensor(tensor: np.ndarray):
    request_input = NumpyCodec.encode_input(name="foo", payload=tensor)
    packed = _pack_tensor(request_input)

    expected = tensor.tobytes()

    assert expected == packed


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_pack_tensor_restores_nan_without_mutating_data(dtype):
    tensor = np.array([[1.5, np.nan, 2.0]], dtype=dtype)
    request_input = NumpyCodec.encode_input(name="foo", payload=tensor)

    packed = _pack_tensor(request_input)

    np.testing.assert_array_equal(np.frombuffer(packed, dtype=dtype), tensor.flatten())
    # The ndarray root keeps NaN in memory (canonicalised at encode time);
    # packing restores it on the wire without touching the in-memory data.
    np.testing.assert_array_equal(request_input.data.root, tensor.flatten())


@pytest.mark.parametrize(
    "tensor",
    [
        # bool (padded >256B: above the small-tensor threshold, the
        # ndarray root this test pins is exercised)
        np.resize(np.array([True, False, True]), 300),
        # uint8
        np.resize(np.array([[1, 2], [-3, 4]], dtype=np.ubyte), (300, 2)),
        # uint16
        np.resize(np.array([[1, 2], [-3, 4]], dtype=np.ushort), (150, 2)),
        # uint32
        np.resize(np.array([[1, 2], [3, 4]], dtype=np.uintc), (80, 2)),
        # uint64
        np.resize(np.array([[1, 2], [3, 4]], dtype=np.uint), (40, 2)),
        # int8
        np.resize(np.array([[1], [-2], [3]], dtype=np.byte), 300),
        # int16
        np.resize(np.array([[1], [-2], [3]], dtype=np.short), 200),
        # int32
        np.resize(np.array([[1], [-2], [3]], dtype=np.intc), 100),
        # int64
        np.resize(np.array([[1], [-2], [3]], dtype=np.int_), 50),
        # fp16
        np.resize(np.array([[1.2, 3.3]], dtype=np.half), (200, 2)),
        # fp32
        np.resize(np.array([[1.2, 3.3]], dtype=np.single), (70, 2)),
        # fp64
        np.resize(np.array([[1.2, 3.3]], dtype=np.double), (35, 2)),
    ],
)
def test_pack_tensor_ndarray_matches_list_representation(tensor: np.ndarray):
    """Packing the ndarray root gives the same bytes as the equivalent
    Python-list representation (the list-based pipeline's form).

    The corpus is above _WIRE_SMALL_TENSOR_BYTES: the ndarray root this
    test's pack-equivalence contract exercises only exists above the
    threshold (below it, the codec degrades to this list representation
    directly — the pack-identity still holds trivially, via the SAME list).
    """
    ndarray_input = NumpyCodec.encode_input(name="foo", payload=tensor)
    assert tensor.nbytes > 256  # the ndarray root leg the test pins
    assert isinstance(ndarray_input.data.root, np.ndarray)

    list_input = RequestInput(
        name=ndarray_input.name,
        datatype=ndarray_input.datatype,
        shape=ndarray_input.shape,
        data=TensorData(ndarray_input.data.root.tolist()),
    )

    assert _pack_tensor(list_input) == _pack_tensor(ndarray_input)


def test_pack_tensor_ndarray_size_mismatch_raises_struct_error():
    tensor = np.array([1.0, 2.0, 3.0], dtype=np.single)
    request_input = NumpyCodec.encode_input(name="foo", payload=tensor)
    request_input.shape = [2, 2]  # declared shape no longer matches the data

    with pytest.raises(struct.error):
        _pack_tensor(request_input)


@pytest.mark.parametrize(
    "inputs, raw_contents, expected",
    [
        # With only raw entries
        (
            [
                RequestInput(name="foo", datatype="BYTES", shape=[3], data=[]),
                RequestInput(name="bar", datatype="FP32", shape=[3, 2], data=[]),
            ],
            [
                b"\x03\x00\x00\x00one\x03\x00\x00\x00two\x05\x00\x00\x00three",
                np.array([1, 2, 3, 4, 5, 6], dtype=np.single).tobytes(),
            ],
            [
                TensorData([b"one", b"two", b"three"]),
                TensorData([1, 2, 3, 4, 5, 6]),
            ],
        ),
        # With mixed entries (i.e. raw and normal)
        (
            [
                RequestInput(name="foo", datatype="BYTES", shape=[3], data=[]),
                RequestInput(
                    name="bar", datatype="FP32", shape=[3, 2], data=[1, 2, 3, 4, 5, 6]
                ),
                RequestInput(name="foo2", datatype="FP32", shape=[2, 2], data=[]),
            ],
            [
                b"\x03\x00\x00\x00one\x03\x00\x00\x00two\x05\x00\x00\x00three",
                np.array([7, 8, 9, 10], dtype=np.single).tobytes(),
            ],
            [
                TensorData([b"one", b"two", b"three"]),
                TensorData([1, 2, 3, 4, 5, 6]),
                TensorData([7, 8, 9, 10]),
            ],
        ),
    ],
)
def test_inject_raw(
    inputs: list[RequestInput], raw_contents: list[bytes], expected: list
):
    with_unpacked_raw = inject_raw(inputs, raw_contents)  # type: ignore[arg-type]

    assert len(with_unpacked_raw) == len(expected)
    for request_input, expected in zip(with_unpacked_raw, expected):
        assert request_input.data == expected


def test_extract_raw():
    inputs = [
        ResponseOutput(
            name="foo", datatype="BYTES", shape=[3], data=[b"one", b"two", b"three"]
        ),
        ResponseOutput(
            name="bar", datatype="FP32", shape=[3, 2], data=[1, 2, 3, 4, 5, 6]
        ),
    ]

    expected = [
        b"\x03\x00\x00\x00one\x03\x00\x00\x00two\x05\x00\x00\x00three",
        np.array([1, 2, 3, 4, 5, 6], dtype=np.single).tobytes(),
    ]

    without_data, raw_contents = extract_raw(inputs)

    assert raw_contents == expected
    assert len(expected) == len(without_data)
    for response_output in without_data:
        assert len(response_output.data) == 0


def test_pack_ndarray_dtype_mismatch_uses_legacy_conversion():
    """An ndarray whose dtype differs from the declaration takes the
    legacy struct semantics (numeric coercion, rejection of
    non-numerics) — never raw storage bytes for a declaration the
    array does not exactly match.

    Regression: an int32 array under FP32 has equal width but wrong
    type — the fast path emitted int32 bytes (silent wire corruption);
    an object dtype matched INT64's width and emitted POINTER bytes.
    """
    import struct as struct_module

    import numpy as np

    from mlserver.raw import _pack_tensor
    from mlserver.types import RequestInput, TensorData

    def pack(datatype, arr):
        return _pack_tensor(
            RequestInput(
                name="i",
                shape=[arr.size],
                datatype=datatype,
                data=TensorData(root=arr),
            )
        )

    # int32 [1] under FP32: struct coerces 1 -> 1.0f (the reference bytes).
    assert pack("FP32", np.array([1], dtype=np.int32)) == struct_module.pack("f", 1)
    # float32 under INT32: struct rejects (the reference behavior).
    with pytest.raises(struct_module.error):
        pack("INT32", np.array([1], dtype=np.float32))
    # Object dtype: struct rejects (no pointer bytes on the wire).
    with pytest.raises(struct_module.error):
        pack("INT64", np.array([b"x"], dtype=object))
    # Exact match still takes the zero-copy path.
    arr = np.array([1.5, -2.5], dtype=np.float32)
    assert pack("FP32", arr) == arr.tobytes()


def test_pack_bool_noncanonical_true_bytes_normalise_to_one():
    """A bool array viewed from uint8 can carry noncanonical true bytes
    (e.g. 0x02 where the wire requires 0x01): packing normalises
    through astype, which maps any nonzero to 1. Pins the guarantee
    the _pack_ndarray BOOL branch documents."""
    arr = np.frombuffer(b"\x02\x00", dtype=np.bool_)
    output = ResponseOutput(
        name="output-0",
        shape=[1, 2],
        datatype="BOOL",
        data=TensorData(root=arr),
    )

    from mlserver.raw import pack

    assert (
        pack(output) == b"\x01\x00"
    ), "noncanonical BOOL true bytes must normalise to 0x01 on the wire"


def test_pack_fp16_noncanonical_nan_canonicalised():
    """A direct FP16 ndarray root with a noncanonical NaN (payload
    bits set) packs the CANONICAL quiet NaN with the sign kept —
    bit-for-bit what the list-path struct conversion emitted."""
    import numpy as np

    from mlserver.raw import pack
    from mlserver.types import ResponseOutput, TensorData

    def fp16_with_bits(bits: int) -> np.ndarray:
        arr = np.array([1.5], dtype=np.float16)
        arr.view(np.uint16)[0] = bits
        return arr

    def out(arr):
        return ResponseOutput(
            name="o", datatype="FP16", shape=[1], data=TensorData(root=arr)
        )

    # positive payload NaN 0x7e01 -> canonical 0x7e00
    assert pack(out(fp16_with_bits(0x7E01))) == bytes([0x00, 0x7E])
    # negative payload NaN 0xfe01 -> canonical 0xfe00 (sign kept)
    assert pack(out(fp16_with_bits(0xFE01))) == bytes([0x00, 0xFE])
    # already-canonical NaN passes through unchanged
    assert pack(out(fp16_with_bits(0x7E00))) == bytes([0x00, 0x7E])
    # finite values keep the zero-copy path (byte-identical)
    assert (
        pack(out(np.array([1.5], dtype=np.float16)))
        == np.array([1.5], dtype="<f2").tobytes()
    )


def test_pack_fp32_signaling_nan_quieted():
    """A direct FP32 ndarray root with a signaling NaN (quiet bit
    clear) packs the QUIET NaN — bit-for-bit what the list-path
    struct conversion emitted (the double round-trip set the quiet
    bit while preserving the payload). Already-quiet NaNs pass
    through; finite arrays keep the zero-copy path."""
    import numpy as np

    from mlserver.raw import pack
    from mlserver.types import ResponseOutput, TensorData

    def fp32_with_bits(bits: int) -> np.ndarray:
        arr = np.array([1.5], dtype=np.float32)
        arr.view(np.uint32)[0] = bits
        return arr

    def out(arr):
        return ResponseOutput(
            name="o", datatype="FP32", shape=[1], data=TensorData(root=arr)
        )

    # signaling NaN 0x7f800001 -> quiet bit set (0x7fc00001)
    assert pack(out(fp32_with_bits(0x7F800001))) == bytes([0x01, 0x00, 0xC0, 0x7F])
    # negative signaling NaN 0xff800001 -> 0xffc00001
    assert pack(out(fp32_with_bits(0xFF800001))) == bytes([0x01, 0x00, 0xC0, 0xFF])
    # already-quiet NaN 0x7fc00000 passes through unchanged
    assert pack(out(fp32_with_bits(0x7FC00000))) == bytes([0x00, 0x00, 0xC0, 0x7F])
    # already-quiet with payload 0x7fc00001 passes through
    assert pack(out(fp32_with_bits(0x7FC00001))) == bytes([0x01, 0x00, 0xC0, 0x7F])
    # finite keeps the zero-copy path
    assert (
        pack(out(np.array([1.5], dtype=np.float32)))
        == np.array([1.5], dtype="<f4").tobytes()
    )


def test_pack_fp16_out_of_range_int_roots_raise_overflow_error():
    """An ndarray root's out-of-range integers under an FP16
    declaration refuse with the struct path's exception: struct
    converts NumPy scalars through __float__ (OverflowError), while
    Python ints take the integer path (struct.error). The legacy
    conversion iterates the raw root, so the element types match the
    pure list-path TensorData iteration (iter(self.root)) exactly."""
    from mlserver.raw import pack
    from mlserver.types import ResponseOutput, TensorData

    for src, values in [
        ("uint16", [0, 65535]),
        ("int32", [2147483648]),
        ("int64", [4611686018427387904]),
        ("uint64", [0, 18446744073709551615]),
    ]:
        root = np.array(values, dtype=src)
        output = ResponseOutput(
            name="o",
            datatype="FP16",
            shape=[len(values)],
            data=TensorData(root=root),
        )
        with pytest.raises(OverflowError):
            pack(output)


def test_pack_fp16_in_range_int_root_bytes_unchanged():
    """In-range integers under float declarations pack to the same
    bytes on both iteration paths (round-to-nearest agrees), so the
    raw-root iteration changes no packed output."""
    from mlserver.raw import pack
    from mlserver.types import ResponseOutput, TensorData

    root = np.array([3, 4], dtype="uint16")
    output = ResponseOutput(
        name="o", datatype="FP16", shape=[2], data=TensorData(root=root)
    )
    assert pack(output) == struct.pack("<2e", 3.0, 4.0)

    root64 = np.array([4611686018427387904], dtype="int64")
    output64 = ResponseOutput(
        name="o", datatype="FP64", shape=[1], data=TensorData(root=root64)
    )
    assert pack(output64) == struct.pack("<d", 4611686018427387904.0)


def test_pack_fp16_list_root_keeps_raw_int_semantics():
    """A LIST root keeps the wrapper's Python values: the list-path
    path packed list elements as-is, so an out-of-range Python int
    under FP16 refuses through struct's integer path (struct.error),
    NOT the NumPy-scalar OverflowError the ndarray root raises."""
    from mlserver.raw import pack
    from mlserver.types import ResponseOutput, TensorData

    output = ResponseOutput(
        name="o", datatype="FP16", shape=[1], data=TensorData(root=[65535])
    )
    with pytest.raises(struct.error):
        pack(output)

    # NaN as None (the JSON form) still restores to NaN for transport
    output_nan = ResponseOutput(
        name="o", datatype="FP32", shape=[1], data=TensorData(root=[None])
    )
    assert pack(output_nan) == struct.pack("<f", float("nan"))


def test_pack_ndarray_subclass_custom_iteration_keeps_legacy_path():
    """An ndarray SUBCLASS with custom __iter__ keeps the legacy
    scalar-conversion path: the list-path struct
    conversion consumed the ITERATOR, so the wire carried the
    subclass's yielded values — the direct buffer path would send the
    STORED memory instead (an INT32 subclass storing 7 and iterating
    8 sent 8 on the wire, not 7). Base ndarrays keep the fast buffer
    path; masked arrays (a subclass) keep routing to the legacy path
    through the same guard."""
    import struct

    import numpy as np

    from mlserver.raw import pack
    from mlserver.types import ResponseOutput, TensorData

    class TrickyArray(np.ndarray):
        """Stores 7, iterates 8 — iteration/buffer divergence."""

        def __iter__(self):
            return iter([8])

    tricky = np.array([7], dtype=np.int32).view(TrickyArray)
    elem = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[1],
        data=TensorData.model_construct(root=tricky),
    )
    assert struct.unpack("<i", pack(elem))[0] == 8

    # a masked array (a subclass) keeps the legacy path: masked FP32
    # entries emit NaN on the wire, not the buffer's fill value
    masked = np.ma.masked_array([1.5], mask=[True], dtype=np.float32)
    masked_elem = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[1],
        data=TensorData.model_construct(root=masked),
    )
    config_value = struct.unpack("<f", pack(masked_elem))[0]
    assert math.isnan(config_value), config_value  # NaN, not the fill

    # a BASE ndarray keeps the fast buffer path (byte-exact storage)
    base = np.array([7], dtype=np.int32)
    base_elem = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[1],
        data=TensorData.model_construct(root=base),
    )
    assert pack(base_elem) == base.tobytes()
