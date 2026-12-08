import pytest

from typing import Any

from mlserver.codecs import StringCodec
from mlserver.types import RequestInput, ResponseOutput, Parameters


@pytest.mark.parametrize(
    "payload, expected",
    [
        (["foo", "foo2"], True),
        (["foo", b"foo2"], False),
        ("foo", False),
        (b"foo", False),
    ],
)
def test_can_encode(payload: Any, expected: bool):
    assert StringCodec.can_encode(payload) == expected


@pytest.mark.parametrize(
    "request_input, expected",
    [
        (
            RequestInput(
                name="foo", datatype="BYTES", shape=[1, 1], data=b"hello world"
            ),
            ["hello world"],
        ),
        (
            RequestInput(
                name="foo", datatype="BYTES", shape=[1, 1], data="hello world"
            ),
            ["hello world"],
        ),
        (
            RequestInput(
                name="foo", datatype="BYTES", shape=[1, 1], data=["hello world"]
            ),
            ["hello world"],
        ),
        (
            RequestInput(
                name="foo", datatype="BYTES", shape=[1, 1], data=[b"hello world"]
            ),
            ["hello world"],
        ),
        (
            RequestInput(
                name="foo", datatype="BYTES", shape=[1, 1], data=b"hello world"
            ),
            ["hello world"],
        ),
        (
            RequestInput(
                name="foo",
                datatype="BYTES",
                shape=[2, 1],
                data=["hello world", "hello world"],
            ),
            ["hello world", "hello world"],
        ),
        (
            RequestInput(
                name="foo", datatype="BYTES", shape=[2, 1], data=[b"hey", b"whats"]
            ),
            ["hey", "whats"],
        ),
        (
            RequestInput(name="foo", datatype="BYTES", shape=[1, 1], data=[None]),
            [None],
        ),
    ],
)
def test_decode_input(request_input, expected):
    decoded = StringCodec.decode_input(request_input)

    assert decoded == expected


@pytest.mark.parametrize(
    "decoded, use_bytes, expected",
    [
        (
            ["hello world"],
            True,
            ResponseOutput(
                name="foo",
                shape=[1, 1],
                datatype="BYTES",
                data=[b"hello world"],
                parameters=Parameters(content_type=StringCodec.ContentType),
            ),
        ),
        (
            ["hey", "whats"],
            True,
            ResponseOutput(
                name="foo",
                shape=[2, 1],
                datatype="BYTES",
                data=[b"hey", b"whats"],
                parameters=Parameters(content_type=StringCodec.ContentType),
            ),
        ),
        (
            ["hey", "whats"],
            False,
            ResponseOutput(
                name="foo",
                shape=[2, 1],
                datatype="BYTES",
                data=["hey", "whats"],
                parameters=Parameters(content_type=StringCodec.ContentType),
            ),
        ),
    ],
)
def test_encode_output(decoded, use_bytes, expected):
    response_output = StringCodec.encode_output(
        name="foo", payload=decoded, use_bytes=use_bytes
    )

    assert expected == response_output


@pytest.mark.parametrize(
    "decoded, use_bytes, expected",
    [
        (
            ["hello world"],
            True,
            ResponseOutput(
                name="foo", shape=[1, 1], datatype="BYTES", data=[b"hello world"]
            ),
        ),
        (
            ["hey", "whats"],
            True,
            ResponseOutput(
                name="foo", shape=[2, 1], datatype="BYTES", data=[b"hey", b"whats"]
            ),
        ),
        (
            ["hey", "whats"],
            False,
            ResponseOutput(
                name="foo", shape=[2, 1], datatype="BYTES", data=["hey", "whats"]
            ),
        ),
    ],
)
def test_encode_input(decoded, use_bytes, expected):
    response_output = StringCodec.encode_output(
        name="foo", payload=decoded, use_bytes=use_bytes
    )
    request_input = StringCodec.encode_input(
        name="foo", payload=decoded, use_bytes=use_bytes
    )

    assert request_input.data == response_output.data
    assert response_output.datatype == request_input.datatype
    assert request_input.parameters.content_type == StringCodec.ContentType


def test_decode_input_logical_elements_ndarray_root():
    """The binary parser stores BYTES elements the Unicode path would
    damage (trailing NULs, non-UTF-8 bytes) as an object-dtype array
    flagged with the logical-elements sentinel. The codec decodes the
    ELEMENTS: as_list treats the array as a single element, and
    decode_str's fallback silently rendered it as "" (data loss). A
    plain ndarray root WITHOUT the sentinel keeps the single-element
    behaviour, unchanged from the base."""
    import numpy as np

    from mlserver.codecs.numpy import LOGICAL_BYTES_ELEMENTS, LOGICAL_BYTES_SENTINEL
    from mlserver.types import TensorData

    sentinel_input = RequestInput(
        name="foo",
        datatype="BYTES",
        shape=[1, 2],
        data=TensorData(root=np.array([b"ab", b"cd\x00"], dtype=object)),
        parameters=Parameters(**{LOGICAL_BYTES_ELEMENTS: LOGICAL_BYTES_SENTINEL}),
    )
    assert StringCodec.decode_input(sentinel_input) == ["ab", "cd\x00"]

    # Without the sentinel: the base behaviour — the array is ONE
    # element (decode_str's fallback renders it as ""), so a
    # hand-built array root is not silently reinterpreted.
    plain_input = RequestInput(
        name="foo",
        datatype="BYTES",
        shape=[1, 2],
        data=TensorData(root=np.array([b"ab", b"cd\x00"], dtype=object)),
    )
    assert StringCodec.decode_input(plain_input) == [""]
