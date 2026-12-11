import pytest
import numpy as np

from typing import Any

from mlserver.types import RequestInput, ResponseOutput
from mlserver.codecs import json as json_codec
from mlserver.codecs.json import (
    decode_from_bytelike_json_to_dict,
    encode_to_json_bytes,
    encode_to_json,
    decode_json_input_or_output,
)


@pytest.mark.parametrize(
    "input, expected",
    [
        (b"{}", dict()),
        ("{}", dict()),
        ('{"hello":"world"}', {"hello": "world"}),
        (b'{"hello":"world"}', {"hello": "world"}),
        (b'{"hello":"' + "world".encode("utf-8") + b'"}', {"hello": "world"}),
        (
            b'{"hello":"' + "world".encode("utf-8") + b'", "foo": { "bar": "baz" } }',
            {"hello": "world", "foo": {"bar": "baz"}},
        ),
    ],
)
def test_decode_input(input: str | bytes, expected: dict):
    assert expected == decode_from_bytelike_json_to_dict(input)


@pytest.mark.parametrize(
    # input and expected are flipped here for easier CTRL+C / V
    "expected, input",
    [
        (b"{}", dict()),
        (b'{"hello":"world"}', {"hello": "world"}),
        (b'{"hello":"' + "world".encode("utf-8") + b'"}', {"hello": "world"}),
        (
            b'{"hello":"' + "world".encode("utf-8") + b'","foo":{"bar":"baz"}}',
            {"hello": b"world", "foo": {"bar": "baz"}},
        ),
        (b'{"hello":"caf\xc3\xa9"}', {"hello": "café".encode("utf-8")}),
    ],
)
@pytest.mark.parametrize("use_orjson", [True, False], ids=["orjson", "stdlib"])
def test_encode_input(
    input: Any, expected: bytes, use_orjson: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise both encoders with the same supported payloads, including nested
    # bytes and UTF-8, so the optional stdlib path stays compatible with orjson.
    if use_orjson and json_codec.orjson is None:
        pytest.skip("orjson is unavailable")
    if not use_orjson:
        monkeypatch.setattr(json_codec, "orjson", None)
    assert expected == encode_to_json_bytes(input)


@pytest.mark.parametrize("unsupported", [object(), {1, 2}], ids=["object", "set"])
def test_stdlib_encoder_reports_unsupported_value(
    monkeypatch: pytest.MonkeyPatch, unsupported: Any
) -> None:
    # Purpose: Check that the bytes-compatible fallback delegates other values
    # to the standard JSON encoder with its supported call signature.
    # Expect: TypeError identifies the unsupported value, rather than reporting
    # an extra argument passed to the encoder's already-bound default method.
    # Method: Force the optional orjson fallback and encode a nested unsupported
    # value alongside a supported bytes value through the public codec function.
    monkeypatch.setattr(json_codec, "orjson", None)
    with pytest.raises(
        TypeError,
        match=f"Object of type {type(unsupported).__name__} is not JSON serializable",
    ):
        encode_to_json_bytes({"bytes": b"valid", "unsupported": unsupported})


@pytest.mark.parametrize(
    "payload, expected",
    [
        (
            [[1, 2, 3]],
            [b"[1,2,3]"],
        ),
        (
            [[1], [2, 3], [4, 5, 6]],
            [b"[1]", b"[2,3]", b"[4,5,6]"],
        ),
        (
            [{"a": 1, "b": 2}],
            [b'{"a":1,"b":2}'],
        ),
        (
            [{"a": 1}, {"b": 2, "c": 3}],
            [b'{"a":1}', b'{"b":2,"c":3}'],
        ),
        (
            [np.array([1, 2, 3])],
            [b"[1,2,3]"],
        ),
    ],
)
def test_encode_to_json(payload: list[Any], expected: ResponseOutput):
    response_output = [encode_to_json(elem) for elem in payload]
    assert response_output == expected


@pytest.mark.parametrize(
    "input_or_output, expected",
    [
        (
            RequestInput(
                name="foo",
                shape=[1, 1],
                data=[b"[1,2,3]"],
                datatype="BYTES",
            ),
            [[1, 2, 3]],
        ),
        (
            RequestInput(
                name="foo",
                shape=[3, 1],
                data=[b"[1]", b"[2,3]", b"[4,5,6]"],
                datatype="BYTES",
            ),
            [[1], [2, 3], [4, 5, 6]],
        ),
        (
            RequestInput(
                name="foo",
                shape=[1, 1],
                data=[b'{"a":1,"b":2}'],
                datatype="BYTES",
            ),
            [{"a": 1, "b": 2}],
        ),
        (
            RequestInput(
                name="foo",
                shape=[2, 1],
                data=[b'{"a":1}', b'{"b":2,"c":3}'],
                datatype="BYTES",
            ),
            [{"a": 1}, {"b": 2, "c": 3}],
        ),
        (
            ResponseOutput(
                name="foo",
                shape=[1, 1],
                data=[b"[1,2,3]"],
                datatype="BYTES",
            ),
            [[1, 2, 3]],
        ),
        (
            ResponseOutput(
                name="foo",
                shape=[3, 1],
                data=[b"[1]", b"[2,3]", b"[4,5,6]"],
                datatype="BYTES",
            ),
            [[1], [2, 3], [4, 5, 6]],
        ),
        (
            ResponseOutput(
                name="foo",
                shape=[1, 1],
                data=[b'{"a":1,"b":2}'],
                datatype="BYTES",
            ),
            [{"a": 1, "b": 2}],
        ),
        (
            ResponseOutput(
                name="foo",
                shape=[2, 1],
                data=[b'{"a":1}', b'{"b":2,"c":3}'],
                datatype="BYTES",
            ),
            [{"a": 1}, {"b": 2, "c": 3}],
        ),
    ],
)
def test_decode_json_input_or_output(
    input_or_output: RequestInput | ResponseOutput, expected: Any
):
    assert expected == decode_json_input_or_output(input_or_output)
