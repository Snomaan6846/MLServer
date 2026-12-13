import pytest
import inspect
import numpy as np
import pandas as pd

from typing import Any

from mlserver.types import InferenceRequest, RequestInput, Parameters, TensorData
from mlserver.codecs import RequestCodec, NumpyCodec, StringCodec
from mlserver.codecs.numpy import NumpyRequestCodec
from mlserver.codecs.pandas import PandasCodec
from mlserver.model import MLModel

from .fixtures import TextModel, TextStreamModel


async def stream_generator(generate_request):
    yield generate_request


async def test_predict_stream_fallback(
    text_model: TextModel,
    generate_request: InferenceRequest,
):
    generator = text_model.predict_stream(stream_generator(generate_request))
    assert inspect.isasyncgen(generator)

    responses = []
    async for response in generator:
        responses.append(response)

    assert len(responses) == 1
    assert len(responses[0].outputs) > 0


async def test_predict_stream(
    text_stream_model: TextStreamModel,
    generate_request: InferenceRequest,
):
    generator = text_stream_model.predict_stream(stream_generator(generate_request))
    assert inspect.isasyncgen(generator)

    responses = []
    async for response in generator:
        responses.append(response)

    ref_text = ["What", " is", " the", " capital", " of", " France?"]
    assert len(responses) == len(ref_text)

    for idx in range(len(ref_text)):
        assert ref_text[idx] == StringCodec.decode_output(responses[idx].outputs[0])[0]


@pytest.mark.parametrize(
    "request_input,expected",
    [
        (
            RequestInput(
                name="foo",
                shape=[2, 2],
                data=[1, 2, 3, 4],
                datatype="INT32",
                parameters=Parameters(
                    content_type=NumpyCodec.ContentType,
                    _decoded_payload=np.array([[1, 2], [3, 4]]),
                ),
            ),
            np.array([[1, 2], [3, 4]]),
        ),
        (
            RequestInput(
                name="foo",
                shape=[17],
                data=b"my unicode string",
                datatype="BYTES",
                parameters=Parameters(
                    content_type=StringCodec.ContentType,
                    _decoded_payload="my unicode string",
                ),
            ),
            ["my unicode string"],
        ),
        (
            RequestInput(
                name="bar",
                shape=[2],
                data=[1, 2],
                datatype="FP32",
                parameters=Parameters(_decoded_payload=None),
            ),
            None,
        ),
        (
            RequestInput(
                name="bar",
                shape=[2],
                data=[1, 2],
                datatype="FP32",
                parameters=Parameters(),
            ),
            TensorData(root=[1, 2]),
        ),
        (
            RequestInput(
                name="bar",
                shape=[2],
                data=[1, 2],
                datatype="FP32",
            ),
            TensorData(root=[1, 2]),
        ),
    ],
)
def test_decode(sum_model: MLModel, request_input: RequestInput, expected: Any):
    decoded = sum_model.decode(request_input)

    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(decoded, expected)  # type: ignore
    else:
        assert decoded == expected  # type: ignore


@pytest.mark.parametrize(
    "inference_request, expected, default_codec",
    [
        # Request with no content type
        (
            InferenceRequest(
                inputs=[
                    RequestInput(
                        name="bar",
                        shape=[2],
                        data=[1, 2],
                        datatype="FP32",
                    )
                ]
            ),
            InferenceRequest(
                inputs=[
                    RequestInput(
                        name="bar",
                        shape=[2],
                        data=[1, 2],
                        datatype="FP32",
                    )
                ]
            ),
            None,
        ),
        # Request with no content type BUT a default codec
        (
            InferenceRequest(
                inputs=[
                    RequestInput(
                        name="bar",
                        shape=[2],
                        data=[1, 2],
                        datatype="FP32",
                    )
                ]
            ),
            np.array([1, 2], dtype=float),
            NumpyRequestCodec,
        ),
        # Request with a content type
        (
            InferenceRequest(
                parameters=Parameters(content_type="np"),
                inputs=[
                    RequestInput(
                        name="bar",
                        shape=[2],
                        data=[1, 2],
                        datatype="FP32",
                    )
                ],
            ),
            np.array([1, 2], dtype=float),
            None,
        ),
        # Request with a content type AND a default codec
        (
            InferenceRequest(
                parameters=Parameters(content_type="np"),
                inputs=[
                    RequestInput(
                        name="bar",
                        shape=[2],
                        data=[1, 2],
                        datatype="FP32",
                    )
                ],
            ),
            np.array([1, 2], dtype=float),
            StringCodec,
        ),
        # Request with a content type at the input level
        (
            InferenceRequest(
                inputs=[
                    RequestInput(
                        name="bar",
                        shape=[1, 3],
                        data=b"abc",
                        datatype="BYTES",
                        parameters=Parameters(content_type="str"),
                    )
                ],
            ),
            InferenceRequest(
                inputs=[
                    RequestInput(
                        name="bar",
                        shape=[1, 3],
                        data=b"abc",
                        datatype="BYTES",
                        parameters=Parameters(
                            content_type="str",
                        ),
                    )
                ],
            ),
            None,
        ),
        # Request combining content type annotations at both the input and
        # request levels
        (
            InferenceRequest(
                parameters=Parameters(content_type=PandasCodec.ContentType),
                inputs=[
                    RequestInput(name="a", datatype="INT64", shape=[3], data=[1, 2, 3]),
                    RequestInput(
                        name="b",
                        datatype="BYTES",
                        shape=[3],
                        data=[b"a", b"b", b"c"],
                        parameters=Parameters(content_type=StringCodec.ContentType),
                    ),
                ],
            ),
            pd.DataFrame({"a": [1, 2, 3], "b": ["a", "b", "c"]}),
            None,
        ),
    ],
)
def test_decode_request(
    sum_model: MLModel,
    inference_request: InferenceRequest,
    expected: Any,
    default_codec: RequestCodec | None,
):
    decoded_request = sum_model.decode_request(inference_request, default_codec)

    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(decoded_request, expected)  # type: ignore
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(decoded_request, expected)  # type: ignore
    else:
        assert decoded_request == expected


def test_caller_default_decode_is_scoped_to_the_call():
    """A caller-supplied default codec's decode result is scoped to
    THAT call: decoding an untagged input with
    default_codec=NumpyCodec must not cache the ndarray as the
    input's decoded payload — a later decode of the same input
    WITHOUT a default returns the raw TensorData (the caller did not
    select a decoder), exactly as the no-decode path behaves. The default's own
    call still returns its decoding, and the sentinel fallback (no
    default) keeps delivering the ndarray for merged batches."""
    import numpy as np

    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.settings import ModelSettings
    from mlserver.types import RequestInput, TensorData
    from tests.fixtures import SumModel

    model = SumModel(ModelSettings(name="m", implementation=SumModel))
    inp = RequestInput(
        name="input-0",
        datatype="FP32",
        shape=[1, 1],
        data=TensorData(root=np.array([[1.5]], dtype=np.float32)),
    )

    # the default's own call: its decoding, returned directly
    first = model.decode(inp, default_codec=NumpyCodec)
    assert isinstance(first, np.ndarray), first

    # a later call WITHOUT the default: the raw data, un-decoded
    second = model.decode(inp)
    assert isinstance(second, TensorData), second


def test_unregistered_content_type_falls_through_to_default():
    """An UNREGISTERED content_type resolves to no codec: the
    caller's default is the next selector — the lookup's None must
    not end the selection, which would return raw TensorData
    where the canonical order falls through to the default codec.
    Scoped to the call, not cached."""
    from mlserver.codecs.string import StringCodec
    from mlserver.settings import ModelSettings
    from mlserver.types import Parameters, RequestInput, TensorData
    from tests.fixtures import SumModel

    model = SumModel(ModelSettings(name="m", implementation=SumModel))
    inp = RequestInput(
        name="foo",
        datatype="BYTES",
        shape=[1, 1],
        data=TensorData(root=["x"]),
        parameters=Parameters(content_type="custom-unregistered"),
    )

    # the default fires after the unsuccessful lookup
    result = model.decode(inp, default_codec=StringCodec)
    assert result == ["x"], result

    # without a default: raw data (no codec selected)
    result2 = model.decode(inp)
    assert isinstance(result2, TensorData), result2


def test_existing_decode_wins_over_default_with_unknown_content_type():
    """An UNREGISTERED explicit content type must not let the
    caller's default override an existing cached decode: the cache
    reflects the codec that was actually selected (a request
    decoded earlier in this test through the StringRequestCodec default), and
    a later decode with a DIFFERENT default returns the cached value
    — the unknown-content-type branch follows the same precedence
    as the no-selector path (existing decode, including a cached
    None, ahead of the default)."""
    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.codecs.string import StringRequestCodec
    from mlserver.settings import ModelSettings
    from tests.fixtures import SumModel

    sum_model = SumModel(ModelSettings(name="m", implementation=SumModel))
    inp = RequestInput(
        name="foo",
        datatype="BYTES",
        shape=[1, 1],
        data=TensorData(root=["abc"]),
        parameters=Parameters(content_type="totally-unknown-codec"),
    )
    request = InferenceRequest(inputs=[inp])
    assert sum_model.decode_request(request, default_codec=StringRequestCodec) == [
        "abc"
    ]
    # type-aware: an ndarray compares elementwise-truthy against the
    # list, so the isinstance guard is what pins the CACHED value
    later = sum_model.decode(inp, default_codec=NumpyCodec)
    assert not isinstance(later, np.ndarray), type(later).__name__
    assert later == ["abc"]


def test_existing_decode_wins_over_caller_default():
    """An EXISTING decoded value (cached by a previous decode or the
    request-level codec) wins over the caller's default codec: the
    cache reflects the codec that was ACTUALLY selected. Without the
    check, a later decode with a different default re-decodes through
    the default's contract — NumPy unpacking an input the string
    codec already decoded — and fails where the first decode
    succeeded. Registered input codecs still run first (an explicit
    or metadata selector re-decodes through its own codec), and the
    default's own result stays uncached."""
    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.codecs.string import StringRequestCodec
    from mlserver.settings import ModelSettings
    from tests.fixtures import SumModel

    sum_model = SumModel(ModelSettings(name="m", implementation=SumModel))
    inp = RequestInput(
        name="foo", datatype="BYTES", shape=[1, 1], data=TensorData(root=[b"hello"])
    )
    request = InferenceRequest(inputs=[inp])

    # the request codec decodes and caches
    assert sum_model.decode_request(request, default_codec=StringRequestCodec) == [
        "hello"
    ]

    # a later decode with a DIFFERENT default honors the cache
    assert sum_model.decode(inp, default_codec=NumpyCodec) == ["hello"]
