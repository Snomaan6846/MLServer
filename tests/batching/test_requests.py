import pytest

import numpy as np

from mlserver.types import (
    InferenceRequest,
    RequestInput,
    ResponseOutput,
    InferenceResponse,
    Parameters,
    TensorData,
)
from mlserver.batching.requests import BatchedRequests, _get_parameters


@pytest.mark.parametrize(
    "value, expected",
    [
        ("123", {"foo": ["123"]}),
        (["first", "second"], {"foo": ["first", "second"]}),
        (("first", "second"), {"foo": ["first", "second"]}),
    ],
)
def test_get_parameters_preserves_scalar_values(value, expected):
    response_output = ResponseOutput(
        name="foo",
        datatype="INT32",
        shape=[1],
        data=[1],
        parameters=Parameters(foo=value),
    )

    assert dict(_get_parameters(response_output)) == expected


@pytest.mark.parametrize("value", ["123", 123, False])
@pytest.mark.parametrize("batch_sizes", [(1, 1), (2, 1), (1, 2)])
def test_split_response_preserves_scalar_parameter_for_each_request(value, batch_sizes):
    first_data = list(range(batch_sizes[0]))
    second_data = list(range(batch_sizes[0], sum(batch_sizes)))
    requests = {
        "request-1": InferenceRequest(
            id="request-1",
            inputs=[
                RequestInput(
                    name="input",
                    datatype="INT32",
                    shape=[len(first_data)],
                    data=first_data,
                )
            ],
        ),
        "request-2": InferenceRequest(
            id="request-2",
            inputs=[
                RequestInput(
                    name="input",
                    datatype="INT32",
                    shape=[len(second_data)],
                    data=second_data,
                )
            ],
        ),
    }
    response = InferenceResponse(
        model_name="test-model",
        outputs=[
            ResponseOutput(
                name="output",
                datatype="INT32",
                shape=[sum(batch_sizes)],
                data=first_data + second_data,
                parameters=Parameters(foo=value),
            )
        ],
    )

    split = BatchedRequests(requests).split_response(response)

    assert split["request-1"].outputs[0].parameters.foo == value
    assert split["request-2"].outputs[0].parameters.foo == value
    assert type(split["request-1"].outputs[0].parameters.foo) is type(value)
    assert type(split["request-2"].outputs[0].parameters.foo) is type(value)
    assert split["request-1"].outputs[0].data.root == first_data
    assert split["request-2"].outputs[0].data.root == second_data
    assert split["request-1"].outputs[0].shape == [len(first_data)]
    assert split["request-2"].outputs[0].shape == [len(second_data)]


@pytest.mark.parametrize("batch_sizes", [(2, 1, 1), (1, 2, 1), (2, 3, 2)])
def test_split_response_matches_parameters_to_requests(
    batch_sizes: tuple[int, int, int],
) -> None:
    requests = {
        f"request-{idx}": InferenceRequest(
            id=f"external-{idx}",
            inputs=[
                RequestInput(
                    name="input",
                    datatype="INT32",
                    shape=[batch_size, 2],
                    data=list(range(idx * 10, idx * 10 + batch_size * 2)),
                    parameters=Parameters(
                        tag=f"tag-{idx}",
                        content_type="np",
                        headers={"x-test": "batch"},
                    ),
                )
            ],
        )
        for idx, batch_size in enumerate(batch_sizes)
    }
    batched = BatchedRequests(requests)
    response = InferenceResponse(
        model_name="test-model",
        outputs=[ResponseOutput(**batched.merged_request.inputs[0].model_dump())],
    )

    split = batched.split_response(response)

    for internal_id, request in requests.items():
        output = split[internal_id].outputs[0]
        request_input = request.inputs[0]
        assert split[internal_id].id == request.id
        assert output.parameters == request_input.parameters
        assert output.data == request_input.data
        assert output.shape == request_input.shape


@pytest.mark.parametrize(
    "value",
    [
        "123",
        123,
        False,
        ["123", "456"],
        [123, 456],
        [],
        {},
        {"key": 123},
        {"nested": {"values": []}},
    ],
)
def test_split_response_preserves_parameter_for_single_request(value):
    requests = {
        "request-1": InferenceRequest(
            id="request-1",
            inputs=[
                RequestInput(name="input", datatype="INT32", shape=[2], data=[1, 2])
            ],
        )
    }
    response = InferenceResponse(
        model_name="test-model",
        outputs=[
            ResponseOutput(
                name="output",
                datatype="INT32",
                shape=[2],
                data=[1, 2],
                parameters=Parameters(foo=value),
            )
        ],
    )

    split = BatchedRequests(requests).split_response(response)

    assert split["request-1"].outputs[0].parameters.foo == value


@pytest.mark.parametrize(
    "request_inputs, expected_request_input, expected_minibatch_sizes",
    [
        (
            {
                "req-1": RequestInput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[1, 2, 3],
                    parameters=Parameters(content_type="np"),
                ),
                "req-2": RequestInput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[4, 5, 6],
                ),
                "req-3": RequestInput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[7, 8, 9],
                    parameters=Parameters(foo="bar"),
                ),
            },
            RequestInput(
                name="foo",
                datatype="INT32",
                shape=[3, 3],
                data=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                parameters=Parameters(content_type="np", foo="bar"),
            ),
            {"req-1": 1, "req-2": 1, "req-3": 1},
        ),
        (
            {
                "req-1": RequestInput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[1, 2, 3],
                    parameters=Parameters(content_type="np", foo="bar"),
                ),
                "req-2": RequestInput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[4, 5, 6],
                ),
                "req-3": RequestInput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[7, 8, 9],
                    parameters=Parameters(foo="bar", time="13:00"),
                ),
            },
            RequestInput(
                name="foo",
                datatype="INT32",
                shape=[3, 3],
                data=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                parameters=Parameters(
                    content_type="np", foo=["bar", "bar"], time="13:00"
                ),
            ),
            {"req-1": 1, "req-2": 1, "req-3": 1},
        ),
        (
            {
                "req-1": RequestInput(
                    name="foo",
                    datatype="INT32",
                    shape=[2, 3],
                    data=[1, 2, 3, 10, 11, 12],
                ),
                "req-2": RequestInput(
                    name="foo", datatype="INT32", shape=[1, 3], data=[4, 5, 6]
                ),
                "req-3": RequestInput(
                    name="foo", datatype="INT32", shape=[1, 3], data=[7, 8, 9]
                ),
            },
            RequestInput(
                name="foo",
                datatype="INT32",
                shape=[4, 3],
                data=[1, 2, 3, 10, 11, 12, 4, 5, 6, 7, 8, 9],
            ),
            {"req-1": 2, "req-2": 1, "req-3": 1},
        ),
        (
            {
                "req-1": RequestInput(
                    name="foo", datatype="INT32", shape=[1, 3], data=[[1, 2, 3]]
                ),
                "req-2": RequestInput(
                    name="foo", datatype="INT32", shape=[1, 3], data=[[4, 5, 6]]
                ),
                "req-3": RequestInput(
                    name="foo", datatype="INT32", shape=[1, 3], data=[[7, 8, 9]]
                ),
            },
            RequestInput(
                name="foo",
                datatype="INT32",
                shape=[3, 3],
                data=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            ),
            {"req-1": 1, "req-2": 1, "req-3": 1},
        ),
        (
            {
                "req-1": RequestInput(
                    name="foo", datatype="BYTES", shape=[1, 3], data=b"abc"
                ),
                "req-2": RequestInput(
                    name="foo", datatype="BYTES", shape=[1, 3], data=b"def"
                ),
                "req-3": RequestInput(
                    name="foo", datatype="BYTES", shape=[1, 3], data=b"ghi"
                ),
            },
            RequestInput(
                name="foo",
                datatype="BYTES",
                shape=[3, 3],
                data=b"abcdefghi",
            ),
            {"req-1": 1, "req-2": 1, "req-3": 1},
        ),
        (
            {
                "req-1": RequestInput(
                    name="foo", datatype="BYTES", shape=[1, 3], data="abc"
                ),
                "req-2": RequestInput(
                    name="foo", datatype="BYTES", shape=[1, 3], data="def"
                ),
                "req-3": RequestInput(
                    name="foo", datatype="BYTES", shape=[1, 3], data="ghi"
                ),
            },
            RequestInput(
                name="foo",
                datatype="BYTES",
                shape=[3, 3],
                data="abcdefghi",
            ),
            {"req-1": 1, "req-2": 1, "req-3": 1},
        ),
    ],
)
def test_merge_request_inputs(
    request_inputs: dict[str, RequestInput],
    expected_request_input: RequestInput,
    expected_minibatch_sizes: dict[str, int],
):
    batched = BatchedRequests()
    merged = batched._merge_request_inputs(request_inputs)

    assert merged == expected_request_input
    assert batched._minibatch_sizes == expected_minibatch_sizes


@pytest.mark.parametrize(
    "inference_requests, expected",
    [
        (
            {
                "req-1": InferenceRequest(
                    parameters=Parameters(content_type="np"),
                    inputs=[
                        RequestInput(
                            name="foo", datatype="INT32", data=[1, 2, 3], shape=[1, 3]
                        )
                    ],
                ),
                "req-2": InferenceRequest(
                    parameters=Parameters(foo="bar"),
                    inputs=[
                        RequestInput(
                            name="foo", datatype="INT32", data=[4, 5, 6], shape=[1, 3]
                        )
                    ],
                ),
            },
            InferenceRequest(
                parameters=Parameters(content_type="np", foo="bar"),
                inputs=[
                    RequestInput(
                        name="foo",
                        datatype="INT32",
                        data=[1, 2, 3, 4, 5, 6],
                        shape=[2, 3],
                    )
                ],
            ),
        ),
        (
            {
                "req-1": InferenceRequest(
                    inputs=[
                        RequestInput(
                            name="foo", datatype="INT32", data=[1, 2, 3], shape=[1, 3]
                        ),
                        RequestInput(
                            name="bar", datatype="BYTES", data=b"abc", shape=[1, 3]
                        ),
                    ]
                ),
                "req-2": InferenceRequest(
                    inputs=[
                        RequestInput(
                            name="foo", datatype="INT32", data=[4, 5, 6], shape=[1, 3]
                        ),
                        RequestInput(
                            name="bar", datatype="BYTES", data=b"def", shape=[1, 3]
                        ),
                    ]
                ),
            },
            InferenceRequest(
                inputs=[
                    RequestInput(
                        name="foo",
                        datatype="INT32",
                        data=[1, 2, 3, 4, 5, 6],
                        shape=[2, 3],
                    ),
                    RequestInput(
                        name="bar",
                        datatype="BYTES",
                        data=b"abcdef",
                        shape=[2, 3],
                    ),
                ]
            ),
        ),
    ],
)
def test_merged_request(
    inference_requests: dict[str, InferenceRequest],
    expected: InferenceRequest,
):
    batched = BatchedRequests(inference_requests)
    merged_request = batched.merged_request

    assert merged_request == expected


@pytest.mark.parametrize(
    "minibatch_sizes, response_output, expected",
    [
        (
            {"req-1": 1, "req-2": 1, "req-3": 1},
            ResponseOutput(
                name="foo",
                datatype="INT32",
                shape=[3, 3],
                data=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                parameters=Parameters(
                    content_type="np",
                    foo=["foo_1", "foo_2"],
                    bar=["bar_1", "bar_2", "bar_3"],
                ),
            ),
            [
                ResponseOutput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[1, 2, 3],
                    parameters=Parameters(content_type="np", foo="foo_1", bar="bar_1"),
                ),
                ResponseOutput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[4, 5, 6],
                    parameters=Parameters(content_type="np", foo="foo_2", bar="bar_2"),
                ),
                ResponseOutput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[7, 8, 9],
                    parameters=Parameters(content_type="np", bar="bar_3"),
                ),
            ],
        ),
        (
            {"req-1": 1, "req-2": 1, "req-3": 1},
            ResponseOutput(
                name="foo",
                datatype="INT32",
                shape=[3, 3],
                data=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                parameters=Parameters(content_type="np"),
            ),
            [
                ResponseOutput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[1, 2, 3],
                    parameters=Parameters(content_type="np"),
                ),
                ResponseOutput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[4, 5, 6],
                    parameters=Parameters(content_type="np"),
                ),
                ResponseOutput(
                    name="foo",
                    datatype="INT32",
                    shape=[1, 3],
                    data=[7, 8, 9],
                    parameters=Parameters(content_type="np"),
                ),
            ],
        ),
        (
            {"req-1": 1, "req-2": 1, "req-3": 1},
            ResponseOutput(
                name="foo",
                datatype="BYTES",
                shape=[3, 3],
                data=b"abcdefghi",
            ),
            [
                ResponseOutput(name="foo", datatype="BYTES", shape=[1, 3], data=b"abc"),
                ResponseOutput(name="foo", datatype="BYTES", shape=[1, 3], data=b"def"),
                ResponseOutput(name="foo", datatype="BYTES", shape=[1, 3], data=b"ghi"),
            ],
        ),
        (
            {"req-1": 1, "req-2": 2, "req-3": 1},
            ResponseOutput(
                name="foo",
                datatype="BYTES",
                shape=[4, 3],
                data=b"abcdefjklghi",
            ),
            [
                ResponseOutput(name="foo", datatype="BYTES", shape=[1, 3], data=b"abc"),
                ResponseOutput(
                    name="foo", datatype="BYTES", shape=[2, 3], data=b"defjkl"
                ),
                ResponseOutput(name="foo", datatype="BYTES", shape=[1, 3], data=b"ghi"),
            ],
        ),
    ],
)
def test_split_response_output(
    minibatch_sizes: dict[str, int],
    response_output: ResponseOutput,
    expected: list[ResponseOutput],
):
    batched = BatchedRequests()
    batched._minibatch_sizes = minibatch_sizes
    split = batched._split_response_output(response_output)

    assert list(split.values()) == expected


@pytest.mark.parametrize(
    "inference_requests, inference_response, expected",
    [
        (
            {
                "query-1": InferenceRequest(
                    id="query-1",
                    inputs=[
                        RequestInput(
                            name="bli", datatype="FP32", shape=[1, 1], data=[0]
                        )
                    ],
                ),
                "query-2": InferenceRequest(
                    id="query-2",
                    inputs=[
                        RequestInput(
                            name="bli", datatype="FP32", shape=[1, 1], data=[0]
                        )
                    ],
                ),
            },
            InferenceResponse(
                model_name="sum-model",
                parameters=Parameters(foo="bar"),
                outputs=[
                    ResponseOutput(
                        name="foo",
                        datatype="INT32",
                        shape=[2, 2],
                        data=[1, 2, 3, 4],
                    ),
                    ResponseOutput(
                        name="bar",
                        datatype="BYTES",
                        shape=[2, 3],
                        data=b"abcdef",
                    ),
                ],
            ),
            [
                InferenceResponse(
                    id="query-1",
                    model_name="sum-model",
                    parameters=Parameters(foo="bar"),
                    outputs=[
                        ResponseOutput(
                            name="foo",
                            datatype="INT32",
                            shape=[1, 2],
                            data=[1, 2],
                        ),
                        ResponseOutput(
                            name="bar",
                            datatype="BYTES",
                            shape=[1, 3],
                            data=b"abc",
                        ),
                    ],
                ),
                InferenceResponse(
                    id="query-2",
                    model_name="sum-model",
                    parameters=Parameters(foo="bar"),
                    outputs=[
                        ResponseOutput(
                            name="foo",
                            datatype="INT32",
                            shape=[1, 2],
                            data=[3, 4],
                        ),
                        ResponseOutput(
                            name="bar",
                            datatype="BYTES",
                            shape=[1, 3],
                            data=b"def",
                        ),
                    ],
                ),
            ],
        )
    ],
)
def test_split_response(
    inference_requests: dict[str, InferenceRequest],
    inference_response: InferenceResponse,
    expected: list[InferenceResponse],
):
    batched = BatchedRequests(inference_requests)

    responses = batched.split_response(inference_response)

    assert inference_requests.keys() == responses.keys()
    assert list(responses.values()) == expected


def test_split_response_ndarray_output_data():
    """Ndarray output roots split into per-request views, matching the
    equivalent list-based splits."""
    requests = {
        "request-1": InferenceRequest(
            id="external-1",
            inputs=[
                RequestInput(
                    name="input",
                    datatype="FP32",
                    shape=[3, 2],
                    data=[float(i) for i in range(6)],
                )
            ],
        ),
        "request-2": InferenceRequest(
            id="external-2",
            inputs=[
                RequestInput(
                    name="input",
                    datatype="FP32",
                    shape=[5, 2],
                    data=[float(i) for i in range(6, 16)],
                )
            ],
        ),
    }
    batched = BatchedRequests(requests)
    response = InferenceResponse(
        model_name="test-model",
        outputs=[
            ResponseOutput(
                name="input",
                datatype="FP32",
                shape=[8, 2],
                data=TensorData(np.arange(16, dtype=np.float32)),
            )
        ],
    )

    split = batched.split_response(response)

    np.testing.assert_array_equal(
        split["request-1"].outputs[0].data.root, np.arange(6, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        split["request-2"].outputs[0].data.root, np.arange(6, 16, dtype=np.float32)
    )
    assert split["request-1"].outputs[0].shape == [3, 2]
    assert split["request-2"].outputs[0].shape == [5, 2]

    # The split views serialise to the same JSON as equivalent lists
    list_response = InferenceResponse(
        id="external-1",
        model_name="test-model",
        outputs=[
            ResponseOutput(
                name="input",
                datatype="FP32",
                shape=[3, 2],
                data=TensorData([float(i) for i in range(6)]),
            )
        ],
    )
    assert split["request-1"].model_dump_json() == list_response.model_dump_json()


def test_split_response_multidim_ndarray_output_data():
    """A multidimensional ndarray root (the ndarray validator preserves it)
    must flatten in C-order before the flat-offset slicing — a 2-D root
    slices rows, not elements, producing wrong minibatch assignments.
    Must handle base ndarrays and np.matrix (where ravel preserves rank 2)."""
    requests = {
        "request-1": InferenceRequest(
            id="external-1",
            inputs=[
                RequestInput(
                    name="input",
                    datatype="FP32",
                    shape=[1, 2],
                    data=[1.0, 2.0],
                )
            ],
        ),
        "request-2": InferenceRequest(
            id="external-2",
            inputs=[
                RequestInput(
                    name="input",
                    datatype="FP32",
                    shape=[1, 2],
                    data=[3.0, 4.0],
                )
            ],
        ),
    }
    batched = BatchedRequests(requests)
    # The model returns a 2-D array: [[1,2],[3,4]] with shape [2, 2]
    merged_2d = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    response = InferenceResponse(
        model_name="test-model",
        outputs=[
            ResponseOutput(
                name="output",
                datatype="FP32",
                shape=[2, 2],
                data=TensorData(merged_2d),
            )
        ],
    )

    split = batched.split_response(response)

    # Each request gets exactly its own 2 elements — not the full 2-D array
    np.testing.assert_array_equal(
        split["request-1"].outputs[0].data.root, np.array([1.0, 2.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        split["request-2"].outputs[0].data.root, np.array([3.0, 4.0], dtype=np.float32)
    )

    # np.matrix: ravel() preserves rank 2 (shape (1,4)), so the
    # splitter must use asarray+reshape(-1) for a genuine 1-D view.
    matrix2d = np.matrix([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    matrix_response = InferenceResponse(
        model_name="test-model",
        outputs=[
            ResponseOutput(
                name="output",
                datatype="FP32",
                shape=[2, 2],
                data=TensorData(matrix2d),
            )
        ],
    )
    matrix_split = batched.split_response(matrix_response)
    np.testing.assert_array_equal(
        matrix_split["request-1"].outputs[0].data.root,
        np.array([1.0, 2.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        matrix_split["request-2"].outputs[0].data.root,
        np.array([3.0, 4.0], dtype=np.float32),
    )

    # MaskedArray: asarray would strip the mask and expose fill values;
    # MaskedArray's own ravel gives 1-D while preserving the mask
    # (masked entries render as None on the wire).
    masked2d = np.ma.MaskedArray(
        [[1.0, 2.0], [3.0, 4.0]],
        mask=[[False, True], [False, False]],
        dtype=np.float32,
    )
    masked_response = InferenceResponse(
        model_name="test-model",
        outputs=[
            ResponseOutput(
                name="output",
                datatype="FP32",
                shape=[2, 2],
                data=TensorData(masked2d),
            )
        ],
    )
    masked_split = batched.split_response(masked_response)
    masked_r1 = masked_split["request-1"].outputs[0].data.root
    masked_r2 = masked_split["request-2"].outputs[0].data.root
    assert np.ma.is_masked(
        masked_r1[1]
    ), f"masked entry lost in split — mask must survive (got {masked_r1!r})"
    np.testing.assert_array_equal(masked_r2, np.array([3.0, 4.0], dtype=np.float32))


def test_merge_request_inputs_ndarray_unequal_minibatches():
    """Ndarray-backed inputs with different minibatch sizes must merge
    by concatenating their elements (the list path's sum()
    equivalent): the merged shape declares the flattened total, and a
    list of unequal-length arrays cannot be converted by the decoder."""
    from mlserver.codecs.numpy import NumpyCodec

    req1 = InferenceRequest(
        inputs=[NumpyCodec.encode_input("foo", np.arange(2).reshape(2, 1))]
    )
    req2 = InferenceRequest(
        inputs=[NumpyCodec.encode_input("foo", np.arange(1).reshape(1, 1))]
    )

    batched = BatchedRequests({"req-1": req1, "req-2": req2})
    merged = batched.merged_request.inputs[0]

    assert merged.shape == [3, 1]
    np.testing.assert_array_equal(merged.data.root, np.array([0, 1, 0]))

    # The merged request decodes back to the declared shape.
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.shape == (3, 1)


def test_merge_request_inputs_ndarray_equal_minibatches():
    """Equal-size ndarray minibatches concatenate the same way."""
    from mlserver.codecs.numpy import NumpyCodec

    req1 = InferenceRequest(
        inputs=[NumpyCodec.encode_input("foo", np.array([1, 2]).reshape(2, 1))]
    )
    req2 = InferenceRequest(
        inputs=[NumpyCodec.encode_input("foo", np.array([3, 4]).reshape(2, 1))]
    )

    batched = BatchedRequests({"req-1": req1, "req-2": req2})
    merged = batched.merged_request.inputs[0]

    assert merged.shape == [4, 1]
    np.testing.assert_array_equal(merged.data.root, np.array([1, 2, 3, 4]))


def test_merge_request_inputs_list_backed_still_flattens():
    """The list path keeps its sum() flattening for list-backed data
    (the list-based behaviour, unchanged)."""
    requests = {
        "req-1": InferenceRequest(
            inputs=[
                RequestInput(name="foo", datatype="INT32", data=[1, 2], shape=[2, 1])
            ]
        ),
        "req-2": InferenceRequest(
            inputs=[RequestInput(name="foo", datatype="INT32", data=[3], shape=[1, 1])]
        ),
    }

    batched = BatchedRequests(requests)
    merged = batched.merged_request.inputs[0]

    assert merged.shape == [3, 1]
    assert merged.data.root == [1, 2, 3]


def test_merge_request_inputs_mixed_list_and_ndarray_batches():
    """A list-backed request batched with an ndarray-backed one (a JSON
    request batched with a binary one) must concatenate in either order:
    the list path's sum() broadcasts a list against an ndarray
    ([1,2] + array([3,4]) == [4,6]), silently producing the wrong
    element count for the declared merged shape."""
    from mlserver.codecs.numpy import NumpyCodec

    ndarray_req = InferenceRequest(
        inputs=[NumpyCodec.encode_input("foo", np.array([[3], [4]], dtype=np.int32))]
    )
    list_req = InferenceRequest(
        inputs=[RequestInput(name="foo", datatype="INT32", data=[1, 2], shape=[2, 1])]
    )

    # ndarray-first: elements follow the batch's request order.
    batched = BatchedRequests({"a": ndarray_req, "b": list_req})
    merged = batched.merged_request.inputs[0]
    assert merged.shape == [4, 1]
    np.testing.assert_array_equal(merged.data.root, np.array([3, 4, 1, 2]))

    # list-first: the order that exercises the broadcast hazard instead of
    # concatenating.
    batched = BatchedRequests({"a": list_req, "b": ndarray_req})
    merged = batched.merged_request.inputs[0]
    assert merged.shape == [4, 1]
    np.testing.assert_array_equal(merged.data.root, np.array([1, 2, 3, 4]))

    # The merged request decodes back to the declared shape.
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.shape == (4, 1)


def test_merge_request_inputs_uint64_precision_preserved():
    """The merge must convert entries to the tensor's declared dtype:
    numpy's uint64 + int64 promotion produces float64, which cannot
    represent 2**63 + 1 — the decoder would silently cast the rounded
    value back to uint64."""
    from mlserver.codecs.numpy import NumpyCodec

    ndarray_req = InferenceRequest(
        inputs=[
            # >256B: the entry rides the ndarray representation, so the
            # merge's dtype-conversion path (the precision pin) runs
            NumpyCodec.encode_input("foo", np.full((40, 1), 2**63 + 1, dtype=np.uint64))
        ]
    )
    list_req = InferenceRequest(
        inputs=[RequestInput(name="foo", datatype="UINT64", data=[1], shape=[1, 1])]
    )

    batched = BatchedRequests({"a": ndarray_req, "b": list_req})
    merged = batched.merged_request.inputs[0]

    assert merged.shape == [41, 1]
    assert merged.data.root.dtype == np.uint64
    # The exact integer survives the merge and the decode.
    assert int(merged.data.root[0]) == 2**63 + 1
    # the small list entry merged losslessly as well (Python ints carry
    # arbitrary precision — the by-construction-safety of the list path)
    assert int(merged.data.root[40]) == 1
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.dtype == np.uint64
    assert int(decoded[0][0]) == 2**63 + 1


def test_merge_request_inputs_nested_json_and_ndarray_batches():
    """A JSON request may carry nested data (shape [1,2] -> [[1,2]])
    while ndarray-native ones are flat. concatenate() rejects the
    dimension mismatch instead of merging, so every numeric entry
    flattens before concatenating."""
    from mlserver.codecs.numpy import NumpyCodec

    ndarray_req = InferenceRequest(
        inputs=[
            # >256B: the entry rides the ndarray representation, exercising
            # the concatenate path this test pins (entries >256B stay native)
            NumpyCodec.encode_input(
                "foo",
                np.concatenate(
                    [np.array([[3, 4]]), np.full((1, 126), 3)], axis=1
                ).astype(np.int32),
            )
        ]
    )
    nested_req = InferenceRequest(
        inputs=[
            RequestInput(
                name="foo",
                datatype="INT32",
                data=[[1, 2] + [3] * 126],
                shape=[1, 128],
            )
        ]
    )

    # nested-first: the order that raised a ValueError from
    # concatenate() instead of merging.
    batched = BatchedRequests({"a": nested_req, "b": ndarray_req})
    merged = batched.merged_request.inputs[0]
    assert merged.shape == [2, 128]
    root = np.asarray(merged.data.root)
    np.testing.assert_array_equal(root[0:2], [1, 2])
    # the boundary: the ndarray entry's values follow the nested entry's 128
    np.testing.assert_array_equal(root[128:130], [3, 4])
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.shape == (2, 128)

    # ndarray-first.
    batched = BatchedRequests({"a": ndarray_req, "b": nested_req})
    merged = batched.merged_request.inputs[0]
    assert merged.shape == [2, 128]
    root = np.asarray(merged.data.root)
    np.testing.assert_array_equal(root[0:2], [3, 4])
    # the boundary: the nested entry's values follow the ndarray entry's 128
    np.testing.assert_array_equal(root[128:130], [1, 2])


def test_split_data_ndarray_views_are_read_only():
    """Ndarray splits are views into the merged buffer: they must be
    read-only, so an in-place mutation by a hook raises at the
    mutation site instead of silently corrupting the sibling
    minibatches sharing the buffer."""
    import numpy as np
    import pytest

    from mlserver.batching.requests import BatchedRequests
    from mlserver.types import InferenceRequest, RequestInput, TensorData

    merged = np.arange(6, dtype=np.int64)
    # The requests share their NON-BATCH dimension (2) with different
    # minibatch sizes — the shape-compatibility contract. (Batching
    # [1, 2] with [1, 4] is now refused at merge: the flattened
    # concatenation under a sampled shape mixes requests' rows.)
    requests = {
        "a": InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    shape=[1, 2],
                    datatype="INT64",
                    data=TensorData(root=np.arange(2, dtype=np.int64)),
                )
            ]
        ),
        "b": InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    shape=[2, 2],
                    datatype="INT64",
                    data=TensorData(root=np.arange(4, dtype=np.int64)),
                )
            ]
        ),
    }
    batched = BatchedRequests(requests)
    response_output = ResponseOutput(
        name="foo", shape=[3, 2], datatype="INT64", data=TensorData(root=merged)
    )

    split = batched._split_data(response_output)

    # The merged array itself stays writable; the split views do not
    assert merged.flags.writeable
    for internal_id, data in split.items():
        assert isinstance(data, np.ndarray)
        assert not data.flags.writeable, f"split for {internal_id} is writable"
        with pytest.raises(ValueError):
            data[0] = 99


async def test_binary_rest_parser_output_is_readonly_ndarray():
    """The binary REST PARSER delivers ndarray-backed inputs: a
    binary REST FP32 request parses to a read-only NumPy view (the
    binary extension's contract) — not a list. NOTE on the serving
    path: with batching ENABLED, DataPlane._prepare_payload restores
    ndarray inputs to the public LIST representation before the
    AdaptiveBatcher runs; WITHOUT a batcher the ndarray
    flows compact to the model decode. This test covers the PARSER
    output — the representation every downstream path starts from."""
    import struct

    import numpy as np
    import orjson

    from mlserver.rest.binary import get_header_length, parse_binary_request

    # A binary frame with one FP32 element (the binary extension's
    # raw little-endian representation)
    frame_body = struct.pack("<f", 1.5)
    json_header = orjson.dumps(
        {
            "inputs": [
                {
                    "name": "input-0",
                    "shape": [1, 1],
                    "datatype": "FP32",
                    "parameters": {
                        "binary_data": True,
                        "binary_data_size": len(frame_body),
                    },
                }
            ]
        }
    )
    headers = {
        "content-type": "application/octet-stream",
        "inference-header-content-length": str(len(json_header)),
    }
    body = json_header + frame_body

    payload, binary_elements = parse_binary_request(body, get_header_length(headers))
    assert binary_elements is not None

    # The parsed input's data root is an FP32 ndarray (the read-only
    # view contract) — the parser's output representation; downstream,
    # the restore gate (batching enabled) or the compact flow (no
    # batcher) takes it from here
    root = payload.inputs[0].data.root
    assert isinstance(root, np.ndarray), (
        f"the binary REST parse produced {type(root).__name__}, not an "
        "ndarray — the serving path would take the list merge"
    )
    assert root.dtype == np.float32
    assert not root.flags.writeable  # the read-only view contract
    assert root.reshape(-1).tolist() == [1.5]


def test_split_data_masked_ndarray_views_are_read_only():
    """A MASKED 2-D root's split views must be read-only and carry
    the mask: masked entries render as None on the wire (not the
    fill value), and mutating the view must fail loudly — the same
    writeable=False contract as the plain-ndarray split."""
    import numpy as np

    from mlserver.types import InferenceRequest, RequestInput, TensorData

    def mk_req(rid, values):
        return InferenceRequest(
            id=rid,
            inputs=[
                RequestInput(
                    name="i",
                    datatype="FP32",
                    shape=[1, 2],
                    data=TensorData(root=values),
                )
            ],
        )

    requests = {
        "r1": mk_req("r1", np.array([1.0, 2.0], dtype=np.float32)),
        "r2": mk_req("r2", np.array([3.0, 4.0], dtype=np.float32)),
    }
    batched = BatchedRequests(requests)

    # A MASKED 2-D output root: entry [0, 1] is masked
    masked_2d = np.ma.MaskedArray(
        [[1.0, 2.0], [3.0, 4.0]],
        mask=[[False, True], [False, False]],
        dtype=np.float32,
    )
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="i",
                datatype="FP32",
                shape=[2, 2],
                data=TensorData(root=masked_2d),
            )
        ],
    )
    split = batched.split_response(response)

    r1_root = split["r1"].outputs[0].data.root
    r2_root = split["r2"].outputs[0].data.root

    # The mask survives the split: the root stays a MaskedArray
    # (masked entries render as None at the wire boundary, the
    # fill_value must not leak through)
    assert isinstance(
        r1_root, np.ma.MaskedArray
    ), f"masked root lost its MaskedArray type: {type(r1_root).__name__}"
    assert np.ma.is_masked(r1_root[1]), f"masked entry lost: {r1_root!r}"
    assert r1_root.data[0] == 1.0, f"unmasked entry corrupted: {r1_root!r}"
    # the TRUE data value is preserved under the mask (not overwritten
    # by the fill value): the underlying storage reads 2.0
    assert (
        r1_root.data[1] == 2.0
    ), f"true data value lost: {r1_root.data[1]!r} (fill is 1e20)"

    # The unmasked sibling must carry NO mask at all
    assert not np.ma.is_masked(
        r2_root
    ), f"mask leaked into the unmasked sibling: {r2_root!r}"
    assert r2_root.data[0] == 3.0
    assert r2_root.data[1] == 4.0
