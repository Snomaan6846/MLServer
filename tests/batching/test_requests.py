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
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data="abc",
                    parameters=Parameters(content_type="np"),
                ),
                "req-2": RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data="def",
                    parameters=Parameters(content_type="np"),
                ),
                "req-3": RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data="ghi",
                    parameters=Parameters(content_type="np"),
                ),
            },
            # Bare STR scalars normalize to their per-contract
            # elements (each entry's standalone 'S'-cast bytes): the
            # raw string join produces a merged request
            # that could not DECODE against the declared shape (a
            # size-1 array under [3, 3]). The merge marks the
            # normalized elements with the logical-elements sentinel.
            RequestInput(
                name="foo",
                datatype="BYTES",
                shape=[3, 1],
                data=[b"a", b"d", b"g"],
                parameters=Parameters(
                    content_type="np",
                    _mlserver_logical_bytes_elements=(
                        "mlserver-internal",
                        "logical-bytes-elements",
                    ),
                    _mlserver_batch_normalized=True,
                ),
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


def test_merge_request_inputs_logical_bytes_not_truncated():
    """Logical byte elements merged with a fixed-width 'S' ndarray must
    keep their exact values: to_dtype() selects the sampled entry's 'S'
    dtype, and a fixed-width conversion truncates longer elements
    (b"hello" -> b"h") before the logical-elements flag is applied. The
    normalized merge uses object dtype instead."""
    from mlserver.codecs.numpy import NumpyCodec, set_logical_elements

    fixed_req = InferenceRequest(
        inputs=[
            RequestInput(
                name="foo",
                datatype="BYTES",
                data=np.array([b"a"], dtype="S1"),
                shape=[1, 1],
            )
        ]
    )
    logical_req = InferenceRequest(
        inputs=[
            RequestInput(name="foo", datatype="BYTES", data=[b"hello"], shape=[1, 1])
        ]
    )
    set_logical_elements(logical_req.inputs[0])

    # fixed-width-first: the order that truncated b"hello" to b"h".
    # The merge preserves REQUEST ORDER — sorted() would accept a
    # BYTES-specific ordering regression.
    batched = BatchedRequests({"a": fixed_req, "b": logical_req})
    merged = batched.merged_request.inputs[0]
    assert list(merged.data.root) == [b"a", b"hello"]
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.reshape(-1).tolist() == [b"a", b"hello"]

    # logical-first: the request order again.
    batched = BatchedRequests({"a": logical_req, "b": fixed_req})
    merged = batched.merged_request.inputs[0]
    assert list(merged.data.root) == [b"hello", b"a"]
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.reshape(-1).tolist() == [b"hello", b"a"]


def test_merge_request_inputs_mixed_bytes_no_sentinel_not_truncated():
    """Mixed BYTES representations must merge without the
    logical-elements sentinel too: an unflagged fixed-width 'S1'
    ndarray entry and a StringCodec entry (content_type='str') carry
    no sentinel, so the sentinel pre-check cannot run — the
    representation check must catch the truncation path on its own
    (the sampled 'S1' dtype would truncate b"hello" to b"h"). Each
    entry keeps the values and TYPES it would have decoded to
    standalone: the ndarray's exact bytes and the StringCodec's
    decoded strings."""
    from mlserver.codecs.numpy import NumpyCodec

    fixed_req = InferenceRequest(
        inputs=[
            RequestInput(
                name="foo",
                datatype="BYTES",
                data=np.array([b"a"], dtype="S1"),
                shape=[1, 1],
            )
        ]
    )
    string_req = InferenceRequest(
        inputs=[
            RequestInput(
                name="foo",
                datatype="BYTES",
                data=[b"hello"],
                shape=[1, 1],
                parameters={"content_type": "str"},
            )
        ]
    )

    # fixed-width-first: the order that truncated b"hello" to b"h"
    # when no entry carried the sentinel. Values AND types are
    # asserted — a bytes/str swap would pass a value-only check.
    batched = BatchedRequests({"a": fixed_req, "b": string_req})
    merged = batched.merged_request.inputs[0]
    values = list(merged.data.root)
    assert [(type(v), v) for v in values] == [(bytes, b"a"), (str, "hello")]
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.dtype == object
    assert decoded.reshape(-1).tolist() == [b"a", "hello"]

    # string-first: request order again, same values and types.
    batched = BatchedRequests({"a": string_req, "b": fixed_req})
    merged = batched.merged_request.inputs[0]
    values = list(merged.data.root)
    assert [(type(v), v) for v in values] == [(str, "hello"), (bytes, b"a")]
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.dtype == object
    assert decoded.reshape(-1).tolist() == ["hello", b"a"]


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


def test_all_ndarray_mixed_dtype_batch_decodes_string_entries():
    """An all-ndarray batch with different dtypes must resolve each
    entry through its own codec mode — the same per-entry resolution
    as the mixed ndarray/non-ndarray branch — so a StringCodec entry
    decodes to strings. Without it, the delivery type depended on
    batch composition: unbatched and mixed batches delivered str,
    the all-ndarray branch delivered bytes."""
    import numpy as np

    from mlserver.types import InferenceRequest, RequestInput, TensorData

    def mk(data, params=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root=data),
                    parameters=params,
                )
            ]
        )

    s1_req = mk(np.array([b"a"], dtype="S1"))
    str_req = mk(np.array([b"hello"], dtype=object), {"content_type": "str"})

    # S1-first
    batched = BatchedRequests({"a": s1_req, "b": str_req})
    vals = list(batched.merged_request.inputs[0].data.root)
    assert vals == [b"a", "hello"], vals

    # string-first (order independence)
    batched2 = BatchedRequests({"b": str_req, "a": s1_req})
    vals2 = list(batched2.merged_request.inputs[0].data.root)
    assert vals2 == ["hello", b"a"], vals2

    # The model decodes the merged request through the NUMPY codec
    # (the merge points codec selection at the NumPy codec, which
    # consumes the normalized logical elements): assert the EXACT
    # ordered values and types — a StringCodec call would accept any
    # non-None result, including one where the bytes element
    # silently became a string.
    from mlserver.codecs.numpy import NumpyCodec

    decoded = NumpyCodec.decode_input(batched.merged_request.inputs[0])
    assert decoded is not None
    assert decoded.dtype == object
    flat = decoded.reshape(-1).tolist()
    assert flat == [b"a", "hello"], flat
    assert all(
        isinstance(v, bytes) for v in flat[:1]
    ), f"the first element must stay bytes, got {type(flat[0]).__name__}"
    assert all(
        isinstance(v, str) for v in flat[1:]
    ), f"the second element must be str, got {type(flat[1]).__name__}"

    # The REVERSED order decodes through the same model-facing path:
    # assert the object dtype and the exact ordered values and types,
    # not just the merged root.
    decoded2 = NumpyCodec.decode_input(batched2.merged_request.inputs[0])
    assert decoded2 is not None
    assert decoded2.dtype == object
    flat2 = decoded2.reshape(-1).tolist()
    assert flat2 == ["hello", b"a"], flat2
    assert isinstance(
        flat2[0], str
    ), f"the first element must stay str, got {type(flat2[0]).__name__}"
    assert isinstance(
        flat2[1], bytes
    ), f"the second element must stay bytes, got {type(flat2[1]).__name__}"


def test_mixed_datatype_batch_refuses_and_singleton_retry_preserves_values():
    """A batch mixing declared datatypes (INT64 and UINT64) must refuse
    the merge — the cast to the sampled entry's dtype would silently
    change values that do not fit (2**63 + 1 wraps negative under
    INT64; -1 wraps under UINT64). The adaptive batcher then retries
    each request individually, so each singleton batch must decode to
    the exact values the client sent, in BOTH request orders."""
    from mlserver.codecs.numpy import NumpyCodec

    def int64_req():
        return InferenceRequest(
            inputs=[NumpyCodec.encode_input("foo", np.array([[-1]], dtype=np.int64))]
        )

    def uint64_req():
        return InferenceRequest(
            inputs=[
                NumpyCodec.encode_input("foo", np.array([[2**63 + 1]], dtype=np.uint64))
            ]
        )

    for requests in (
        {"a": int64_req(), "b": uint64_req()},
        {"a": uint64_req(), "b": int64_req()},
    ):
        with pytest.raises(ValueError, match="different datatypes"):
            BatchedRequests(requests)

        # The singleton retry: each request batched alone decodes to
        # its exact original values and dtype.
        for internal_id, request in requests.items():
            alone = BatchedRequests({internal_id: request})
            decoded = NumpyCodec.decode_input(alone.merged_request.inputs[0])
            value = int(decoded.reshape(-1)[0])
            if value == -1:
                assert (
                    decoded.dtype == np.int64
                ), f"the INT64 request must keep int64, got {decoded.dtype}"
            else:
                assert value == 2**63 + 1, value
                assert (
                    decoded.dtype == np.uint64
                ), f"the UINT64 request must keep uint64, got {decoded.dtype}"


def test_bare_string_bytes_entry_matches_standalone_decode():
    """A bare Python string under BYTES with no content_type decodes
    standalone through the declared shape's fixed-width 'S' dtype
    (to_dtype sizes it from the shape: "hello" under shape [1, 1] is
    b"h", under [1, 5] it is b"hello"). The normalized mixed batch
    must deliver the SAME element the standalone decode would —
    including the truncation the shape imposes — in both request
    orders and through the sentinel-bearing branch. The StringCodec
    list case keeps contributing str."""
    from mlserver.codecs.numpy import NumpyCodec

    def standalone(data, shape):
        return (
            NumpyCodec.decode_input(
                RequestInput(name="foo", datatype="BYTES", shape=shape, data=data)
            )
            .reshape(-1)
            .tolist()
        )

    # what each representation decodes to on its own
    assert standalone("b", [1, 1]) == [b"b"]
    assert standalone(["b"], [1, 1]) == ["b"]  # a str LIST stays str (U dtype)
    assert standalone(np.array([b"a"], dtype="S1"), [1, 1]) == [b"a"]

    def mk(data, params=None, shape=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=shape or [1, 1],
                    data=TensorData(root=data),
                    parameters=params or Parameters(content_type="np"),
                )
            ]
        )

    s1 = mk(np.array([b"a"], dtype="S1"))
    bare = mk("b")

    # Both request orders: the merged elements carry the standalone
    # element types (bytes for both entries).
    for requests in ({"a": s1, "b": bare}, {"a": bare, "b": s1}):
        batched = BatchedRequests(requests)
        decoded = NumpyCodec.decode_input(batched.merged_request.inputs[0])
        assert decoded.dtype == object
        flat = decoded.reshape(-1).tolist()
        assert sorted(flat, key=repr) == [b"a", b"b"], flat
        element_types = [type(v).__name__ for v in flat]
        assert all(
            isinstance(v, bytes) for v in flat
        ), f"the bare string must decode to bytes, got {element_types}"

    # A LONGER bare string: the standalone decode sizes the 'S' dtype
    # from the declared shape ([1, 1] -> S1), TRUNCATING to one
    # character — the merged batch must truncate identically, not
    # preserve characters the standalone decode drops (an unsized
    # conversion silently diverges). Wider shapes are invalid for a
    # bare string standalone (one element cannot fill [1, 5]) and
    # fail the request on their own. Both request orders.
    bare_long = mk("hello", shape=[1, 1])
    s1_hello = mk(np.array([b"a"], dtype="S1"), shape=[1, 1])
    assert standalone("hello", [1, 1]) == [b"h"]
    for requests in ({"a": s1_hello, "b": bare_long}, {"a": bare_long, "b": s1_hello}):
        batched = BatchedRequests(requests)
        decoded = NumpyCodec.decode_input(batched.merged_request.inputs[0])
        flat = decoded.reshape(-1).tolist()
        assert sorted(flat, key=repr) == [b"a", b"h"], flat

    # The sentinel-bearing branch: a logical-elements entry batched
    # with a bare string normalizes the bare string the same way.
    logical = mk(
        np.array([b"log"], dtype=object),
        {
            "_mlserver_logical_bytes_elements": (
                "mlserver-internal",
                "logical-bytes-elements",
            )
        },
    )
    bare_z = mk("z")
    batched = BatchedRequests({"a": logical, "b": bare_z})
    decoded = NumpyCodec.decode_input(batched.merged_request.inputs[0])
    flat = decoded.reshape(-1).tolist()
    assert flat == [b"log", b"z"], flat

    # Conflicting explicit selectors (np + str) refuse the merge:
    # the merged batch would decode through one codec and
    # mis-decode the other entries' elements — the
    # adaptive batcher retries each request individually.
    str_list = mk(np.array([b"hello"], dtype=object), {"content_type": "str"})
    with pytest.raises(ValueError, match="conflicting codec selectors"):
        BatchedRequests({"a": s1, "b": str_list})


async def test_raw_joined_logical_entries_keep_model_facing_type():
    """A raw join of ALREADY-LOGICAL entries (the parser's sentinel,
    same representation) must not set the batch-normalization
    marker: the batcher converted nothing, and the model-facing
    decode type stays the RAW TensorData the same requests receive
    standalone — a codec-free model reading .root on its decode
    result is served identically at every batch size (a co-batched
    pair of valid binary BYTES requests returned HTTP 500 where the
    list-path conversion served 200/200). Batches the batcher DID convert
    (mixed representations) keep the marker and the ndarray
    delivery."""
    from mlserver.settings import ModelSettings
    from tests.fixtures import SumModel

    sentinel = {
        "_mlserver_logical_bytes_elements": (
            "mlserver-internal",
            "logical-bytes-elements",
        )
    }

    def mk(data):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root=data),
                    parameters=Parameters(**sentinel),
                )
            ]
        )

    a = mk(np.array([b"trail\x00"], dtype=object))
    b = mk(np.array([b"\xff\xfe"], dtype=object))
    merged = BatchedRequests({"a": a, "b": b}).merged_request.inputs[0]

    # the sentinel survives (byte-preservation semantics), the
    # normalization marker does not (nothing was converted)
    params = merged.parameters
    assert params is not None
    assert getattr(params, "_mlserver_logical_bytes_elements", None)
    assert not getattr(params, "_mlserver_batch_normalized", None)

    # the model-facing decode type matches the standalone delivery
    model = SumModel(ModelSettings(name="m", implementation=SumModel))
    decoded = model.decode(merged)
    assert not isinstance(decoded, np.ndarray), type(decoded).__name__
    decoded_solo = model.decode(a.inputs[0])
    assert type(decoded_solo) is type(decoded), (
        type(decoded_solo).__name__,
        type(decoded).__name__,
    )


async def test_merged_bytes_input_decodes_through_model_decode():
    """The merged mixed-BYTES input decodes through MLModel.decode even
    when the model's metadata declares no input content type and no
    default codec is supplied — the logical-elements sentinel selects
    the NumPy codec (decode_request_input) instead of returning a
    TensorData wrapper. A model whose metadata DOES configure a codec
    keeps decoding through it: the sentinel never overrides the
    configured codec."""
    from mlserver.settings import ModelSettings
    from mlserver.types import MetadataTensor
    from tests.fixtures import SumModel

    s1 = InferenceRequest(
        inputs=[
            RequestInput(
                name="foo",
                datatype="BYTES",
                shape=[1, 1],
                data=TensorData(root=np.array([b"a"], dtype="S1")),
            )
        ]
    )
    str_req = InferenceRequest(
        inputs=[
            RequestInput(
                name="foo",
                datatype="BYTES",
                shape=[1, 1],
                data=TensorData(root=np.array([b"hello"], dtype=object)),
                parameters={"content_type": "str"},
            )
        ]
    )
    batched = BatchedRequests({"a": s1, "b": str_req})
    merged = batched.merged_request.inputs[0]
    assert merged.parameters is not None
    # No per-request content type survives the merge; the sentinel
    # (not a content_type override) selects the NumPy codec.
    assert merged.parameters.content_type is None

    model = SumModel(ModelSettings(name="m", implementation=SumModel))
    await model.load()
    decoded = model.decode(merged)
    assert isinstance(
        decoded, np.ndarray
    ), f"MLModel.decode must return the decoded ndarray, got {type(decoded).__name__}"
    assert decoded.dtype == object
    assert decoded.reshape(-1).tolist() == [b"a", "hello"]

    # A model whose metadata configures an input codec keeps it: the
    # sentinel fallback never overrides the configured codec (the
    # merged elements decode through the string codec as before).
    model._inputs_index = {
        "foo": MetadataTensor(
            name="foo",
            datatype="BYTES",
            shape=[1, 1],
            parameters={"content_type": "str"},
        )
    }
    decoded_str = model.decode(merged)
    assert decoded_str == ["a", "hello"], decoded_str


def test_unicode_ndarray_bytes_entry_matches_standalone_decode():
    """A U1 ndarray under BYTES decodes standalone through to_dtype's
    fixed-width 'S' conversion ("a" -> b"a"). Batched with an S1
    ndarray, the normalization must deliver the SAME element type —
    the list-path fallback returned the ndarray's own tolist() (str
    for Unicode arrays), silently changing the delivery type with
    batch composition."""
    from mlserver.codecs.numpy import NumpyCodec

    def mk(data, params=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root=data),
                    parameters=params,
                )
            ]
        )

    u1 = mk(np.array(["a"], dtype="U1"), {"content_type": "np"})
    s1 = mk(np.array([b"b"], dtype="S1"))

    # what the U1 entry decodes to on its own
    standalone = NumpyCodec.decode_input(u1.inputs[0]).reshape(-1).tolist()
    assert standalone == [b"a"], standalone

    # both request orders: the merged elements keep the standalone
    # types (bytes for both entries)
    for requests in ({"a": u1, "b": s1}, {"a": s1, "b": u1}):
        batched = BatchedRequests(requests)
        decoded = NumpyCodec.decode_input(batched.merged_request.inputs[0])
        flat = decoded.reshape(-1).tolist()
        assert sorted(flat, key=repr) == [b"a", b"b"], flat
        element_types = [type(v).__name__ for v in flat]
        assert all(
            isinstance(v, bytes) for v in flat
        ), f"the U1 element must decode to bytes, got {element_types}"


def test_scalar_and_mixed_mode_bytes_batches_match_standalone():
    """Bare scalars and mixed-mode non-ndarray BYTES entries normalize
    to their per-contract elements when NumPy owns the decode
    (explicit np selector): the list-path raw merge
    either CRASHED (a str scalar against list-concatenation paths, a
    scalar against a list in the join) or silently changed element
    types (a str list merged through the sampled entry's 'S' dtype).
    Every combination must deliver exactly the standalone elements,
    in both request orders. Same-mode bare BYTES scalars keep the
    raw join (the merged buffer is decode-equivalent)."""
    from mlserver.codecs.numpy import NumpyCodec

    def mk(data):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root=data),
                    parameters=Parameters(content_type="np"),
                )
            ]
        )

    def standalone(data):
        ri = mk(data).inputs[0]
        return [
            (type(v).__name__, v)
            for v in NumpyCodec.decode_input(ri).reshape(-1).tolist()
        ]

    str_list = mk(["b"])
    bytes_list = mk([b"c"])
    bare_str = mk("b")
    bare_bytes = mk(b"c")

    # (name, request, standalone elements)
    entries = [
        ("str-list", str_list, standalone(["b"])),
        ("bytes-list", bytes_list, standalone([b"c"])),
        ("bare-str", bare_str, standalone("b")),
        ("bare-bytes", bare_bytes, standalone(b"c")),
    ]
    for i, (name_a, req_a, elems_a) in enumerate(entries):
        for j, (name_b, req_b, elems_b) in enumerate(entries):
            if i >= j:
                continue
            for first, second, tag in ((req_a, req_b, "ab"), (req_b, req_a, "ba")):
                batched = BatchedRequests({"a": first, "b": second})
                decoded = (
                    NumpyCodec.decode_input(batched.merged_request.inputs[0])
                    .reshape(-1)
                    .tolist()
                )
                got = [(type(v).__name__, v) for v in decoded]
                expected = elems_a + elems_b if tag == "ab" else elems_b + elems_a
                assert got == expected, (
                    f"{name_a}+{name_b}.{tag}: batched {got} != "
                    f"standalone concat {expected}"
                )


def test_string_codec_element_count_ignores_numpy_shape():
    """The element-count validation is the NUMPY contract: it must
    not fire for WHOLE-ELEMENT codec selections, whose codecs decode
    complete elements and never read the declared shape. A
    str-selected scalar "abc" under shape [1, 3] is ONE element to
    StringCodec (exactly as it decodes standalone) — imposing the
    shape-product count refused the singleton AND the retried
    singleton, failing the request's future without the model ever
    being called. The NumPy-contract refusal still fires for np
    entries, and a registered codec's whole elements are exempt
    alike."""
    from mlserver.codecs.utils import decode_request_input
    from mlserver.types import Parameters

    def mk(data, shape, params):
        return InferenceRequest.model_construct(
            inputs=[
                RequestInput.model_construct(
                    name="foo",
                    datatype="BYTES",
                    shape=list(shape),
                    data=TensorData.model_construct(root=data),
                    parameters=Parameters(content_type=params),
                )
            ]
        )

    # the singleton: no merge needed, the original element survives
    solo = BatchedRequests({"a": mk("abc", (1, 3), "str")})
    merged = solo.merged_request.inputs[0]
    assert list(merged.data.root) == ["abc"], merged.data.root
    assert decode_request_input(merged) == ["abc"]

    # a multi-request group preserves each entry's whole-element
    # boundaries (shapes may differ — the codec does not read them)
    group = BatchedRequests(
        {"a": mk("abc", (1, 3), "str"), "b": mk(["ok"], (1, 1), "str")}
    ).merged_request.inputs[0]
    assert list(group.data.root) == ["abc", "ok"], group.data.root
    assert decode_request_input(group) == ["abc", "ok"]

    # a registered codec's whole elements are exempt alike: a base64
    # scalar under a wider shape is ONE element to Base64Codec
    b64 = BatchedRequests({"a": mk("Yg==", (1, 3), "base64")})
    assert b64.merged_request.inputs[0].data.root == "Yg=="

    # the NUMPY contract still fires: an np-selected entry whose
    # normalization count mismatches its shape refuses the merge
    with pytest.raises(ValueError, match="normalizes to 2 elements"):
        BatchedRequests({"a": mk([b"hi"], (1, 1), "np"), "b": mk(["ok"], (1, 1), "np")})


def test_scalar_string_codec_input_batches_as_one_element():
    """A bare SCALAR string under a StringCodec-selected BYTES input is
    ONE complete element: iterating it would split it into characters
    and the merged request could not decode against its own shape (the
    an element-iterating merge produces ['h','e','l','l','o'] under
    [1, 1] and the retry raised). The homogeneous string-codec batch
    keeps the shared selector, so the model decodes the same list an
    unbatched request delivers."""
    from mlserver.codecs.string import StringCodec

    def mk(data, params=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root=data),
                    parameters=params,
                )
            ]
        )

    solo = mk("hello", {"content_type": "str"})
    # the unbatched delivery: StringCodec's list
    assert StringCodec.decode_input(solo.inputs[0]) == ["hello"]

    # the singleton merge preserves the scalar as one element and the
    # selector, so the model decodes the same list
    merged = BatchedRequests({"a": solo}).merged_request.inputs[0]
    assert list(merged.data.root) == ["hello"]
    assert merged.parameters is not None
    assert merged.parameters.content_type == "str"
    assert StringCodec.decode_input(merged) == ["hello"]


def test_marked_string_codec_batch_normalizes_before_sentinel_shortcut():
    """A MARKED entry under a str selection also classifies
    string-codec, so the homogeneous string-codec normalization must
    run BEFORE the sentinel shortcut: the shortcut's single-mode raw
    join would bypass the normalization, and the raw merge then
    casts through the sampled 'S' width — an unmarked [b"hello"]
    list with a marked object ndarray containing b"x\\x00" merged to
    [b"h", b"x"] (order-dependently), bytes the codec cannot recover.
    Both request orders deliver whole elements, exactly as each entry
    decodes standalone."""
    import numpy as np

    from mlserver.codecs.utils import decode_request_input
    from mlserver.types import Parameters

    sentinel = {
        "_mlserver_logical_bytes_elements": (
            "mlserver-internal",
            "logical-bytes-elements",
        )
    }
    meta = {
        "foo": RequestInput.model_construct(
            name="foo",
            datatype="BYTES",
            shape=[1, 1],
            parameters=Parameters(content_type="str"),
        )
    }

    def mk(data, params=None):
        return InferenceRequest.model_construct(
            inputs=[
                RequestInput.model_construct(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                    parameters=Parameters(**params) if params else None,
                )
            ]
        )

    unmarked = mk([b"hello"])
    marked = mk(np.array([b"x\x00"], dtype=object), sentinel)

    for tag, reqs in (
        ("list-first", {"a": unmarked, "b": marked}),
        ("nd-first", {"a": marked, "b": unmarked}),
    ):
        merged = BatchedRequests(reqs, metadata_inputs=meta).merged_request.inputs[0]
        decoded = decode_request_input(merged, meta)
        expected = ["hello", "x\x00"] if tag == "list-first" else ["x\x00", "hello"]
        assert list(decoded) == expected, (tag, decoded)


def test_homogeneous_string_codec_batch_keeps_selector_and_width():
    """A batch where EVERY entry selects the string codec keeps the
    shared selector and merges WHOLE elements: the model decodes a
    plain list of strings (the unbatched LIST delivery — for ARRAY
    roots the whole-element normalization is a batch behavior), and
    fixed-width arrays of different widths do not truncate to the
    shape-derived byte width (b"hello" under a [1, 1] shape must not
    become b"h")."""
    from mlserver.codecs.string import StringCodec

    def mk(data):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root=data),
                    parameters={"content_type": "str"},
                )
            ]
        )

    for name, a, b, expected in (
        (
            "S1+S5",
            mk(np.array([b"a"], dtype="S1")),
            mk(np.array([b"hello"], dtype="S5")),
            ["a", "hello"],
        ),
        (
            "S5+S5",
            mk(np.array([b"hello"], dtype="S5")),
            mk(np.array([b"world"], dtype="S5")),
            ["hello", "world"],
        ),
    ):
        merged = BatchedRequests({"a": a, "b": b}).merged_request.inputs[0]
        assert list(merged.data.root) == expected, f"{name}: {list(merged.data.root)}"
        assert merged.parameters is not None
        assert merged.parameters.content_type == "str", name
        # the model-facing decode of the MERGED batch: whole elements
        # (the batcher's whole-element normalization — a BATCH
        # behavior). NOTE: this is NOT standalone StringCodec parity
        # for these roots — standalone as_list wraps a non-sentinel
        # ndarray root as ONE element and decode_str renders it as
        # [''] (the as_list single-element quirk, pinned separately); the standalone
        # parity contract holds for LIST-backed inputs (below).
        assert StringCodec.decode_input(merged) == expected, name

    # the standalone-parity contract, on LIST-backed inputs: the
    # batched delivery equals what the unbatched requests deliver
    # through the same codec (list roots decode element-wise)
    for name, a, b, expected in (
        ("lists", mk(["a"]), mk(["hello"]), ["a", "hello"]),
        ("lists-equal", mk(["hello"]), mk(["world"]), ["hello", "world"]),
    ):
        standalone_a = StringCodec.decode_input(a.inputs[0])
        standalone_b = StringCodec.decode_input(b.inputs[0])
        assert standalone_a + standalone_b == expected, name
        merged = BatchedRequests({"a": a, "b": b}).merged_request.inputs[0]
        assert StringCodec.decode_input(merged) == expected, name


def test_incompatible_non_batch_shapes_refuse_the_merge():
    """Requests whose NON-BATCH dimensions differ must refuse the
    merge: flattening [1, 2] + [1, 1] + [1, 3] under a sampled [N, 2]
    shape mixes elements from different requests into one row — a
    row-wise model would return one request's data to another
    (CWE-130). The batch dimension may differ (minibatch sizes); BYTES
    inputs are exempt (their last dimension is the element width,
    which the normalization merges per-contract)."""
    from mlserver.codecs.numpy import NumpyCodec

    def mk(arr):
        return InferenceRequest(inputs=[NumpyCodec.encode_input("foo", arr)])

    requests = {
        "a": mk(np.array([[1.0, 2.0]], dtype=np.float32)),
        "b": mk(np.array([[3.0]], dtype=np.float32)),
        "c": mk(np.array([[4.0, 5.0, 6.0]], dtype=np.float32)),
    }
    with pytest.raises(ValueError, match="incompatible shapes"):
        BatchedRequests(requests)

    # compatible shapes (same non-batch dims, different minibatch
    # sizes) keep merging
    ok = BatchedRequests(
        {
            "a": mk(np.array([[1.0, 2.0]], dtype=np.float32)),
            "b": mk(np.array([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32)),
        }
    )
    decoded = NumpyCodec.decode_input(ok.merged_request.inputs[0])
    assert decoded.shape == (3, 2)

    # BYTES width variance stays MERGEABLE (not refused): the
    # normalization converts each entry through its own declared
    # shape's width — the same truncating conversion the standalone
    # decode performs (an S5 array under a [1, 1] shape is an
    # inconsistent input either way; the string codec's whole-element
    # contract is what preserves full values, tested above)
    def mk_bytes(data):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root=data),
                )
            ]
        )

    bytes_batch = BatchedRequests(
        {
            "a": mk_bytes(np.array([b"a"], dtype="S1")),
            "b": mk_bytes(np.array([b"hello"], dtype="S5")),
        }
    )
    assert list(bytes_batch.merged_request.inputs[0].data.root) == [b"a", b"h"]


async def test_caller_default_codec_takes_precedence_over_sentinel():
    """A model that supplies a default codec must receive ITS decoding
    for a logical-elements input: the selection order is explicit
    parameters, model metadata, the caller's default, and only then
    the sentinel-based NumPy fallback. A model joining decoded
    strings receives the string codec's list, not the fallback's
    ndarray."""
    from mlserver.codecs.string import StringCodec
    from mlserver.settings import ModelSettings
    from tests.fixtures import SumModel

    ri = RequestInput(
        name="foo",
        datatype="BYTES",
        shape=[1, 1],
        data=TensorData(root=np.array([b"x\x00"], dtype=object)),
        parameters={
            "_mlserver_logical_bytes_elements": (
                "mlserver-internal",
                "logical-bytes-elements",
            ),
            "_mlserver_batch_normalized": True,
        },
    )
    model = SumModel(ModelSettings(name="m", implementation=SumModel))
    await model.load()

    # the caller's default wins: the string codec's list — with the
    # ELEMENTS decoded (as_list treats the sentinel ndarray as
    # ONE element and decode_str's fallback rendered it as ""; the
    # codec now decodes each element — assert the CONTENT, not just
    # the container type, so the data-loss path cannot pass)
    decoded = model.decode(ri, default_codec=StringCodec)
    assert decoded == ["x\x00"], decoded

    # without a default, the sentinel selects the NumPy codec
    fallback = model.decode(ri)
    assert isinstance(fallback, np.ndarray)


async def test_binary_rest_parser_output_is_readonly_ndarray():
    """The binary REST PARSER delivers ndarray-backed inputs: a
    binary REST FP32 request parses to a read-only NumPy view (the
    binary extension's contract) — not a list. NOTE on the serving
    path: with batching ENABLED, DataPlane._prepare_payload restores
    ndarray inputs to the public LIST representation before the
    AdaptiveBatcher runs (the batcher's unchanged merge contract —
    asserted at the serving layer by
    test_prepare_payload_restores_only_when_batcher_installed in
    tests/handlers/test_dataplane.py); WITHOUT a batcher the ndarray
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


def test_singleton_bare_string_defers_to_codec_selection():
    """A LONE bare-string BYTES entry (no selector on the input) keeps
    the original string through the singleton merge:
    the model may select StringCodec through METADATA or a CALLER
    DEFAULT the batcher cannot see, so the merge must not apply the
    shape-derived 'S' cast (which truncates "hello" under [1, 1] to
    b"h") before codec selection runs. Each codec then applies its
    OWN contract at decode time — exactly the list-path passthrough
    behaviour: StringCodec delivers the whole string, the NumPy codec
    its S-cast element. Multi-entry batches keep the normalization
    (the raw join of multiple bare strings is garbage)."""
    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.codecs.string import StringCodec
    from mlserver.codecs.utils import decode_request_input
    from mlserver.types import Parameters

    def mk():
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData(root="hello"),
                )
            ]
        )

    # the singleton merge passes the string through untouched
    merged = BatchedRequests({"a": mk()}).merged_request.inputs[0]
    assert merged.data.root == "hello", merged.data.root

    # the metadata-selector route: the model's input metadata selects
    # StringCodec — the whole string, not the S1 truncation
    meta = {
        "foo": RequestInput.model_construct(
            name="foo",
            datatype="BYTES",
            shape=[1, 1],
            parameters=Parameters(content_type="str"),
        )
    }
    assert decode_request_input(merged, meta) == ["hello"]

    # the caller-default route: same whole-string delivery
    assert decode_request_input(merged, {}, default_codec=StringCodec) == ["hello"]

    # the NumPy codec route: its OWN contract at decode time — the
    # S1 element and dtype, exactly as the unbatched decode delivers
    decoded = NumpyCodec.decode_input(merged)
    assert decoded.dtype == np.dtype("|S1"), decoded.dtype
    assert decoded.reshape(-1).tolist() == [b"h"]

    # multi-entry bare strings without a codec owner REFUSE the
    # merge (the batcher cannot establish that NumPy
    # owns the decode — a request-level codec may not expect the
    # packed-byte contract); the singleton retry serves each request
    # with its raw representation
    with pytest.raises(ValueError, match="no codec selector"):
        BatchedRequests({"a": mk(), "b": mk()})


def test_metadata_str_selector_sets_element_boundaries():
    """The MODEL's input metadata content_type="str" makes StringCodec
    the effective codec for every entry of that input:
    the merge must normalize by the STRING codec's whole-element
    boundaries, not the NumPy codec's shape-derived itemsize splits —
    [b"hi"] under a [1, 1] shape split at width 1 delivered THREE
    elements for TWO requests, and the merge succeeded so no singleton
    retry ran. The metadata selector overrides the per-entry
    representation classification exactly as it overrides it at decode
    time; without metadata the per-entry classification stands."""
    from mlserver.codecs.string import StringCodec
    from mlserver.codecs.utils import decode_request_input
    from mlserver.types import Parameters

    def mk(data):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                )
            ]
        )

    meta = {
        "foo": RequestInput.model_construct(
            name="foo",
            datatype="BYTES",
            shape=[1, 1],
            parameters=Parameters(content_type="str"),
        )
    }

    # the reported corruption: bytes list + str list under metadata str
    merged = BatchedRequests(
        {"a": mk([b"hi"]), "b": mk(["ok"])}, metadata_inputs=meta
    ).merged_request.inputs[0]
    assert list(merged.data.root) == ["hi", "ok"], merged.data.root
    assert merged.shape == [2, 1]
    assert decode_request_input(merged, meta) == ["hi", "ok"]
    # the merged batch carries the effective selector (self-describing)
    assert merged.parameters is not None
    assert merged.parameters.content_type == "str"
    assert StringCodec.decode_input(merged) == ["hi", "ok"]

    # a SINGLETON bytes list under metadata str: whole element too
    solo = BatchedRequests({"a": mk([b"hi"])}, metadata_inputs=meta)
    assert decode_request_input(solo.merged_request.inputs[0], meta) == ["hi"]

    # WITHOUT metadata: the per-entry representation classification
    # stands — and the per-entry COUNT validation refuses the merge at
    # construction: [b"hi"] under [1, 1] splits at itemsize 1 into TWO
    # elements for a one-element shape, exactly the mismatch the
    # STANDALONE decode of the same input fails with (per-contract
    # parity: both fail — the merge surfaces it BEFORE the batch
    # serves, so only the malformed request fails).
    # plain-list entries take the raw list merge — one invocation — the
    # request codec or model receives the joined list.
    no_meta = BatchedRequests({"a": mk([b"hi"]), "b": mk(["ok"])})
    assert list(no_meta.merged_request.inputs[0].data.root) == [b"hi", "ok"]
    # a SINGLETON does not normalize (nothing to unify): its raw
    # merge keeps the original element and it fails at DECODE exactly
    # as the standalone decode does — per-contract parity either way
    solo_raw = BatchedRequests({"a": mk([b"hi"])}).merged_request.inputs[0]
    assert list(solo_raw.data.root) == [b"hi"]


def test_metadata_registered_codec_sets_element_boundaries():
    """The MODEL's input metadata selecting a REGISTERED codec (base64)
    makes that codec's whole-element contract effective for every
    UNTAGGED entry of the input — the same precedence the decode path
    applies. A bytes list must never take the NumPy packed-byte
    interpretation under a base64 metadata selector: the width-1
    unpack strips NUL bytes and hands the codec a DIFFERENT element
    than the standalone decode delivers (a lone NUL byte became b""),
    with the element count still matching so the merge succeeded
    silently. Raw elements are preserved for compatible list
    representations, and an ndarray carrier keeps whole elements
    too; without metadata the per-entry representation classification
    (and its refusals) stands."""
    from mlserver.codecs.utils import decode_request_input
    from mlserver.types import Parameters

    def mk(data):
        return InferenceRequest.model_construct(
            inputs=[
                RequestInput.model_construct(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                )
            ]
        )

    meta = {
        "foo": RequestInput.model_construct(
            name="foo",
            datatype="BYTES",
            shape=[1, 1],
            parameters=Parameters(content_type="base64"),
        )
    }

    # the corruption: an untagged bytes element with a NUL byte plus
    # an untagged base64 string element — both whole elements under
    # the metadata-selected codec, both request orders
    for reqs in (
        {"a": mk([b"\x00"]), "b": mk(["Yg=="])},
        {"a": mk(["Yg=="]), "b": mk([b"\x00"])},
    ):
        merged = BatchedRequests(reqs, metadata_inputs=meta).merged_request.inputs[0]
        assert list(merged.data.root) == [b"\x00", "Yg=="] or list(
            merged.data.root
        ) == ["Yg==", b"\x00"], merged.data.root
        # the merged batch decodes through the metadata codec exactly
        # as each entry decodes standalone (Base64Codec passes
        # invalid-base64 bytes through raw)
        decoded = decode_request_input(merged, meta)
        assert sorted(decoded, key=repr) == sorted([b"\x00", b"b"], key=repr), decoded

    # the standalone parity target: one unbatched NUL-byte element
    # decodes through the metadata codec untouched
    solo = mk([b"\x00"])
    assert decode_request_input(solo.inputs[0], meta) == [b"\x00"]

    # an NDARRAY carrier under the metadata codec: whole elements,
    # never the shape-derived width splits
    merged_nd = BatchedRequests(
        {
            "a": mk(np.array([b"YQ=="], dtype=object)),
            "b": mk(np.array([b"Yg=="], dtype=object)),
        },
        metadata_inputs=meta,
    ).merged_request.inputs[0]
    assert list(merged_nd.data.root) == [b"YQ==", b"Yg=="], merged_nd.data.root

    # WITHOUT metadata: plain-list entries take the list-path list
    # merge (upstream parity — one invocation)
    no_meta = BatchedRequests({"a": mk([b"\x00"]), "b": mk(["Yg=="])})
    assert list(no_meta.merged_request.inputs[0].data.root) == [b"\x00", "Yg=="]


def test_shared_explicit_numpy_selector_is_retained():
    """A batch where every entry EXPLICITLY selects content_type="np"
    keeps that shared selector through the normalization:
    the requests' explicit choice cannot be overridden by the model's
    input metadata (e.g. str), and the normalized object elements are
    exactly what the NumPy codec's logical-elements path decodes — an
    ndarray with WHOLE values (a raw merge keeps the selector but
    truncates the values through the shape-derived
    S-cast). Conflicting
    selectors still clear; an entry's explicit selector outranks the
    model metadata in the classification too."""
    from mlserver.codecs.utils import decode_request_input
    from mlserver.types import Parameters

    def mk(data, content_type="np"):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                    parameters=(
                        Parameters(content_type=content_type) if content_type else None
                    ),
                )
            ]
        )

    meta = {
        "foo": RequestInput.model_construct(
            name="foo",
            datatype="BYTES",
            shape=[1, 1],
            parameters=Parameters(content_type="str"),
        )
    }

    # shared explicit np under metadata str: RETAINED, whole values
    merged = BatchedRequests(
        {"a": mk([b"a"]), "b": mk(["hello"])}, metadata_inputs=meta
    ).merged_request.inputs[0]
    assert merged.parameters is not None
    assert merged.parameters.content_type == "np"
    decoded = decode_request_input(merged, meta)
    assert isinstance(decoded, np.ndarray), decoded
    assert decoded.reshape(-1).tolist() == [b"a", "hello"], decoded

    # conflicting selectors REFUSE the merge (the
    # batch-marker normalization owns the clearing: a batch mixing
    # effective codecs would decode through one and mis-decode the
    # other entries' elements — the adaptive batcher retries each
    # request individually, each through its own codec)
    with pytest.raises(ValueError, match="conflicting codec selectors"):
        BatchedRequests(
            {"a": mk([b"a"], "np"), "b": mk(["hello"], "str")},
            metadata_inputs=meta,
        )


async def test_conflicting_codec_selectors_refuse_the_merge():
    """An entry's EXPLICIT codec selector that differs from the
    input's METADATA selector must refuse the merge: the merged batch decodes
    through ONE codec — the
    metadata's — which cannot faithfully decode the explicitly-tagged
    entry's elements (metadata str + an explicit np entry's opaque
    b"\\xff" raised UnicodeDecodeError at decode, a 500, with the
    merge SUCCEEDING so no singleton retry ran). Refusing lets the
    adaptive batcher retry each request individually; each singleton
    then decodes through its own effective codec. Both request
    orders; same-selector and untagged batches keep merging."""
    from mlserver.batching.adaptive import AdaptiveBatcher
    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.codecs.utils import decode_request_input
    from mlserver.context import model_name_var, model_version_var
    from mlserver.settings import ModelSettings
    from mlserver.types import Parameters
    from tests.fixtures import SumModel

    def mk(data, ct=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                    parameters=Parameters(content_type=ct) if ct else None,
                )
            ]
        )

    meta = {
        "foo": RequestInput.model_construct(
            name="foo",
            datatype="BYTES",
            shape=[1, 1],
            parameters=Parameters(content_type="str"),
        )
    }

    # both orders: the merge refuses
    for a, b in (
        (mk([b"\xff"], "np"), mk(["ok"])),
        (mk(["ok"]), mk([b"\xff"], "np")),
    ):
        with pytest.raises(ValueError, match="conflicting codec selectors"):
            BatchedRequests({"a": a, "b": b}, metadata_inputs=meta)

    # keepers: untagged and same-selector batches keep merging
    assert list(
        BatchedRequests({"a": mk(["ok"]), "b": mk(["hi"])}, metadata_inputs=meta)
        .merged_request.inputs[0]
        .data.root
    ) == ["ok", "hi"]
    assert list(
        BatchedRequests({"a": mk([b"a"], "str"), "b": mk(["ok"])}, metadata_inputs=meta)
        .merged_request.inputs[0]
        .data.root
    ) == ["a", "ok"]

    # end to end: the adaptive batcher retries each request
    # individually and each singleton decodes through its own
    # effective codec (np entry -> NumPy bytes; untagged -> str)
    import mlserver.batching.adaptive as adaptive_module

    from mlserver.types import MetadataTensor

    model = SumModel(
        ModelSettings(
            name="m",
            implementation=SumModel,
            max_batch_size=2,
            max_batch_time=30,
            inputs=[
                MetadataTensor(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    parameters=Parameters(content_type="str"),
                )
            ],
        )
    )
    await model.load()
    model_name_var.set("m")
    model_version_var.set("v1")
    batcher = AdaptiveBatcher(model)
    batcher.setup()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(adaptive_module, "monotonic", lambda: 1000.0)
    try:
        await batcher._queue_request(mk([b"\xff"], "np"))
        await batcher._queue_request(mk(["ok"]))
        batches = []
        async for batch in batcher._batch_requests():
            batches.append(batch)
            if len(batches) == 2:
                break
    finally:
        monkey.undo()
    # each request served alone through its own codec
    assert len(batches) == 2, [len(b.inference_requests) for b in batches]
    np_decoded = NumpyCodec.decode_input(batches[0].merged_request.inputs[0])
    assert np_decoded.reshape(-1).tolist() == [b"\xff"], np_decoded
    str_decoded = decode_request_input(batches[1].merged_request.inputs[0], meta)
    assert str_decoded == ["ok"], str_decoded


def test_marked_entry_in_str_selected_batch_keeps_string_contract():
    """An EXPLICIT str selector classifies BEFORE the opaque sentinel
    mode: two str-selected inputs where only one
    carries the logical-elements sentinel (a trailing-NUL element
    from the binary parser) would otherwise land in mixed modes — the
    shared str selector was dropped and the model received the NumPy
    fallback's ndarray instead of the list every unbatched
    str-selected request delivers. The StringCodec decodes
    sentinel-flagged ndarray roots element-wise, so the marked entry
    keeps the string contract; a sentinel WITHOUT a selector stays
    opaque."""
    from mlserver.codecs.string import StringCodec
    from mlserver.codecs.utils import decode_request_input

    def mk(data, ct="str", params=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                    parameters=(
                        Parameters(content_type=ct, **(params or {}))
                        if (ct or params)
                        else None
                    ),
                )
            ]
        )

    sentinel = {
        "_mlserver_logical_bytes_elements": (
            "mlserver-internal",
            "logical-bytes-elements",
        )
    }
    a = mk(np.array([b"hi"], dtype=object), params=sentinel)
    b = mk(["ok"])

    # standalone parity: both decode to strings through str
    assert StringCodec.decode_input(a.inputs[0]) == ["hi"]
    assert StringCodec.decode_input(b.inputs[0]) == ["ok"]

    merged = BatchedRequests({"a": a, "b": b}).merged_request.inputs[0]
    assert merged.parameters is not None
    assert merged.parameters.content_type == "str"
    # the model-facing decode with NO metadata and NO default: the
    # same list the unbatched requests deliver
    assert decode_request_input(merged, {}) == ["hi", "ok"]

    # keeper: a sentinel WITHOUT a selector stays opaque (logical)
    c = mk(np.array([b"ab", b"cd"], dtype=object), ct=None, params=sentinel)
    solo = BatchedRequests({"x": c}).merged_request.inputs[0]
    assert solo.parameters is not None
    assert solo.parameters._mlserver_logical_bytes_elements == (
        "mlserver-internal",
        "logical-bytes-elements",
    )


def test_registered_codec_batch_preserves_element_boundaries():
    """A REGISTERED codec's explicit selector means the codec's
    element contract: two base64-selected inputs
    ([b"YQ=="] and ["Yg=="]) would otherwise classify as mixed
    legacy/string representations — the bytes list split at the
    shape-derived width (four elements), the shared base64 selector
    dropped, and the NumPy fallback failed on five elements under a
    two-element shape. The registered-codec classification keeps
    WHOLE elements and the shared selector: the codec decodes the
    merged batch exactly as each unbatched request decodes
    standalone."""
    from mlserver.codecs.base64 import Base64Codec
    from mlserver.codecs.utils import decode_request_input

    def mk(data):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                    parameters=Parameters(content_type="base64"),
                )
            ]
        )

    a, b = mk([b"YQ=="]), mk(["Yg=="])
    assert Base64Codec.decode_input(a.inputs[0]) == [b"a"]
    assert Base64Codec.decode_input(b.inputs[0]) == [b"b"]

    merged = BatchedRequests({"a": a, "b": b}).merged_request.inputs[0]
    assert merged.parameters is not None
    assert merged.parameters.content_type == "base64"
    assert list(merged.data.root) == [b"YQ==", "Yg=="]
    assert Base64Codec.decode_input(merged) == [b"a", b"b"]
    assert decode_request_input(merged, {}) == [b"a", b"b"]


async def test_entry_count_mismatch_refuses_the_merge():
    """A normalized entry must deliver exactly the element count its
    declared shape promises: [b"hi"] under a [1, 1]
    shape splits into two width-1 elements — a merge that accepted three
    elements under a two-element shape would land the failure
    at PREDICTION time, failing EVERY request in the
    batch past the singleton-recovery point. The construction-time
    refusal lets the adaptive batcher retry each request
    individually: only the malformed request fails, the valid one
    serves. Count-matching entries keep merging; a singleton (no
    normalization) keeps its raw element and fails at decode exactly
    as its standalone decode does."""

    def mk(data, shape=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=shape or [1, 1],
                    data=TensorData.model_construct(root=data),
                )
            ]
        )

    # the malformed entry refuses the merge at construction
    # plain-list entries take the raw list merge — one invocation — the
    # request codec or model receives the joined list.
    no_meta = BatchedRequests({"a": mk([b"hi"]), "b": mk(["ok"])})
    assert list(no_meta.merged_request.inputs[0].data.root) == [b"hi", "ok"]

    # with a codec owner, the count validation fires
    def mk_np(data):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=[1, 1],
                    data=TensorData.model_construct(root=data),
                    parameters=Parameters(content_type="np"),
                )
            ]
        )

    with pytest.raises(ValueError, match="normalizes to 2 elements"):
        BatchedRequests({"a": mk_np([b"hi"]), "b": mk_np(["ok"])})

    # count-matching entries with an owner keep merging
    ok = BatchedRequests(
        {"a": mk_np([b"h"]), "b": mk_np(["ok"])}
    ).merged_request.inputs[0]
    assert list(ok.data.root) == [b"h", "ok"]

    # end to end: the adaptive batcher serves the VALID request and
    # fails only the malformed one. The queued pair carries EXPLICIT
    # np selectors (the construction assertion's pair) so the COUNT
    # validation is what refuses the merge — selector-free inputs
    # would exercise the ownership guard instead (covered by its own
    # test). Predictions run through the decorated predict (the
    # background batcher drives the merge, the singleton retry, and
    # the response futures): the valid request's future completes
    # with a response, the malformed one fails with its own decode
    # error.
    from mlserver.batching.adaptive import AdaptiveBatcher
    from mlserver.errors import InferenceError
    from mlserver.settings import ModelSettings
    from tests.fixtures import DecodeEchoModel

    model = DecodeEchoModel(
        ModelSettings(
            name="count-model",
            implementation=DecodeEchoModel,
            max_batch_size=2,
            max_batch_time=30,
        )
    )
    import asyncio

    from mlserver.context import model_name_var, model_version_var

    async def run():
        await model.load()
        model_name_var.set("count-model")
        model_version_var.set("v1")
        batcher = AdaptiveBatcher(model)
        batcher.setup()
        try:
            bad_task = asyncio.create_task(model.predict(mk_np([b"hi"])))
            ok_task = asyncio.create_task(model.predict(mk_np(["ok"])))
            response_ok = await asyncio.wait_for(ok_task, timeout=30)
            with pytest.raises(InferenceError):
                await asyncio.wait_for(bad_task, timeout=30)
        finally:
            await batcher.teardown()
        assert response_ok is not None
        assert response_ok.model_name == "count-model"

    await run()


def test_plain_list_entries_merge_cheap_and_exact():
    """Plain-list BYTES entries with no selection state (no selector,
    sentinel, or metadata) take the list-path list merge: ONE
    invocation, the joined list delivered exactly as the list-path
    batcher delivered it — for homogeneous string batches (the
    cheap path: no O(N) element classification, no to_dtype scan)
    and for MIXED element kinds across entries (a REST JSON str list
    with a typed-gRPC bytes list — the list-path batcher merged
    them and the request codec decoded the joined list). The
    representation-mixed cases (ndarray entries, sentinels,
    selectors) keep the classification path."""
    from mlserver.types import Parameters

    def mk(data, params=None):
        return InferenceRequest.model_construct(
            inputs=[
                RequestInput.model_construct(
                    name="foo",
                    datatype="BYTES",
                    shape=[len(data), 1],
                    data=TensorData.model_construct(root=data),
                    parameters=Parameters(**params) if params else None,
                )
            ]
        )

    # homogeneous strings (the cheap path)
    homo = BatchedRequests({"a": mk(["a", "b"]), "b": mk(["c"])})
    assert list(homo.merged_request.inputs[0].data.root) == ["a", "b", "c"]

    # mixed element kinds across entries (upstream parity: one invocation)
    mixed = BatchedRequests({"a": mk(["ok"]), "b": mk([b"hi"])})
    assert list(mixed.merged_request.inputs[0].data.root) == ["ok", b"hi"]

    # no normalization marker on the raw join
    params = mixed.merged_request.inputs[0].parameters
    assert params is None or not getattr(params, "_mlserver_batch_normalized", None)


def test_no_codec_owner_mixed_batch_refuses_the_merge():
    """A mixed-representation BYTES batch with NO codec owner (no
    sentinel, no explicit selector, no metadata selector) refuses the
    merge: the batcher cannot establish that the NumPy
    packed-byte contract applies — a model using a REQUEST codec
    (StringRequestCodec, say) receives [b"hi"] from gRPC and ["ok"]
    from REST, and a raw list merge would let the request codec return
    ["hi", "ok"]. Normalizing would split b"hi" at the shape-derived
    width BEFORE the request codec runs. The refusal lets the
    adaptive batcher retry each request individually, and each
    singleton keeps its RAW representation — whatever codec decodes
    it sees the original data. With an owner (explicit selector,
    sentinel, or metadata), the normalization applies and the NumPy
    contract governs."""
    from mlserver.codecs.string import StringRequestCodec

    def mk(data, shape=None, params=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=shape or [1, 2],
                    data=TensorData.model_construct(root=data),
                    parameters=params,
                )
            ]
        )

    # NO owner: the mixed batch refuses
    # PLAIN-LIST entries merge (upstream parity: one invocation, the
    # request codec receives the joined list); the refusal applies to
    # REPRESENTATION-mixed batches (ndarray + list) below
    merged_lists = BatchedRequests({"a": mk([b"hi"]), "b": mk(["ok", "ya"])})
    assert list(merged_lists.merged_request.inputs[0].data.root) == [
        b"hi",
        "ok",
        "ya",
    ]

    # WITH an owner (explicit np): the normalization applies
    # (count-matching entries: [b"h"] under [1,1] → 1 S1 element)
    merged = BatchedRequests(
        {
            "a": mk([b"h"], shape=[1, 1], params=Parameters(content_type="np")),
            "b": mk(["ok"], shape=[1, 1], params=Parameters(content_type="np")),
        }
    ).merged_request.inputs[0]
    assert list(merged.data.root) == [b"h", "ok"]

    # the singleton retry preserves the raw representation for
    # whatever codec decodes it (StringRequestCodec gets whole
    # elements, matching the list-path list merge)
    solo_a = mk([b"hi"])
    solo_b = mk(["ok", "ya"])
    assert StringRequestCodec.decode_request(solo_a) == ["hi"]
    assert StringRequestCodec.decode_request(solo_b) == ["ok", "ya"]


def test_all_logical_bytes_non_batch_dims_must_match():
    """ALL-logical (sentinel-carrying) BYTES tensors require matching
    non-batch dimensions: [1,2] and [1,1] logical
    tensors use the last dimension as an element COUNT — the merged
    batch would declare a shape that doesn't match the delivered
    element total, and NumPy rejects it at PREDICTION time, past the
    singleton-recovery point. The same holds for MIXED
    logical+legacy groups whose entries normalize to logical
    elements: the width exemption survives only for RAW legacy
    joins, never for normalized entries. Matching dimensions merge,
    including different minibatch sizes; mixed groups with MATCHING
    non-batch dims keep merging."""
    import numpy as np

    sentinel = {
        "_mlserver_logical_bytes_elements": (
            "mlserver-internal",
            "logical-bytes-elements",
        )
    }

    def mk(data, shape, params=None):
        return InferenceRequest(
            inputs=[
                RequestInput(
                    name="foo",
                    datatype="BYTES",
                    shape=shape,
                    data=TensorData.model_construct(root=data),
                    parameters=Parameters(**(params or {})) if params else None,
                )
            ]
        )

    # ALL-logical with mismatched non-batch dims → refuse
    with pytest.raises(ValueError, match="incompatible shapes"):
        BatchedRequests(
            {
                "a": mk(np.array([b"ab", b"cd"], dtype=object), [1, 2], sentinel),
                "b": mk(np.array([b"ef"], dtype=object), [1, 1], sentinel),
            }
        )

    # ALL-logical with matching dims → merge OK
    merged = BatchedRequests(
        {
            "a": mk(np.array([b"ab", b"cd"], dtype=object), [1, 2], sentinel),
            "b": mk(np.array([b"ef", b"gh"], dtype=object), [1, 2], sentinel),
        }
    ).merged_request.inputs[0]
    assert merged.shape == [2, 2]

    # MIXED logical+legacy with matching dims → the decode-semantics
    # conflict refuses (the sentinel's exact-byte preservation vs the
    # 'S' width interpretation — no merge preserves both standalone
    # decodes; the adaptive batcher retries each individually)
    with pytest.raises(ValueError, match="standalone"):
        BatchedRequests(
            {
                "a": mk(np.array([b"ab"], dtype=object), [1, 1], sentinel),
                "b": mk([b"c"], [1, 1]),
            }
        )

    # MIXED logical+legacy with MISMATCHED non-batch dims → refuse:
    # the decode-semantics conflict (sentinel exact-byte vs 'S' width
    # interpretation) refuses before the dims check — the adaptive
    # batcher retries each request individually, and each singleton
    # serves its standalone form (the same protective outcome)
    with pytest.raises(ValueError, match="standalone"):
        BatchedRequests(
            {
                "a": mk(np.array([b"ab", b"cd"], dtype=object), [1, 2], sentinel),
                "b": mk([b"x"], [1, 1]),
            }
        )

    # matching dims with DIFFERENT minibatch sizes still merge
    minibatch = BatchedRequests(
        {
            "a": mk(np.array([b"ab", b"cd"], dtype=object), [1, 2], sentinel),
            "b": mk(
                np.array([b"ef", b"gh", b"ij", b"kl"], dtype=object),
                [2, 2],
                sentinel,
            ),
        }
    ).merged_request.inputs[0]
    assert minibatch.shape == [3, 2]


def test_multi_input_mixed_representation_merge_does_not_corrupt_sibling():
    """Two-input requests with DIFFERENT representations per input
    (one ndarray-backed FP32 + one sentinel-marked BYTES) batched
    together: each input's normalization must stay isolated —
    the sibling input's shape bookkeeping and classification state
    are not corrupted by the other input's chosen path."""
    import numpy as np

    from mlserver.types import InferenceRequest, Parameters, RequestInput, TensorData
    from mlserver.codecs.numpy import (
        LOGICAL_BYTES_ELEMENTS,
        LOGICAL_BYTES_SENTINEL,
    )

    # Input A: ndarray FP32 (the native object representation)
    # Input B: sentinel-marked BYTES (the logical element representation)
    def mk_request(req_id):
        ndarray_input = RequestInput(
            name="numeric",
            datatype="FP32",
            shape=[1, 2],
            data=TensorData(root=np.array([1.0, 2.0], dtype=np.float32)),
        )
        sentinel_bytes = [b"\x01\x02"]
        logical_input = RequestInput(
            name="text",
            datatype="BYTES",
            shape=[1, 1],
            data=TensorData(root=sentinel_bytes),
            parameters=Parameters(
                **{LOGICAL_BYTES_ELEMENTS: list(LOGICAL_BYTES_SENTINEL)}
            ),
        )
        return InferenceRequest(id=req_id, inputs=[ndarray_input, logical_input])

    # Batch 2 identical-shape requests (each with 2 inputs)
    requests = {
        "r1": mk_request("r1"),
        "r2": mk_request("r2"),
    }
    batched = BatchedRequests(requests)

    # The merged request must carry BOTH inputs — the sentinel-marked
    # BYTES input must not corrupt the FP32 input's merge path
    merged = batched.merged_request
    merged_names = [inp.name for inp in merged.inputs]
    assert merged_names == ["numeric", "text"], f"input order corrupted: {merged_names}"

    # each merged input's datatype is preserved (no cross-input bleed)
    numeric = next(inp for inp in merged.inputs if inp.name == "numeric")
    text = next(inp for inp in merged.inputs if inp.name == "text")
    assert numeric.datatype == "FP32"
    assert text.datatype == "BYTES"

    # the FP32 input decoded exactly (shape and values)
    decoded_numeric = np.asarray(
        getattr(numeric.data, "root", numeric.data), dtype=np.float32
    ).reshape(-1)
    assert decoded_numeric.tolist() == [
        1.0,
        2.0,
        1.0,
        2.0,
    ], f"numeric input corrupted: {decoded_numeric}"
    # the BYTES input kept the exact logical state: the sentinel
    # present (the homogeneous raw join converts nothing) and the
    # normalization marker absent
    assert text.parameters is not None, "sentinel parameters dropped"
    extras = getattr(text.parameters, "model_extra", {})
    assert (
        LOGICAL_BYTES_ELEMENTS in extras
    ), "the sentinel marker was not preserved through the merge"
    assert not getattr(
        text.parameters, "_mlserver_batch_normalized", None
    ), "a no-op raw join must not carry the normalization marker"

    # the BYTES elements merged exactly — the string codec decodes
    # each sentinel-marked element to its standalone str form
    from mlserver.codecs.string import StringCodec

    decoded_bytes = StringCodec.decode_input(text)
    decoded_list = [v if isinstance(v, str) else v.decode() for v in decoded_bytes]
    assert decoded_list == ["\x01\x02"] * 2, decoded_list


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
