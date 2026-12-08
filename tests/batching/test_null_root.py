"""Regression: a null tensor root ("data": null) is ONE null element.

The standalone-element contract: a null root never crashes the batch
merge, never leaks the raw None into a merged representation, and a
homogeneous str-selected BYTES batch carrying one delivers exactly
the elements each entry would decode standalone.
"""

import numpy as np
import pytest

from mlserver.batching.requests import (
    BatchedRequests,
    _standalone_elements,
)
from mlserver.types import (
    InferenceRequest,
    InferenceResponse,
    Parameters,
    RequestInput,
    ResponseOutput,
    TensorData,
)

ALL_MODES = ("codec", "string-codec", "logical", "string", "legacy", "other")


def _null_input() -> RequestInput:
    # The wire form of "data": null — root explicitly None (an omitted
    # root is a different, internally-only state; the schema requires
    # the data field itself).
    return RequestInput(
        name="i",
        datatype="BYTES",
        shape=[1, 1],
        data=TensorData(root=None),
    )


@pytest.mark.parametrize("mode", ALL_MODES)
def test_null_root_is_one_null_element_in_every_mode(mode: str) -> None:
    """The null guard intercepts BEFORE mode dispatch: no mode branch
    may iterate, wrap, or reject a null root — it is always a single
    null element."""
    assert _standalone_elements(None, _null_input(), mode) == [None]


def test_null_root_merges_in_homogeneous_str_selected_batch() -> None:
    """A null-root BYTES input batched with a str-selected scalar must
    merge without error, carry the null as an element, and split back
    so each request receives exactly its own element."""
    batched = BatchedRequests(
        {
            "r1": InferenceRequest(
                inputs=[
                    RequestInput(
                        name="i",
                        datatype="BYTES",
                        shape=[1, 1],
                        data=TensorData(root=None),
                        parameters=Parameters(content_type="str"),
                    )
                ]
            ),
            "r2": InferenceRequest(
                inputs=[
                    RequestInput(
                        name="i",
                        datatype="BYTES",
                        shape=[1, 1],
                        data=TensorData(root="hello"),
                        parameters=Parameters(content_type="str"),
                    )
                ]
            ),
        }
    )

    merged = batched.merged_request.inputs[0].data.root
    merged_elements = list(np.asarray(merged, dtype=object).reshape(-1))
    assert merged_elements[0] is None
    assert merged_elements[1] == "hello"

    # The model echoes the merged elements back; each split request
    # receives exactly the elements it would have decoded standalone.
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="i",
                datatype="BYTES",
                shape=[2, 1],
                data=TensorData(root=np.array([None, "hello"], dtype=object)),
            )
        ],
    )
    split = batched.split_response(response)
    assert list(split["r1"].outputs[0].data.root) == [None]
    assert list(split["r2"].outputs[0].data.root) == ["hello"]
