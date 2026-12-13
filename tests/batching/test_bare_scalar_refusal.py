"""Regression tests: bare-scalar BYTES entries refuse through a structured
ValueError at the merge, routed into singleton recovery by the batcher.

The scalar guard in _standalone_elements rejects any data root that is not
a valid BYTES representation (list, tuple, ndarray, bytes, str, None) before
the mode dispatch can crash on len() or iteration of a non-container.
"""

import numpy as np
import pytest

from mlserver.batching.requests import BatchedRequests
from mlserver.types import InferenceRequest, RequestInput, Parameters


def _bytes_request(data, content_type="np", name="in"):
    return InferenceRequest(
        inputs=[
            RequestInput(
                name=name,
                shape=[1],
                datatype="BYTES",
                parameters=Parameters(content_type=content_type),
                data=data,
            )
        ]
    )


class TestBareScalarBytesRefusal:
    """A bare scalar root under a BYTES input refuses at the merge."""

    def test_object_ndarray_plus_int_scalar(self):
        """The sentinel-mix scenario: ndarray entry + bare int co-batched."""
        sentinel = np.array([b"sentinel-bytes"], dtype=object)
        reqs = {
            "r1": _bytes_request(sentinel),
            "r2": _bytes_request(5),
        }
        with pytest.raises(ValueError, match="bare int scalar"):
            BatchedRequests(reqs)

    def test_homogeneous_str_batch_with_int_scalar(self):
        """A str-selected batch containing a bare int crashes without the guard."""
        reqs = {
            "s1": _bytes_request([b"a"], content_type="str"),
            "s2": _bytes_request(5, content_type="str"),
        }
        with pytest.raises(ValueError, match="bare int scalar"):
            BatchedRequests(reqs)

    def test_float_scalar_refused(self):
        """A bare float under BYTES also refuses (not a valid representation)."""
        reqs = {
            "f1": _bytes_request([b"x"]),
            "f2": _bytes_request(3.14),
        }
        with pytest.raises(ValueError, match="bare float scalar"):
            BatchedRequests(reqs)

    def test_bool_scalar_refused(self):
        """A bare bool under BYTES refuses."""
        reqs = {
            "b1": _bytes_request([b"x"]),
            "b2": _bytes_request(True),
        }
        with pytest.raises(ValueError, match="bare bool scalar"):
            BatchedRequests(reqs)


class TestBareScalarValidMergesUnaffected:
    """Valid BYTES representations still merge correctly."""

    def test_valid_str_elements(self):
        reqs = {
            "v1": _bytes_request([b"hello"], content_type="str"),
            "v2": _bytes_request([b"world"], content_type="str"),
        }
        br = BatchedRequests(reqs)
        merged = br.merged_request
        root = merged.inputs[0].data.root
        assert root == ["hello", "world"]

    def test_valid_ndarray_sentinel(self):
        reqs = {
            "v1": _bytes_request(np.array([b"x"], dtype=object)),
            "v2": _bytes_request(np.array([b"y"], dtype=object)),
        }
        br = BatchedRequests(reqs)
        merged = br.merged_request
        root = merged.inputs[0].data.root
        assert list(root) == [b"x", b"y"]

    def test_null_root(self):
        """None data (null root) is ONE null element, not a bare scalar."""
        reqs = {"n1": _bytes_request(None, content_type="str")}
        br = BatchedRequests(reqs)
        merged = br.merged_request
        root = merged.inputs[0].data.root
        assert root == [None]

    def test_bytes_buffer(self):
        """A bytes buffer (packed) is a valid root, not a bare scalar."""
        reqs = {"b1": _bytes_request(b"packed-data")}
        br = BatchedRequests(reqs)
        merged = br.merged_request
        # Single-request batch: the data survives
        assert merged.inputs[0].data is not None
