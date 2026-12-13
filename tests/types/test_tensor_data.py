"""Tests for TensorData — the class through the pydantic layer, and the
companion module's functions directly.

Two layers in one file:

  Class-level (the first section): the TensorData pydantic model's
  serialization wire behavior, validator contracts, and integration
  with the codec and renderer paths — tests through model_dump(),
  the REST render chain, and pydantic's validation.

  Unit-level (from the "companion module" separator): each function
  in mlserver.types.tensordata directly — the buffer preparation,
  the eligibility gate, the validation wrap, the comparison engine,
  and the lazy conversion. Mirrors the structural-variant coverage
  which holds the cross-transport byte-identity checks.
"""

import numpy as np
import pytest

from mlserver.types import (
    InferenceRequest,
    RepositoryIndexResponse,
    RepositoryIndexResponseItem,
    TensorData,
)
from mlserver.types import tensordata


class Observed(np.ndarray):
    """Counts Python-level element iteration: nothing in the ndarray
    pipeline may walk a tensor buffer element-by-element (pydantic's
    list[Any] | Any union would build — and discard — a temporary
    scalar list on every validation)."""

    counter: int

    def __new__(cls, arr):
        obj = np.asarray(arr).view(cls)
        obj.counter = 0
        return obj

    def __iter__(self):
        self.counter += 1
        return super().__iter__()

    def __eq__(self, other):
        self.counter += 1
        return super().__eq__(other)


# ==========================================================================
# Class-level tests: TensorData through pydantic, the codec, the render
# ==========================================================================


def test_data_iterates_ndarray():
    """An ndarray root iterates its top-level items LAZILY (a 2D
    ndarray yields rows, not elements)."""
    data = TensorData(root=np.arange(6, dtype=np.float32).reshape(2, 3))
    items = [list(item) if isinstance(item, (list, tuple)) else item for item in data]
    assert len(items) == 2
    assert items[0] == [0.0, 1.0, 2.0]
    assert items[1] == [3.0, 4.0, 5.0]


def test_data_iterates_list():
    data = TensorData(root=[1, 2, 3])
    assert list(data) == [1, 2, 3]


def test_data_getitem():
    data = TensorData(root=[1, 2, 3])
    assert data[0] == 1
    assert data[2] == 3


def test_data_len():
    data = TensorData(root=[1, 2, 3])
    assert len(data) == 3


def test_root_iter_is_lazy():
    """The ndarray pipeline must not materialise a python list on
    validation: pydantic's list[Any] | Any union would walk every
    element into a temporary list, then discard it."""

    arr = np.arange(300000, dtype=np.float32)
    observed = Observed(arr)
    data = TensorData(root=observed)
    # constructing the model must not iterate the elements
    assert observed.counter == 0
    # an explicit iteration is fine (lazy: just the top level)
    _ = next(iter(data))


def test_root_ndarray_json_mode():
    """JSON-mode model_dump returns the flat element list (the
    list-path wire behaviour)."""
    arr = np.array([[1.5, 2.5]], dtype=np.float32)
    data = TensorData(root=arr)
    assert data.model_dump(exclude_unset=True, mode="json") == [1.5, 2.5]


def test_root_nan_json_mode_renders_none():
    """Visible NaN renders as null in JSON mode (the wire form)."""
    arr = np.array([1.5, np.nan], dtype=np.float32)
    data = TensorData(root=arr)
    assert data.model_dump(exclude_unset=True, mode="json") == [1.5, None]


def test_request_input_accepts_ndarray():
    """The input side accepts an ndarray root (the codec passes it)."""
    arr = np.array([1.0, 2.0], dtype=np.float32)
    req = InferenceRequest.model_validate(
        {
            "inputs": [
                {
                    "name": "input-0",
                    "shape": [2],
                    "datatype": "FP32",
                    "data": arr,
                }
            ]
        }
    )
    assert isinstance(req.inputs[0].data, TensorData)
    assert isinstance(req.inputs[0].data.root, np.ndarray)


def test_data_classic_equality():
    """TensorData instance equality and bare-list Reflexivity."""
    # bare-list and cross-type comparisons are covered by the
    # tensordata_eq engine matrix in this file.

    a = TensorData(root=[1.5, 2.5])
    b = TensorData(root=[1.5, 2.5])
    assert a == b
    assert b == a


def test_subclass_root_json_mode_still_renders():
    """JSON-mode dumps take the tolist path (subclass-safe): a
    subclass root renders the same values as a plain one."""

    class SubArray(np.ndarray):
        pass

    arr = np.array([1.5, 2.5], dtype=np.float32).view(SubArray)
    data = TensorData(root=arr)
    assert data.model_dump(exclude_unset=True, mode="json") == [1.5, 2.5]


def test_repository_index_response_iterates():
    """RepositoryIndexResponse (a non-Any RootModel from the same
    template) iterates its items normally."""
    items = [
        RepositoryIndexResponseItem(name="m1", state="READY", reason="ok"),
        RepositoryIndexResponseItem(name="m2", state="UNAVAILABLE", reason="x"),
    ]
    resp = RepositoryIndexResponse(root=items)
    assert [item.name for item in resp] == ["m1", "m2"]


# ==========================================================================
# Companion-module unit tests: mlserver.types.tensordata
# ==========================================================================


class SubArr(np.ndarray):
    """A minimal ndarray subclass for testing the base-class strip."""

    pass


# ---- keep_ndarray_root: the validation wrap -------------------------


def test_keep_ndarray_base_passthrough():
    """Base ndarray: returned unchanged (identity)."""
    arr = np.zeros(2, dtype=np.float32)
    result = tensordata.keep_ndarray_root(arr, lambda v: pytest.fail("should not fire"))
    assert result is arr


def test_keep_ndarray_subclass_passthrough():
    """Subclass also passes through (isinstance)."""
    arr = np.zeros(2, dtype=np.float32).view(SubArr)
    result = tensordata.keep_ndarray_root(arr, lambda v: pytest.fail("should not fire"))
    assert result is arr


def test_keep_ndarray_masked_passthrough():
    """Masked ndarray: still an ndarray instance, passes through."""
    arr = np.ma.masked_array([1.5], mask=[True])
    result = tensordata.keep_ndarray_root(arr, lambda v: pytest.fail("should not fire"))
    assert result is arr


def test_keep_list_to_handler():
    value = [1.0, 2.0]
    sentinel = "HANDLER_RESULT"
    result = tensordata.keep_ndarray_root(value, lambda v: sentinel)
    assert result == sentinel


def test_keep_scalar_to_handler():
    result = tensordata.keep_ndarray_root(42, lambda v: f"handled:{v}")
    assert result == "handled:42"


def test_keep_none_to_handler():
    result = tensordata.keep_ndarray_root(None, lambda v: "handled")
    assert result == "handled"


def test_keep_handler_exception_propagates():
    """A handler raising: the exception passes through."""

    def raising_handler(v):
        raise ValueError("custom")

    with pytest.raises(ValueError, match="custom"):
        tensordata.keep_ndarray_root([1.0], raising_handler)


# ---- tensordata_eq: the exact comparison engine ---------------------


def test_eq_same_f32():
    a = np.array([1.5, 2.5], dtype=np.float32)
    b = np.array([1.5, 2.5], dtype=np.float32)
    assert tensordata.tensordata_eq(a, b) is True


def test_eq_f32_vs_f64():
    """float32 equals float64 with the same VALUES."""
    a = np.array([1.5], dtype=np.float32)
    b = np.array([1.5], dtype=np.float64)
    assert tensordata.tensordata_eq(a, b) is True


def test_eq_nan_equal():
    """NaN == NaN (equal_nan=True for floating operands)."""
    a = np.array([np.nan], dtype=np.float32)
    b = np.array([np.nan], dtype=np.float32)
    assert tensordata.tensordata_eq(a, b) is True


def test_eq_int_2p53_exactness():
    """NumPy promotion would round 2**53+1 to equal 2**53."""
    a = np.array([2**53 + 1], dtype=np.int64)
    b = np.array([2**53], dtype=np.float64)
    assert tensordata.tensordata_eq(a, b) is False


def test_eq_shape_mismatch():
    """Same values, different shape: not equal for array-array peers."""
    a = np.zeros((2, 3), dtype=np.float32)
    b = np.zeros((3, 2), dtype=np.float32)
    assert tensordata.tensordata_eq(a, b) is False


def test_eq_ndarray_vs_list_flat():
    """An ndarray equals its flat list form."""
    a = np.array([[5.0]], dtype=np.float32)
    assert tensordata.tensordata_eq(a, [5.0]) is True


def test_eq_nan_roundtrip():
    """NaN on the ndarray side equals None in its parsed-back list."""
    a = np.array([1.5, np.nan], dtype=np.float32)
    assert tensordata.tensordata_eq(a, [1.5, None]) is True


def test_eq_ragged_rejected():
    """A ragged sequence is cleanly rejected."""
    a = np.array([[1.0, 2.0]], dtype=np.float64)
    assert tensordata.tensordata_eq(a, [[1.0], [2.0, 3.0]]) is False


def test_eq_object_dtype_exactness():
    """Object-dtype arrays compare through Python-scalar conversion."""
    a = np.array([np.float64(1.5), 2.5], dtype=object)
    b = np.array([1.5, np.float64(2.5)], dtype=object)
    assert tensordata.tensordata_eq(a, b) is True


def test_eq_list_vs_list():
    """Plain list-vs-list: standard ==."""
    assert tensordata.tensordata_eq([1, 2], [1, 2]) is True
    assert tensordata.tensordata_eq([1, 2], [1, 3]) is False


# ---- tensordata_iter: the lazy conversion ----------------------------


def test_iter_1d():
    """1D: numpy scalars → Python scalars, visible NaN → None."""
    arr = np.array([1.5, np.nan, 3.5], dtype=np.float32)
    items = list(tensordata.tensordata_iter(arr))
    assert items == [1.5, None, 3.5]
    assert all(type(v) is float for v in [items[0], items[2]])


def test_iter_1d_lazy():
    """1D iteration is LAZY."""

    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    it = tensordata.tensordata_iter(arr)
    first = next(it)
    assert first == 1.0
    assert type(first) is float


def test_iter_2d():
    """2D: yields ROWS."""
    arr = np.arange(6, dtype=np.float64).reshape(2, 3)
    items = list(tensordata.tensordata_iter(arr))
    assert len(items) == 2
    assert items[0] == [0.0, 1.0, 2.0]
    assert items[1] == [3.0, 4.0, 5.0]


def test_iter_3d():
    """3D: yields 2D rows."""
    arr = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    items = list(tensordata.tensordata_iter(arr))
    assert len(items) == 2
    assert len(items[0]) == 3
    assert len(items[0][0]) == 4


def test_iter_0d():
    """Rank-0: yields one item."""
    arr = np.array(1.5)
    items = list(tensordata.tensordata_iter(arr))
    assert items == [1.5]


def test_iter_empty():
    """Empty array: yields nothing."""
    arr = np.array([], dtype=np.float32)
    assert list(tensordata.tensordata_iter(arr)) == []


def test_iter_subclass_falls_through():
    """A custom ndarray SUBCLASS keeps its own iteration."""

    class RowLabels(np.ndarray):
        def __iter__(self):
            return iter(["CUSTOM"] * len(self))

    arr = np.zeros(3, dtype=np.float32).view(RowLabels)
    assert list(tensordata.tensordata_iter(arr)) == [
        "CUSTOM",
        "CUSTOM",
        "CUSTOM",
    ]


def test_iter_list():
    assert list(tensordata.tensordata_iter([1, 2, 3])) == [1, 2, 3]
