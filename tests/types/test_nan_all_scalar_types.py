"""Regression tests: NaN handling across every floating/complex scalar type.

Self-inequality (v != v) detects NaN in ANY part of ANY scalar type —
float, complex, extended precision (clongdouble) — and renders null,
matching the JSON wire contract. Non-NaN clongdouble values remain
unrenderable (pre-existing limitation on both trees).
"""

import numpy as np
import pytest

from mlserver.types import TensorData
from mlserver.types.tensordata import serialize_root


class _JSONModeInfo:
    """The minimal info object serialize_root needs for the list branch."""

    def __init__(self):
        self.include = None
        self.exclude = None

    def mode_is_json(self):
        return True


def _serialize(root: np.ndarray) -> list:
    """Run serialize_root through the JSON-mode list path."""
    return serialize_root(TensorData(root=root), lambda v: v, _JSONModeInfo())


class TestSerializeRootNaNAllScalarTypes:
    """NaN in any part of any scalar type renders as null."""

    @pytest.mark.parametrize(
        "dtype",
        [
            np.dtype("float16"),
            np.dtype("float32"),
            np.dtype("float64"),
            np.dtype("longdouble"),
        ],
    )
    def test_float_nan_renders_none(self, dtype):
        arr = np.array([np.nan, -np.nan, 1.5], dtype=dtype)
        assert _serialize(arr) == [None, None, 1.5]

    @pytest.mark.parametrize("dtype", [np.dtype("complex64"), np.dtype("complex128")])
    def test_complex_nan_either_part_renders_none(self, dtype):
        arr = np.array(
            [complex(np.nan, 1.0), complex(1.0, np.nan), complex(1.5, 0.0)],
            dtype=dtype,
        )
        assert _serialize(arr) == [None, None, complex(1.5, 0)]

    def test_clongdouble_all_nan_renders_none(self):
        """All-NaN complex256 renders [null, ...] on the element-list
        path (NaN in any scalar part renders as null)."""
        arr = np.array(
            [
                complex(np.nan, 1.0),
                complex(1.0, np.nan),
                complex(np.nan, np.nan),
            ],
            dtype=np.complex256,
        )
        assert _serialize(arr) == [None, None, None]

    def test_clongdouble_mixed_nan(self):
        """Partial-NaN complex256: NaN entries → null, finite passes through."""
        arr = np.array([complex(np.nan, 1.0), complex(1.5, 0.0)], dtype=np.complex256)
        result = _serialize(arr)
        assert result[0] is None
        assert result[1] == complex(1.5, 0)

    def test_clongdouble_no_complex_warning(self):
        """The fix eliminates the ComplexWarning from the isinstance dispatch."""
        import warnings

        arr = np.array(
            [complex(np.nan, 1.0), complex(1.0, np.nan)], dtype=np.complex256
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _serialize(arr)
            complex_warnings = [x for x in w if "Complex" in x.category.__name__]
            assert (
                len(complex_warnings) == 0
            ), f"ComplexWarning emitted: {[str(x.message) for x in complex_warnings]}"

    @pytest.mark.parametrize(
        "dtype",
        [
            np.dtype("float32"),
            np.dtype("float64"),
            np.dtype("complex64"),
            np.dtype("complex128"),
        ],
    )
    def test_finite_values_pass_through_unchanged(self, dtype):
        """Non-NaN values of every supported type survive _replace_nan."""
        if dtype.kind == "c":
            arr = np.array([complex(1.5, 0.0), complex(2.0, 1.0)], dtype=dtype)
            expected = [complex(1.5, 0.0), complex(2.0, 1.0)]
        else:
            arr = np.array([1.5, 2.0], dtype=dtype)
            expected = [1.5, 2.0]
        assert _serialize(arr) == expected
