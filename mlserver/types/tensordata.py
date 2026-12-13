"""Implementation for the generated TensorData class.

All numpy imports live at THIS module's level (a hand-written file the
generator does not control). The generated TensorData class delegates
every numpy-dependent operation here: its methods import from this
module rather than from numpy. This module defines no ``__all__``, so
each ``from .tensordata import name`` in the generated file is a
single getattr on an already-loaded module — the numpy ``__all__``
import machinery runs exactly once (here, at first load), never per
request.

Not part of the public API — use ``mlserver.types.TensorData``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from pydantic import RootModel as _RootModelProxy

from .dataplane import Datatype

from numpy import (
    array_equal,
    asanyarray,
    asarray,
    complexfloating,
    floating,
    generic,
    isnan,
    issubdtype,
    ma,
    ndarray,
)

# The canonical protocol-datatype → numpy-name mapping. One definition
# for the entire codebase: the codec module imports this (never the
# other way around — the codec depends on the types package, not vice
# versa).
_DATATYPE_NUMPY_NAMES: dict = {
    Datatype.BOOL: "bool",
    Datatype.UINT8: "uint8",
    Datatype.UINT16: "uint16",
    Datatype.UINT32: "uint32",
    Datatype.UINT64: "uint64",
    Datatype.INT8: "int8",
    Datatype.INT16: "int16",
    Datatype.INT32: "int32",
    Datatype.INT64: "int64",
    Datatype.FP16: "float16",
    Datatype.FP32: "float32",
    Datatype.FP64: "float64",
    Datatype.BYTES: "bytes",
}


# ---------------------------------------------------------------------------
# Iteration (used by application code, not the serving hot path)


def tensordata_iter(root: Any) -> Iterator[Any]:
    """Iterate a TensorData root with the list-root
    semantics: an exact base-class ndarray root yields top-level items
    lazily (a 2x2x2 root yields TWO items), converting numpy scalars
    to Python scalars and visible NaN to None. A rank-0 (0-d) root
    yields the array itself, not the unwrapped scalar — consumers
    range over rank ≥ 1. A subclass keeps its
    own iteration; list roots are unchanged.
    """
    if type(root) is ndarray:

        def _conv(v):
            if isinstance(v, generic):
                # kind-gated NaN check: integers and bools skip the
                # comparison entirely (a complex NaN is != itself
                # in either part)
                if v.dtype.kind in "fc" and v != v:
                    return None
                return v.item()
            if isinstance(v, float):
                return None if v != v else v
            return v

        if root.ndim == 0:
            return iter((_conv(root),))

        def _row(arr):
            # one item of the iteration: a nested list built
            # recursively (a row of a 3D root is a 2D list)
            if arr.ndim == 1:
                return [_conv(v) for v in arr]
            return [_row(sub) for sub in arr]

        if root.ndim == 1:

            def _flat():
                for v in root:
                    yield _conv(v)

            return _flat()

        def _items():
            for item in root:
                yield _row(item)

        return _items()
    return iter(root)


# ---------------------------------------------------------------------------
# Exact equality (infrequent, not on the serving hot path)


def tensordata_eq(root: Any, other: object) -> bool:
    """Compare a TensorData root against bare lists and other
    RootModel roots: pydantic's field comparison would raise on an
    ndarray root's ambiguous truth value.

    When either side is an ndarray, the comparison is flat and
    shape-insensitive: np.array([[1,2],[3,4]]) == [1,2,3,4] is True
    (both coerce through asarray to the same flat values). List-vs-list
    comparisons remain nesting-sensitive ([[1,2]] != [1,2]). Array-vs-array
    comparisons do compare shapes.
    """
    if isinstance(other, _RootModelProxy):
        other = other.root
    if isinstance(root, ndarray) or isinstance(other, ndarray):
        return _ndarray_eq(root, other)
    return bool(root == other)


def _nan_to_none(value):
    if isinstance(value, list):
        return [_nan_to_none(v) for v in value]
    if isinstance(value, (float, complex)) and value != value:
        return None
    return value


def _exact_tolist(value, nan_as_none=False):
    # Exact element comparison via Python scalars: NumPy's promotion
    # rounds distinct values to equality (int64 vs float64 — 2**53+1
    # rounds to 2**53; int64 vs uint64; a mixed list coerced to
    # float64 first). tolist() preserves values, nesting, and
    # element types exactly.
    if isinstance(value, ndarray):
        out = value.tolist()
        if not isinstance(out, list):
            # A rank-zero array's tolist is a bare scalar:
            # one element, not an iterable
            out = [out]
        if value.dtype == object:
            out = [_exact_tolist(v) for v in out]
        if nan_as_none:
            out = _nan_to_none(out)
        return out
    if isinstance(value, (list, tuple)):
        return [_exact_tolist(v) for v in value]
    if isinstance(value, generic):
        return value.item()
    return value


def _flat_list(value):
    flat = []

    def _flatten(v):
        if isinstance(v, (list, tuple)):
            for item in v:
                _flatten(item)
        elif isinstance(v, generic):
            flat.append(v.item())
        else:
            flat.append(v)

    _flatten(value)
    return flat


def _ndarray_eq(a_orig, b_orig):
    """The full exact-equality engine for ndarray-adjacent operands."""

    try:
        a = asanyarray(a_orig)
        b = asanyarray(b_orig)
    except ValueError:
        # A ragged sequence ([[1], [2, 3]]) cannot match any ndarray
        # shape — NumPy rejects it during coercion, before the shape
        # check can reject it.
        return False

    needs_exact = (
        a.dtype.kind in "iu"
        or b.dtype.kind in "iu"
        or a.dtype.kind == "O"
        or b.dtype.kind == "O"
        or isinstance(a_orig, (list, tuple))
        or isinstance(b_orig, (list, tuple))
    )

    # Masked arrays
    if isinstance(a_orig, ma.MaskedArray) or isinstance(b_orig, ma.MaskedArray):
        return _masked_eq(a_orig, b_orig)

    # Shape check for exact-path array operands
    if needs_exact:
        return _exact_eq(a_orig, b_orig, a, b)

    # equal_nan: same dtype-checked guard, NaN-as-null rationale
    nan_capable = all(
        issubdtype(arr.dtype, floating) or issubdtype(arr.dtype, complexfloating)
        for arr in (a, b)
    )
    return bool(array_equal(a, b, equal_nan=nan_capable))


def _exact_eq(a_orig, b_orig, a, b):
    """Exact comparison through Python scalars (no numpy promotion)."""
    if isinstance(a_orig, (list, tuple)) != isinstance(b_orig, (list, tuple)):
        arr, lst = (a_orig, b_orig) if isinstance(a_orig, ndarray) else (b_orig, a_orig)
        return _exact_tolist(asarray(arr).reshape(-1), True) == _flat_list(lst)
    if a.shape != b.shape:
        return False
    a_roundtrip = isinstance(a_orig, ndarray) and (
        isinstance(b_orig, ndarray) and b_orig.dtype.kind == "O"
    )
    b_roundtrip = isinstance(b_orig, ndarray) and (
        isinstance(a_orig, ndarray) and a_orig.dtype.kind == "O"
    )
    return _exact_tolist(a_orig, a_roundtrip) == _exact_tolist(b_orig, b_roundtrip)


def _masked_eq(a_orig, b_orig):
    """Masked-array comparison by the emitted (wire) form.

    The caller already coerced both operands (ragged input returns
    False there), so no ValueError guard is needed here.
    """
    am = ma.asanyarray(a_orig)
    bm = ma.asanyarray(b_orig)

    def _emitted_flat(arr):
        if not isinstance(arr, ma.MaskedArray) or (arr.mask is ma.nomask):
            arr = asarray(arr)
        out = arr.ravel().tolist()
        if not isinstance(out, list):
            out = [out]
        if arr.dtype == object:
            out = [_exact_tolist(v) for v in out]
        return _nan_to_none(out)

    if isinstance(b_orig, (list, tuple)) and isinstance(a_orig, ma.MaskedArray):
        return _emitted_flat(am) == _flat_list(b_orig)
    if isinstance(a_orig, (list, tuple)) and isinstance(b_orig, ma.MaskedArray):
        return _emitted_flat(bm) == _flat_list(a_orig)
    # Masked-vs-masked and masked-vs-plain share this tail:
    # ma.asanyarray preserves shape for plain operands too, so the
    # shape check and the emitted comparison are identical.
    if am.shape != bm.shape:
        return False
    return _emitted_flat(am) == _emitted_flat(bm)


# ---------------------------------------------------------------------------
# Validation (called per request via pydantic's field_validator wrap)


def keep_ndarray_root(value: Any, handler: Callable[..., Any]) -> Any:
    """An ndarray root skips the union validation: the list branch
    walks every element into a temporary list before the Any branch
    keeps the array — O(N) work for an identity result. The array's
    metadata is validated where it is produced (the codecs); every
    other root type validates unchanged.
    """
    if isinstance(value, ndarray):
        return value
    return handler(value)


# ---------------------------------------------------------------------------
# Serialization (the wrap serializer's implementation, called per request)


def serialize_root(tensordata_self: Any, handler: Callable[..., Any], info: Any) -> Any:
    """The TensorData wrap serializer's body: JSON mode keeps the wire
    behaviour exactly (flat element list, NaN -> None).
    """
    data = tensordata_self.root
    if not isinstance(data, ndarray):
        return handler(tensordata_self)

    flat = data.reshape(-1)
    as_list = flat.tolist()
    if flat.dtype.kind in "fc" and isnan(flat).any():
        from math import isnan as _isnan

        def _replace_nan(v):
            if isinstance(v, list):
                return [_replace_nan(x) for x in v]
            if v is None:
                return v
            if isinstance(v, complex):
                return v if not (_isnan(v.real) or _isnan(v.imag)) else None
            try:
                return v if not _isnan(v) else None
            except TypeError:
                return v

        as_list = _replace_nan(as_list)
    # Route the converted list back through the handler so the caller's
    # include/exclude filters apply. The common no-filter case returns
    # the list DIRECTLY.
    if info.include is None and info.exclude is None:
        return as_list
    return handler(type(tensordata_self)(root=as_list))


# RootModel imported directly from pydantic: the generated file's own
# pydantic import guarantees it is loaded before this module runs —
# no circularity (pydantic does not import from mlserver).
