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

from typing import TypeGuard

from pydantic import RootModel as _RootModelProxy

from .dataplane import Datatype

from numpy import (
    array_equal,
    asanyarray,
    asarray,
    ascontiguousarray,
    complexfloating,
    dtype,
    floating,
    generic,
    isnan,
    issubdtype,
    ma,
    ndarray,
    require,
)

# dtype equality is a C-level identity check (no name-computation):
# the float32 gate in the native render path compares against this
# constant.
_FLOAT32_DTYPE = dtype("float32")

# Memoized native-render eligibility bit, keyed by dtype (hashable,
# pure function of the dtype object — the first root of each dtype
# pays the computation, every subsequent request a dict hit).
_ELIGIBILITY: dict = {}

# Memoized wire-dtype allowlist bit (the serializer branch's own gate,
# which — unlike eligibility — accepts ndarray subclasses).
_WIRE_DTYPE: dict = {}

# The wire dtypes orjson renders natively.
# The canonical protocol-datatype → numpy-name mapping. One definition
# for the entire codebase: the codec module imports this (never the
# other way around — the codec depends on the types package, not vice
# versa) and this module derives the native-render allowlist below.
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

# The subset of datatypes whose numpy names orjson's OPT_SERIALIZE_NUMPY
# renders natively: every numeric datatype EXCEPT FP16 (orjson's Rust
# core does not support half-precision) and BYTES (not a numeric
# tensor). Derived from the canonical mapping above.
_NATIVE_WIRE_DTYPES = frozenset(
    name
    for datatype, name in _DATATYPE_NUMPY_NAMES.items()
    if datatype not in (Datatype.FP16, Datatype.BYTES)
)


# ---------------------------------------------------------------------------
# Iteration (used by application code, not the serving hot path)


def tensordata_iter(root):
    """Iterate a TensorData root with the pre-change list-root
    semantics: an exact base-class ndarray root yields top-level items
    lazily (a 2x2x2 root yields TWO items), converting numpy scalars
    to Python scalars and visible NaN to None. A subclass keeps its
    own iteration; list roots are unchanged.
    """
    if type(root) is ndarray:
        from numpy import generic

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


def tensordata_eq(root, other):
    """Compare a TensorData root against bare lists and other
    RootModel roots: pydantic's field comparison would raise on an
    ndarray root's ambiguous truth value.
    """
    if isinstance(other, _RootModelProxy):
        other = other.root
    if isinstance(root, ndarray) or isinstance(other, ndarray):
        return _ndarray_eq(root, other)
    return bool(root == other)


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

    # Exact element comparison via Python scalars: NumPy's promotion
    # rounds distinct values to equality (int64 vs float64 — 2**53+1
    # rounds to 2**53; int64 vs uint64; a mixed list coerced to
    # float64 first). tolist() preserves values, nesting, and
    # element types exactly.
    def _exact_tolist(value, nan_as_none=False):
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

    def _nan_to_none(value):
        if isinstance(value, list):
            return [_nan_to_none(v) for v in value]
        if isinstance(value, (float, complex)) and value != value:
            return None
        return value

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
        return _masked_eq(a_orig, b_orig, a, b, _exact_tolist, _flat_list, _nan_to_none)

    # Shape check for exact-path array operands
    if needs_exact:
        return _exact_eq(a_orig, b_orig, a, b, _exact_tolist, _flat_list)

    # equal_nan: same dtype-checked guard, NaN-as-null rationale
    nan_capable = all(
        issubdtype(arr.dtype, floating) or issubdtype(arr.dtype, complexfloating)
        for arr in (a, b)
    )
    return bool(array_equal(a, b, equal_nan=nan_capable))


def _exact_eq(a_orig, b_orig, a, b, _exact_tolist, _flat_list):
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


def _masked_eq(a_orig, b_orig, a, b, _exact_tolist, _flat_list, _nan_to_none):
    """Masked-array comparison by the emitted (wire) form."""
    try:
        am = ma.asanyarray(a_orig)
        bm = ma.asanyarray(b_orig)
    except ValueError:
        return False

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
    if isinstance(a_orig, ma.MaskedArray) and isinstance(b_orig, ma.MaskedArray):
        if am.shape != bm.shape:
            return False
        return _emitted_flat(am) == _emitted_flat(bm)
    a_shape = am.shape if isinstance(a_orig, ma.MaskedArray) else a.shape
    b_shape = bm.shape if isinstance(b_orig, ma.MaskedArray) else b.shape
    if a_shape != b_shape:
        return False
    return _emitted_flat(am) == _emitted_flat(bm)


# ---------------------------------------------------------------------------
# Validation (called per request via pydantic's field_validator wrap)


def keep_ndarray_root(value, handler):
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
# Native render eligibility and buffer preparation (serving hot path)


def is_native_eligible(root) -> TypeGuard[ndarray]:
    """Whether the native render returns the ndarray buffer (True) or
    falls to the list path (False): the dtype allowlist orjson renders
    natively, with masked arrays and non-base-class instances excluded.
    Shared by the serializer and the serving path so a non-eligible
    root is materialised as a list exactly ONCE.
    """
    if not isinstance(root, ndarray) or isinstance(root, ma.MaskedArray):
        return False
    # EXACT base class: a custom ndarray SUBCLASS can override tolist
    # with its own conversion semantics — the native buffer render
    # would read the BASE storage and drop the override's values.
    if type(root) is not ndarray:
        return False
    cached = _ELIGIBILITY.get(root.dtype)
    if cached is None:
        cached = root.dtype.name in _NATIVE_WIRE_DTYPES
        _ELIGIBILITY[root.dtype] = cached
    return cached


def prepare_native_render(data: ndarray):
    """The orjson-ready buffer for a native-eligible ndarray root: the
    ONE implementation shared by the pydantic serializer and the REST
    renderer's direct call. Assumes the caller gated on
    is_native_eligible; re-verifies the cheap structural gates.
    """
    flat = data.reshape(-1)
    if type(flat) is not ndarray:
        # orjson's native rendering accepts only the BASE ndarray class:
        # strip a subclass with a zero-copy base-class view.
        flat = flat.view(ndarray)
    if not flat.dtype.isnative:
        # orjson raises on non-native endianness: normalize to the
        # platform order (the list path's tolist handled big-endian
        # roots).
        flat = flat.astype(flat.dtype.newbyteorder("="))
    if not flat.flags.c_contiguous:
        # orjson's native rendering requires a contiguous C array:
        # copy strided views (e.g. probs[:, 1]).
        flat = ascontiguousarray(flat)
    if not flat.flags.aligned:
        # orjson builds an f64 slice from the data pointer without an
        # alignment check — a native-endian buffer at a byte offset
        # can terminate the serving process. require() copies to an
        # aligned buffer; aligned arrays pass through unchanged.
        flat = require(flat, requirements=["C", "A"])
    if flat.dtype.kind == "b" and (flat.view("uint8") > 1).any():
        # Noncanonical BOOL storage (a uint8 buffer viewed as bool can
        # carry 2): orjson renders true only for storage byte 1.
        # Normalize every nonzero byte — matching the tolist path —
        # only when one exists (canonical arrays keep zero-copy).
        flat = flat != 0
    if flat.dtype == _FLOAT32_DTYPE:
        # Reads the CURRENT flag value on every call (set at bootstrap
        # from Settings).
        from ..codecs.json import json_compact_floats_enabled

        if json_compact_floats_enabled():
            # Opt-in (rest_json_compact_floats): orjson writes the
            # shortest float32 round-trip repr — ~50% smaller responses,
            # same float32 values, DIFFERENT text than the default
            # widened form.
            return flat
        # The byte-preserving bridge (default): float32 -> float64
        # renders exactly what the tolist path renders.
        return flat.astype("float64")
    return flat


def is_wire_dtype(data: ndarray) -> bool:
    """The serializer branch's dtype allowlist: same dtype set as
    is_native_eligible but WITHOUT the subclass rejection (an ndarray
    subclass reaching the serializer's native branch is stripped by
    prepare_native_render's view() after its reshape — preserving the
    subclass's dimensional rules).
    """
    cached = _WIRE_DTYPE.get(data.dtype)
    if cached is None:
        cached = data.dtype.name in _NATIVE_WIRE_DTYPES
        _WIRE_DTYPE[data.dtype] = cached
    return cached


# ---------------------------------------------------------------------------
# Serialization (the wrap serializer's implementation, called per request)


def serialize_root(tensordata_self, handler, info):
    """The TensorData wrap serializer's body: python-mode ndarray
    returns are views of the response-owned buffer (the zero-copy
    render path); JSON mode keeps the pre-change behaviour exactly
    (flat element list, NaN -> None).
    """
    data = tensordata_self.root
    if not isinstance(data, ndarray):
        return handler(tensordata_self)

    flat = data.reshape(-1)
    # Index filters (include/exclude) and masked arrays take the list
    # path: the native branch returns before pydantic's handler can
    # apply them, and masked entries are None on the wire.
    if (
        not info.mode_is_json()
        and not isinstance(data, ma.MaskedArray)
        and info.include is None
        and info.exclude is None
        and isinstance(info.context, dict)
        and info.context.get("_mlserver_internal_render")
    ):
        # The ndarray fast path is INTERNAL-ONLY: the orjson serving
        # paths pass the _mlserver_internal_render flag and receive the
        # zero-copy buffer. Public dumps and SSE take the list path.
        if is_wire_dtype(data):
            return prepare_native_render(data)
        # Non-native dtypes fall through to the list path.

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
