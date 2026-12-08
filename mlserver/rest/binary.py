"""KServe v2 Binary Tensor Data Extension for REST inference.

When the ``rest_binary_tensor`` setting is enabled, REST inference
requests carrying the ``Inference-Header-Content-Length`` header are
parsed as a JSON header followed by raw binary tensor data.  Numeric
tensor bytes are viewed in place (``np.frombuffer`` over a memoryview
of the request body); BYTES tensors use the KServe length-prefixed
element framing.

Responses follow the client's per-output negotiation: the request-wide
``parameters.binary_data_output`` is the default and each requested
output's ``parameters.binary_data`` overrides it.  Binary outputs are
appended after the JSON header with ``binary_data_size`` parameters;
JSON outputs keep their inline data in the header.  Standard JSON
requests are unaffected, and may themselves request binary outputs.
"""

from __future__ import annotations

import numpy as np
import orjson
import struct
from typing import Any

from pydantic import ValidationError

from ..codecs.numpy import LOGICAL_BYTES_ELEMENTS, LOGICAL_BYTES_SENTINEL
from ..types import InferenceRequest, InferenceResponse, TensorData

HEADER_NAME = "inference-header-content-length"

# KServe datatype string -> NumPy dtype with explicit little-endian byte
# order, as required by the binary tensor wire format.  This parallels
# ``mlserver.codecs.numpy._DatatypeToNumpy`` but serves a different
# purpose: that map handles in-memory type conversion, while this one
# maps the wire format's mandated little-endian representation.
# Single-byte types (BOOL, UINT8, INT8) have no byte-order concern.
# BYTES is framed separately (length-prefixed elements) and is absent
# from this map by design.
DATATYPE_MAP: dict[str, np.dtype] = {
    "BOOL": np.dtype("i1"),
    "UINT8": np.dtype("u1"),
    "UINT16": np.dtype("<u2"),
    "UINT32": np.dtype("<u4"),
    "UINT64": np.dtype("<u8"),
    "INT8": np.dtype("i1"),
    "INT16": np.dtype("<i2"),
    "INT32": np.dtype("<i4"),
    "INT64": np.dtype("<i8"),
    "FP16": np.dtype("<f2"),
    "FP32": np.dtype("<f4"),
    "FP64": np.dtype("<f8"),
}

_BYTES_DATATYPE = "BYTES"
_BYTES_LENGTH_FORMAT = "<I"  # 4-byte little-endian element length prefix


def _damages_unicode(elements: list[bytes]) -> bool:
    """Whether the Unicode (JSON-equivalent) path would alter any element.

    numpy's fixed-width string arrays strip trailing NULs, and lone
    surrogates cannot round-trip strict UTF-8 encoding.
    """
    for elem in elements:
        if elem.endswith(b"\x00"):
            return True
        try:
            elem.decode("utf-8")
        except UnicodeDecodeError:
            return True
    return False


class BinaryTensorError(Exception):
    """Raised when a binary tensor request or response is malformed."""

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(detail)


def is_binary_request(headers: dict[str, str]) -> bool:
    """Check whether the request carries the binary tensor header.

    Starlette normalises header names to lowercase, so a direct
    membership test suffices.
    """
    return HEADER_NAME in headers


def get_header_length(headers: dict[str, str]) -> int:
    """Extract and validate ``Inference-Header-Content-Length``."""
    raw = headers.get(HEADER_NAME)
    if raw is None:
        raise BinaryTensorError(f"Missing {HEADER_NAME} header")
    try:
        length = int(raw)
    except (ValueError, TypeError):
        raise BinaryTensorError(f"Invalid {HEADER_NAME}: not an integer ({raw!r})")
    if length < 0:
        raise BinaryTensorError(f"Invalid {HEADER_NAME}: negative ({length})")
    return length


def _unpack_bytes_region(buf: Any, offset: int, size: int) -> list[bytes]:
    """Unpack length-prefixed BYTES elements, bounds-checked.

    Each element is a 4-byte little-endian length prefix followed by
    that many payload bytes (the KServe binary data representation for
    BYTES tensors).
    """
    end = offset + size
    pos = offset
    elems: list[bytes] = []
    while pos < end:
        if pos + 4 > end:
            raise BinaryTensorError("Truncated BYTES element length prefix")
        (elem_size,) = struct.unpack_from(_BYTES_LENGTH_FORMAT, buf, pos)
        pos += 4
        if pos + elem_size > end:
            raise BinaryTensorError("Truncated BYTES element payload")
        elems.append(bytes(buf[pos : pos + elem_size]))
        pos += elem_size
    return elems


def _pack_bytes_elements(elements: Any) -> bytes:
    """Pack BYTES elements with the length-prefixed framing."""
    if elements is None:
        elements = []
    if not isinstance(elements, (list, tuple)):
        elements = [elements]
    chunks: list[bytes] = []
    for elem in elements:
        if isinstance(elem, str):
            # surrogateescape restores the exact wire bytes for
            # non-UTF-8 elements parsed on the input side
            elem = elem.encode("utf-8", "surrogateescape")
        elif isinstance(elem, (bytearray, memoryview)):
            elem = bytes(elem)
        elif not isinstance(elem, bytes):
            raise BinaryTensorError(
                f"Unsupported BYTES element type ({type(elem).__name__})"
            )
        chunks.append(struct.pack(_BYTES_LENGTH_FORMAT, len(elem)))
        chunks.append(elem)
    return b"".join(chunks)


def _check_header_structure(header: dict[str, Any]) -> None:
    """Validate header structure before any field is dereferenced.

    Keeps malformed metadata (null inputs, scalar input entries, bad
    shapes or datatypes) on the 4xx path instead of escaping as an
    unhandled HTTP 500.
    """
    inputs = header.get("inputs")
    if not isinstance(inputs, list):
        raise BinaryTensorError(
            f"'inputs' must be a list (got {type(inputs).__name__})"
        )
    for input_spec in inputs:
        name = input_spec.get("name", "?") if isinstance(input_spec, dict) else "?"
        if not isinstance(input_spec, dict):
            raise BinaryTensorError(
                f"Each input must be an object (got {type(input_spec).__name__})"
            )
        params = input_spec.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise BinaryTensorError(f"Input '{name}': 'parameters' must be an object")
        shape = input_spec.get("shape", [])
        if not isinstance(shape, list) or not all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
            for dim in shape
        ):
            raise BinaryTensorError(f"Input '{name}': invalid shape ({shape!r})")
        datatype = input_spec.get("datatype")
        if not isinstance(datatype, str):
            raise BinaryTensorError(f"Input '{name}': 'datatype' must be a string")


def parse_binary_request(
    body: bytes, header_length: int
) -> tuple[InferenceRequest, dict[str, Any]]:
    """Parse a binary tensor request body into an InferenceRequest.

    The body is a JSON header followed by binary tensor data for each
    input carrying a ``binary_data_size`` parameter.  Numeric tensors
    are stored as flat read-only NumPy views over the request body
    (mirroring the gRPC raw-input representation: ``TensorData`` is flat
    even when the logical tensor has shape).  BYTES tensors are stored
    as lists of bytes decoded from the length-prefixed framing.

    Returns ``(request, header_dict)`` — the raw header dict is reused
    for output negotiation without re-parsing the body.
    """
    if header_length > len(body):
        raise BinaryTensorError(
            f"Header length ({header_length}) exceeds body size ({len(body)})"
        )

    body_view = memoryview(body)
    header_bytes = body_view[:header_length]
    binary_bytes = body_view[header_length:]

    try:
        header = orjson.loads(header_bytes)
    except orjson.JSONDecodeError as error:
        raise BinaryTensorError(f"Invalid JSON header: {error}")

    if not isinstance(header, dict) or "inputs" not in header:
        raise BinaryTensorError("JSON header missing 'inputs' field")

    _check_header_structure(header)

    offset = 0
    for input_spec in header["inputs"]:
        params = input_spec.get("parameters") or {}
        binary_size = params.get("binary_data_size")
        if binary_size is None:
            if "data" not in input_spec:
                raise BinaryTensorError(
                    f"Input '{input_spec.get('name', '?')}' has neither "
                    "'data' nor 'parameters.binary_data_size'"
                )
            continue

        if "data" in input_spec:
            raise BinaryTensorError(
                f"Input '{input_spec.get('name', '?')}' has both 'data' "
                "and 'parameters.binary_data_size' (mutually exclusive)"
            )

        if (
            not isinstance(binary_size, int)
            or isinstance(binary_size, bool)
            or binary_size < 0
        ):
            raise BinaryTensorError(
                f"Input '{input_spec.get('name', '?')}': invalid "
                f"binary_data_size ({binary_size!r})"
            )

        if offset + binary_size > len(binary_bytes):
            raise BinaryTensorError(
                f"Input '{input_spec.get('name', '?')}': binary_data_size "
                f"({binary_size}) exceeds remaining data "
                f"({len(binary_bytes) - offset} bytes)"
            )

        name = input_spec.get("name", "?")
        datatype = input_spec["datatype"]
        shape = input_spec.get("shape", [])
        expected_elements = 1
        for dim in shape:
            expected_elements *= dim

        if datatype == _BYTES_DATATYPE:
            elements = _unpack_bytes_region(binary_bytes, offset, binary_size)
            if len(elements) != expected_elements:
                raise BinaryTensorError(
                    f"Input '{name}': binary_data_size ({binary_size}) frames "
                    f"{len(elements)} BYTES elements, expected {expected_elements}"
                )
            # Bridge to the codec's representation.  UTF-8-decodable
            # elements decode exactly like the equivalent JSON string
            # input (NumpyCodec's str path).  Anything else is opaque
            # binary: an object-dtype array preserves each element's
            # exact value and length through the NumPy codec round-trip
            # (no fixed-width truncation, no trailing-NUL stripping),
            # and NumpyCodec.encode_output returns the exact bytes.
            # Values that the Unicode path would damage — non-UTF-8
            # bytes or trailing NULs, which numpy's fixed-width string
            # arrays strip — are kept as opaque byte elements, flagged
            # so the codec preserves logical-element semantics through
            # container changes (batching converts the object array to
            # a plain list).  Untouched values decode exactly like the
            # equivalent JSON string input.
            if _damages_unicode(elements):
                input_spec["data"] = np.array(elements, dtype=object)
                params = input_spec.setdefault("parameters", {})
                params[LOGICAL_BYTES_ELEMENTS] = LOGICAL_BYTES_SENTINEL
            else:
                input_spec["data"] = [elem.decode("utf-8") for elem in elements]
        else:
            if datatype not in DATATYPE_MAP:
                raise BinaryTensorError(
                    f"Input '{name}': unsupported datatype for binary "
                    f"tensor ({datatype})"
                )
            dtype = DATATYPE_MAP[datatype]
            expected_bytes = expected_elements * dtype.itemsize
            if binary_size != expected_bytes:
                raise BinaryTensorError(
                    f"Input '{name}': binary_data_size ({binary_size}) "
                    f"doesn't match shape {shape} x {datatype} "
                    f"({expected_bytes} bytes)"
                )
            tensor = np.frombuffer(
                binary_bytes, dtype=dtype, count=expected_elements, offset=offset
            )
            input_spec["data"] = tensor.reshape(-1)
        offset += binary_size

    if offset < len(binary_bytes):
        raise BinaryTensorError(
            f"{len(binary_bytes) - offset} unaccounted binary bytes after all inputs"
        )

    # Pydantic's ``list[Any]`` coercion iterates array payloads element
    # by element — 786K iterations for an image tensor.  Strip the
    # bulky payloads, validate the request structure, then attach the
    # zero-copy views without re-validation.
    array_data: dict[int, Any] = {}
    for input_spec in header["inputs"]:
        value = input_spec.get("data")
        if isinstance(value, np.ndarray):
            array_data[id(input_spec)] = value
            input_spec["data"] = None

    try:
        request = InferenceRequest.model_validate(header)
    except ValidationError as error:
        raise BinaryTensorError(f"Invalid inference request header: {error}")

    for input_spec, request_input in zip(header["inputs"], request.inputs):
        saved = array_data.get(id(input_spec))
        if saved is not None:
            request_input.data = TensorData.model_construct(root=saved)

    return request, header


def resolve_binary_outputs(
    request: InferenceRequest,
) -> tuple[bool, dict[str, bool] | None]:
    """Resolve the response format per output, per KServe semantics.

    ``parameters.binary_data_output`` is the request-wide default and
    each requested output's ``parameters.binary_data`` overrides it.
    Returns ``(default, per_output)`` where ``per_output`` maps the
    requested output names to their resolved format, or is ``None``
    when the request listed no outputs.
    """
    default = False
    if request.parameters is not None:
        default = getattr(request.parameters, "binary_data_output", None) is True

    if not request.outputs:
        return default, None

    per_output: dict[str, bool] = {}
    for output in request.outputs:
        wants = default
        if output.parameters is not None:
            override = getattr(output.parameters, "binary_data", None)
            if override is not None:
                wants = override is True
        per_output[output.name] = wants
    return default, per_output


def _flatten_elements(data: Any) -> list[Any]:
    """Flatten nested element form to the wire's flat element list.

    The KServe framing carries ``prod(shape)`` flat elements, so nested
    arrays (a model's data matching a multi-dimensional shape) frame
    identically to their flat equivalent. Non-list elements pass
    through, preserving the packed single-buffer form.
    """
    if not isinstance(data, (list, tuple)):
        return [data]
    flat: list[Any] = []
    for item in data:
        if isinstance(item, (list, tuple)):
            flat.extend(_flatten_elements(item))
        else:
            flat.append(item)
    return flat


def _bytes_wire_elements(output: Any, data: Any) -> list[Any] | None:
    """Resolve the wire elements for a BYTES output.

    Bridges the codec's representations to the KServe wire framing:

    - ``'S'``-dtype arrays (a model's byte arrays): packed via
      ``tobytes()`` and split into ``prod(shape)`` equal chunks — the
      raw buffer is preserved exactly, with no ``.tolist()`` trailing-
      NUL stripping.
    - Element form (``len(data) == prod(shape)``, e.g. the parser's
      surrogate-escaped strings or string arrays encoded as UTF-8
      elements): framed as-is. Nested element form (a model's data
      matching a multi-dimensional shape) flattens first, so it frames
      identically to its flat equivalent.
    - Packed form (the NumPy codec's ``[data.tobytes()]`` for ``'S'``
      arrays): the buffer is split into ``prod(shape)`` equal chunks —
      the codec's ``frombuffer`` decode normalises both forms the same
      way, so the split round-trips.
    - Zero-element tensors frame nothing (``binary_data_size == 0``).

    Returns None when the output cannot be framed (mixed element
    types, or a buffer that does not divide evenly).
    """
    if isinstance(data, np.ndarray) and data.dtype == object:
        # Opaque byte elements: exact values and lengths, no stripping
        data = data.reshape(-1).tolist()

    if isinstance(data, np.ndarray) and data.dtype.kind in ("S", "a"):
        # Pack the raw buffer (exact bytes, no .tolist() NUL stripping)
        # and let the equal-chunk split below restore the elements.
        data = [data.tobytes()]

    if isinstance(data, (list, tuple)):
        data = _flatten_elements(data)

    elements = data if isinstance(data, (list, tuple)) else [data]
    shape = output.shape or [len(elements)]
    expected = 1
    for dim in shape:
        expected *= dim

    if expected == 0:
        # Zero-element tensor: no frames.  The codec's empty packed
        # form ([b""]) and an empty element list both mean "no data".
        if not elements or all(elem in (b"", "") for elem in elements):
            return []
        return None

    if len(elements) == expected:
        return list(elements)

    bytes_elements = [
        bytes(elem) if isinstance(elem, (bytes, bytearray)) else elem
        for elem in elements
    ]
    if all(isinstance(elem, bytes) for elem in bytes_elements):
        joined = b"".join(bytes_elements)
        if len(joined) > 0 and len(joined) % expected == 0:
            itemsize = len(joined) // expected
            return [joined[i * itemsize : (i + 1) * itemsize] for i in range(expected)]
    return None


def _values_fit(data: np.ndarray, dtype: np.dtype, datatype: str) -> np.ndarray | None:
    """The array to PACK under the DECLARED datatype — or None when
    any value would not survive the cast exactly (the refusal). For
    the quadrants this engine checks: an ndarray root whose itemsize
    is wider than the declaration's. The returned array is the
    validated cast where one was computed (the same-kind float
    narrowing's overflow check), so the encoder writes those bytes
    without casting a second time; every other quadrant returns the
    original data for the caller's conversion.

    Scoped rule (the pre-change path silently truncated, wrapped or
    booleanised in every quadrant; this engine refuses where it can
    PROVE corruption):

    - ndarray roots, itemsize-narrowing, integer destination: values
      must be in range (or exactly integral, for float sources) —
      otherwise a structured error at the endpoint.
    - ndarray roots, itemsize-narrowing, float destination: same-kind
      float narrowing always packs (the declared datatype's
      representation IS the contract — an FP64 value under FP32 packs
      as its FP32 rounding, exactly as the pre-change path packed it);
      integer sources pack only when exactly representable.
    - ndarray roots, BOOL destination: only exact 0/1 values pack —
      the wire byte must be 0 or 1 (gRPC raw canonicalises nonzeros;
      this path refuses them instead). Applies to sources WIDER than
      BOOL's 1-byte storage; sources at or below it (e.g. a uint8
      mask) keep the pre-change converting astype and can ship
      noncanonical bytes.

    Deliberately UNCHECKED (the pre-change converting astype is
    kept verbatim): same-itemsize cross-kind conversions (a float32
    1.5 under an INT32 declaration packs as 1) and non-ndarray (list)
    roots — np.asarray's truncating conversion. The outcome therefore
    depends on the root's representation; the plain-JSON path and
    clients negotiating inline JSON see the lossless values either
    way.
    """
    if data.size == 0:
        return data
    if data.dtype == object:
        # A custom runtime can build values programmatically into an object-dtype array:
        # astype packed numeric elements exactly pre-change, so validate the VALUES
        # directly — no typed-array staging (int64 staging overflows; float64 staging
        # rounds integers first). Strip ndarray subclasses BEFORE the flatten (a matrix
        # keeps its dimensional rules through reshape); masked entries are owned by the
        # unified masked guard.
        if isinstance(data, np.ma.MaskedArray) and bool(np.any(data.mask)):
            flat = data.compressed().tolist()
        else:
            flat = np.asarray(data).reshape(-1).tolist()
        flat = [v.item() if isinstance(v, np.generic) else v for v in flat]
        from decimal import Decimal

        # A None value is the missing-float representation: astype packed
        # it as the IEEE quiet NaN before the narrowing check existed.
        # Preserve it for floating destinations (the list-backed path at
        # the element loop already converts None to NaN the same way).
        if datatype in ("FP32", "FP64", "FP16"):
            flat = [np.nan if v is None else v for v in flat]

        if not all(
            isinstance(v, (int, float, bool, Decimal, np.longdouble)) for v in flat
        ):
            return None
        if datatype == "BOOL":
            # The wire byte must be exactly 0 or 1: bools, integers and the exact float
            # forms 0.0/1.0 qualify (the pre-change astype packed them); 0.5 stays
            # refused. is_finite FIRST for Decimal: a signaling NaN cannot be COMPARED.
            def _bool_ok(v):
                if isinstance(v, Decimal) and not v.is_finite():
                    return False
                return v is True or v is False or v == 0 or v == 1

            if not all(_bool_ok(v) for v in flat):
                return None
            return data
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            # Exactly integral floats are in range (the pre-change astype packed them);
            # non-integral floats (7.5) stay refused.
            if not all(
                (
                    isinstance(v, (int, bool))
                    or (isinstance(v, float) and v.is_integer())
                    # An exact Decimal packs losslessly; a fractional one cannot.
                    # is_finite() FIRST: Decimal("Infinity") passes the integrality
                    # check and int(v) then raises a raw OverflowError bypassing the
                    # structured error.
                    or (
                        isinstance(v, Decimal)
                        and v.is_finite()
                        and v == v.to_integral_value()
                    )
                    # An extended-precision scalar keeps its ORIGINAL precision (Python
                    # has no float128): check integrality with np.floor, never through a
                    # lossy Python float coercion.
                    or (
                        isinstance(v, np.longdouble)
                        and bool(np.isfinite(v))
                        and v == np.floor(v)
                    )
                )
                and info.min <= int(v) <= info.max
                for v in flat
            ):
                return None
            return data
        if np.issubdtype(dtype, np.floating):
            # Each value must survive the cast and back exactly: integers up to the
            # mantissa width, floats that round-trip. Element-by-element — a mixed
            # promotion would round large integers first.
            for v in flat:
                if isinstance(v, bool):
                    continue  # 0/1 always exactly representable
                if isinstance(v, int):
                    # An integer is exactly representable iff the round-trip preserves
                    # it. Compare as a Python integer: np.float64 comparison promotes
                    # through float64, which rounds beyond 2^53 and masks the mismatch.
                    # Beyond-range values raise OverflowError — refuse.
                    try:
                        if int(np.dtype(dtype).type(v)) != v:
                            return None
                    except (OverflowError, ValueError):
                        return None
                elif isinstance(v, float):
                    # The float-overflow rule (canonical): same-kind float packs when
                    # the destination can represent it — a FINITE source casting to an
                    # infinity is corruption (1e300 under FP32); a source infinity or
                    # NaN is faithful.
                    cast = np.dtype(dtype).type(v)
                    if np.isfinite(v) and not np.isfinite(cast):
                        return None
                    continue
                elif isinstance(v, Decimal):
                    # The float-overflow rule, Decimal form.
                    try:
                        cast = np.dtype(dtype).type(v)
                    except (OverflowError, ValueError):
                        return None
                    if v.is_finite() and not np.isfinite(cast):
                        return None
                    continue
                elif isinstance(v, np.longdouble):
                    # The float-overflow rule, checked in the ORIGINAL
                    # precision (never coerced through Python float).
                    cast = np.dtype(dtype).type(v)
                    if np.isfinite(v) and not np.isfinite(cast):
                        return None
                    continue
            return data
        return None
    if datatype == "BOOL":
        # DATATYPE_MAP stores BOOL as int8 storage, indistinguishable by dtype: key on
        # the declared datatype. astype(int8) preserves any nonzero byte where the wire
        # requires exactly 0 or 1.
        if not (
            np.issubdtype(data.dtype, np.integer)
            or np.issubdtype(data.dtype, np.floating)
        ):
            return None
        if not bool(np.all((data == 0) | (data == 1))):
            return None
        return data
    # Dtype admission by KIND: "i"/"u" integers, "m" timedelta64 (issubdtype reports it
    # as an integer only on some versions — the admission is version-independent),
    # floating via issubdtype (admits longdouble).
    if not (data.dtype.kind in "ium" or np.issubdtype(data.dtype, np.floating)):
        return None
    if np.issubdtype(dtype, np.floating) and np.issubdtype(data.dtype, np.floating):
        # Same-kind float narrowing follows the pre-change conversion contract (the cast
        # packs — FP64 under FP32 packs as its rounding), except the never-corrupt rule:
        # a FINITE source beyond the range overflows to an infinity the model never
        # produced.
        if np.dtype(dtype).itemsize < data.dtype.itemsize:
            finite_source = np.isfinite(data)
            with np.errstate(over="ignore"):
                cast = data.astype(dtype)
            if bool(np.any(finite_source & ~np.isfinite(cast))):
                return None
            # The overflow check already computed the cast — return it
            # so the encoder writes these bytes without a second cast
            return cast
        return data
    if np.issubdtype(dtype, np.integer) and data.dtype.kind in "ium":
        # Integer to integer (timedelta64 included): the range check is two C-level
        # reductions, exactly as strict as a cast round-trip — the hot path must not pay
        # the round-trip.
        info = np.iinfo(dtype)
        if not bool(data.min() >= info.min and data.max() <= info.max):
            return None
        return data
    # Cross-kind narrowing: INTEGER sources under float declarations keep the
    # exact-representability proof below; FLOAT sources under integer declarations
    # follow the pre-change conversion contract (an FP64 1.25 under INT32 packs as 1).
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            cast = data.astype(dtype)
            if data.dtype.kind in "iu" and np.issubdtype(dtype, np.floating):
                # FAST PATH — strict mantissa-band range check: every integer with
                # magnitude strictly below 2**(nmant + 1) is EXACTLY representable in
                # the destination float (FP32: 2**24, FP16: 2**11), so a cast whose
                # extremes lie strictly inside that band is provably lossless — the
                # isfinite scan, the round-trip, and the saturation check below are
                # unnecessary (two float reductions replace ~1.6ms per 1M elements). No
                # rounded value slips through: an original ABOVE the band casts to at
                # least the band edge, and a beyond-range integer casts to an infinity —
                # both fail the strict inequality. The cast is RETURNED so the packer
                # skips its second astype.
                if data.size > 0:
                    _exact = 2 ** (np.finfo(cast.dtype).nmant + 1)
                    if cast.max() < _exact and cast.min() > -_exact:
                        return cast
                # An integer beyond the float's range casts to an infinity, and the
                # invalid back-cast wraps to an extreme integer that can equal the
                # original (int32 -2**31 -> float16 -inf -> int32 -2**31): refuse
                # non-finite intermediates.
                if not bool(np.all(np.isfinite(cast))):
                    return None
                # FAST PATH — the SAME vectorized back-cast round-trip the base uses
                # (C-level int==int comparison, no Python loop).
                if isinstance(data, np.ma.MaskedArray) and bool(np.any(data.mask)):
                    visible = ~data.mask.reshape(-1)
                    vis_cast = np.asarray(cast).reshape(-1)[visible]
                    vis_data = np.asarray(data).reshape(-1)[visible]
                    if not bool(np.all(vis_cast.astype(data.dtype) == vis_data)):
                        return None
                elif not bool(np.all(cast.astype(data.dtype) == data)):
                    return None
                # BOUNDARY CHECK — only int64/uint64 sources can reach the source type's
                # float extreme. Check the CAST values (float32 reductions are ~2x
                # faster): a cast value at the extreme means the back-cast may have
                # SATURATED (uint64 max -> float32 2**64 -> back-cast saturates to the
                # original on some platforms). Python int comparison is exact.
                if data.dtype.itemsize > 4 and data.size > 0:
                    _info = np.iinfo(data.dtype)
                    _fmax = np.dtype(dtype).type(_info.max)
                    _fmin = np.dtype(dtype).type(_info.min)
                    _cast_max = cast.max()
                    _cast_min = cast.min()
                    if _cast_max >= _fmax or _cast_min <= _fmin:
                        # Some values at the extreme — Python int
                        # comparison for only those (typically 0-2)
                        data_flat = data.reshape(-1)
                        cast_flat = cast.reshape(-1)
                        _extreme = (cast_flat >= _fmax) | (cast_flat <= _fmin)
                        _idx = np.where(_extreme)[0]
                        if not all(
                            int(cast_flat[i]) == int(data_flat[i]) for i in _idx
                        ):
                            return None
                # The validated CAST is returned — no second conversion.
                return cast
            # The pre-change conversion contract — see above.
            return cast
    except (ValueError, OverflowError, TypeError):
        return None


def _encode_output_bytes(output: Any) -> bytes | None:
    """Encode one output's tensor bytes, or None when unframable.

    Unframable outputs (unknown datatypes, unsupported BYTES elements,
    shape/data mismatches, oversized elements) fall back to inline JSON
    in the header, which is protocol-legal — matching the plain-JSON
    path's tolerance of the same conditions. An UNPROVABLE NARROWING
    (an ndarray whose values cannot be represented under the declared
    datatype) raises instead: the inline fallback would emit those
    values under a datatype they do not match — protocol-invalid for
    binary clients reading typed chunks.
    """
    data = getattr(output.data, "root", output.data)
    datatype = str(output.datatype or "")
    # Narrowing refusal sits OUTSIDE the local handler below: values the declared
    # datatype cannot represent must fail loudly, never silently downgrade a negotiated
    # binary output to inline JSON with wrong values. The pre-change astype path
    # silently truncated; the gRPC raw path rejects — this follows the gRPC discipline.
    dtype = DATATYPE_MAP.get(datatype)
    # An ALL-masked array has no visible values — narrowing validation is vacuous; the
    # masked contract inside the pack owns the entries.
    all_masked = isinstance(data, np.ma.MaskedArray) and bool(np.all(data.mask))
    validated = data
    if (
        dtype is not None
        and not all_masked
        and isinstance(data, np.ndarray)
        and data.dtype != dtype
        and data.dtype.itemsize > dtype.itemsize
    ):
        validated = _values_fit(data, dtype, datatype)
        if validated is None:
            # The value-exactness rule is documented on _values_fit.
            raise BinaryTensorError(
                f"binary output declared {datatype} "
                f"({dtype.itemsize} bytes) but the array dtype is "
                f"{data.dtype} ({data.dtype.itemsize} bytes) with "
                f"values outside the destination range"
            )
    data = validated
    try:
        if datatype == _BYTES_DATATYPE:
            elements = _bytes_wire_elements(output, data)
            if elements is None:
                return None
            return _pack_bytes_elements(elements)
        if dtype is None:
            return None
        if isinstance(data, np.ma.MaskedArray) and bool(np.any(data.mask)):
            # The masked contract: a masked entry never emits a byte that misrepresents
            # it as valid data (tobytes writes the FILL VALUE). Floating destinations
            # take NaN (the missing signal the list and gRPC raw paths emit); integer
            # and BOOL destinations have no faithful byte — refusal converts to the
            # inline-JSON fallback.
            if np.issubdtype(dtype, np.floating):
                if data.dtype.kind == "O":
                    # Fill masked positions with NaN BEFORE the cast: a masked position
                    # may hold a NON-NUMERIC value the cast would reject — the masked
                    # contract owns those positions. Visible values still cast under the
                    # never-corrupt rule.
                    data = np.ma.filled(data, np.nan).astype(dtype)
                else:
                    # CONVERTING TO THE DESTINATION DTYPE FIRST (np.ma.filled cannot
                    # write NaN into an integer-dtype array).
                    data = np.ma.filled(data.astype(dtype), np.nan)
            else:
                raise BinaryTensorError(
                    f"binary output declared {datatype} but the array "
                    "carries masked entries with no faithful binary "
                    "representation (inline JSON renders them as null)"
                )
        if not isinstance(data, np.ndarray):
            data = np.asarray(data, dtype=dtype)
        elif data.dtype != dtype:
            # Same-width or widening conversion, or a value-checked lossless narrowing.
            # Same-width cross-kind conversions follow numpy's astype semantics and CAN
            # alter values (float 1.5 under INT32 packs as 1; int32 under FP32 rounds
            # above 2^24; uint32 under INT32 wraps) — a documented divergence from the
            # plain-JSON path, matching the base REST behavior.
            data = data.astype(dtype)
        # NOTE: no reshape — tobytes(order="C") on a flat contiguous
        # array does not depend on .shape, and a declared-shape/data
        # mismatch passes through the same way the JSON path tolerates
        # it (binary_data_size remains authoritative for framing).
        # Ensure little-endian contiguous, as required by the wire format
        if data.dtype.byteorder == ">" or (
            data.dtype.byteorder == "=" and not np.little_endian
        ):
            data = data.astype(data.dtype.newbyteorder("<"))
        return data.tobytes(order="C")
    except (BinaryTensorError, ValueError, TypeError, struct.error):
        # ValueError: unframable data/shape combinations;
        # struct.error: BYTES elements >= 4 GiB overflow the
        # 4-byte length prefix
        return None


def _inline_json_element(elem: Any) -> Any:
    """Inline header representation for one data element.

    Bytes elements decode as UTF-8 strings; strings carrying surrogate
    escapes (the parser's non-UTF-8 bridge) map losslessly through
    latin-1, since JSON cannot carry lone surrogates. Nested lists (a
    model's data matching a multi-dimensional shape) recurse, matching
    the plain-JSON path's structure.
    """
    if isinstance(elem, (bytes, bytearray)):
        return elem.decode("utf-8", "replace")
    if isinstance(elem, str):
        try:
            elem.encode("utf-8")
            return elem
        except UnicodeEncodeError:
            return elem.encode("utf-8", "surrogateescape").decode("latin-1")
    if isinstance(elem, (list, tuple)):
        return [_inline_json_element(item) for item in elem]
    if isinstance(elem, np.ndarray):
        # A NESTED ndarray converts to plain Python values, matching the plain-JSON path
        # (the header dump carries no NumPy option — an unconverted array would fail
        # with TypeError). orjson's native reader builds typed Rust slices WITHOUT an
        # alignment check.
        return [_inline_json_element(item) for item in elem.reshape(-1).tolist()]
    if isinstance(elem, np.generic):
        # A loose NumPy scalar (np.float32(0.1) from a hand-built list) converts to its
        # Python value, matching the plain-JSON path — OPT_SERIALIZE_NUMPY would render
        # the shortest form (0.1, not 0.10000000149011612).
        return elem.item()
    return elem


def _inline_json_data(data: Any) -> Any:
    """Inline header representation for JSON-resolved outputs.

    Both the element form (lists, including nested element form
    matching a multi-dimensional shape) and array form (object- or
    'S'-dtype ndarrays from the parser or the model) go through the
    same element loop — orjson cannot serialize raw bytes, so an
    undecoded element would turn a protocol-legal JSON fallback into a
    500.

    FP32 arrays honour the rest_json_compact_floats opt-in: with the
    flag on, the flat array is serialized in isolation and returned
    as an orjson.Fragment (shortest round-trip text, byte-identical
    to the plain-JSON path's native rendering) so the fallback
    renders byte-identically — the fallback's contract is "what the
    JSON path would have returned". Default (flag off): tolist's
    widened Python floats, unchanged.
    """
    if isinstance(data, np.ndarray):
        if data.dtype.name == "float32":
            # Deferred import: reads the CURRENT flag value (set at
            # bootstrap from Settings in every process).
            from ..codecs.json import json_compact_floats_enabled

            if json_compact_floats_enabled() and type(data) is np.ndarray:
                # Only the exact base class: the unary renderer's
                # is_native_eligible uses the same rule — a subclass's
                # tolist() may produce different values (or a different
                # shape) than its base storage. Subclasses (including
                # matrices and masked arrays) fall to the element loop
                # below, which calls tolist() and preserves the
                # subclass's own semantics. Compact mode then skips
                # them, matching the unary path's behavior.
                flat = data.reshape(-1)
                if not flat.dtype.isnative:
                    # orjson raises on non-native endianness
                    flat = flat.astype(flat.dtype.newbyteorder("="))
                if not flat.flags.c_contiguous:
                    from numpy import ascontiguousarray

                    flat = ascontiguousarray(flat)
                if not flat.flags.aligned:
                    # orjson builds its FP32 slice with from_raw_parts on a *const f32
                    # pointer, which requires an aligned address — an unaligned view
                    # would be an undefined-behavior read on strict-alignment platforms.
                    from numpy import require

                    flat = require(flat, requirements=["C", "A"])
                # Serialize the normalized array in ISOLATION and embed the exact bytes:
                # the header dump carries no NumPy option, so no other ndarray can reach
                # the native reader — a stray one fails the dump with TypeError (the
                # pre-change failure mode).
                return orjson.Fragment(
                    orjson.dumps(flat, option=orjson.OPT_SERIALIZE_NUMPY)
                )
        data = data.reshape(-1).tolist()
    if isinstance(data, (list, tuple)):
        return [_inline_json_element(elem) for elem in data]
    if isinstance(data, np.generic):
        # A loose NumPy scalar ROOT converts to its Python value — the same conversion
        # list ELEMENTS get — matching the plain-JSON path's widened rendering; the
        # header dump would fail the raw scalar.
        return _inline_json_element(data)
    return data


def encode_binary_response(
    response: InferenceResponse,
    default_binary: bool = False,
    per_output: dict[str, bool] | None = None,
) -> tuple[bytes, int]:
    """Encode an InferenceResponse with per-output format resolution.

    Outputs resolved as binary contribute their raw bytes after the
    JSON header (with ``binary_data_size`` parameters); outputs
    resolved as JSON keep their inline data in the header.

    Returns ``(body, header_length)`` where ``header_length`` is the
    byte length of the JSON header (for the response's
    ``Inference-Header-Content-Length`` header).
    """
    header: dict[str, Any] = {
        "model_name": response.model_name,
        "model_version": response.model_version,
        "id": response.id,
        "outputs": [],
    }
    if response.parameters:
        header["parameters"] = response.parameters.model_dump(
            mode="json", exclude_unset=True, exclude_none=True
        )

    chunks: list[bytes] = []
    for output in response.outputs:
        wants_binary = default_binary
        if per_output is not None and output.name in per_output:
            wants_binary = per_output[output.name]

        params: dict[str, Any] = {}
        if output.parameters:
            params = output.parameters.model_dump(
                mode="json", exclude_unset=True, exclude_none=True
            )

        out_header: dict[str, Any] = {
            "name": output.name,
            "datatype": str(output.datatype or ""),
            "shape": list(output.shape or []),
        }

        raw = _encode_output_bytes(output) if wants_binary else None
        if wants_binary and raw is not None:
            params["binary_data_size"] = len(raw)
            out_header["parameters"] = params
            chunks.append(raw)
        else:
            data = getattr(output.data, "root", output.data)
            out_header["data"] = _inline_json_data(data)
            # A model-supplied binary_data_size must NOT survive on an inline-JSON
            # output: the client would read that many bytes from the binary section,
            # consuming the NEXT output's chunk.
            params.pop("binary_data_size", None)
            if params:
                out_header["parameters"] = params
        header["outputs"].append(out_header)

    # The header is dumped WITHOUT OPT_SERIALIZE_NUMPY: the compact FP32 roots embed as
    # pre-serialized Fragments (normalized first). Any OTHER ndarray raises TypeError —
    # the pre-change failure mode.
    header_bytes = orjson.dumps(header)
    return b"".join([header_bytes, *chunks]), len(header_bytes)
