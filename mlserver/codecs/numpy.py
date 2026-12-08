import numpy as np

from typing import Any

from ..types import RequestInput, ResponseOutput, Parameters, Datatype, TensorData
from ..types.tensordata import _DATATYPE_NUMPY_NAMES

from .base import InputCodec, register_input_codec, register_request_codec
from .utils import SingleInputRequestCodec, InputOrOutput, inject_batch_dimension
from .lists import is_list_of
from .string import encode_str

# Parameter marking logical BYTES elements (the binary tensor
# transport's length-prefixed wire elements).  Flagged data preserves
# element semantics through container changes — the NumPy codec decodes
# it as an object array of exact byte elements — while unflagged bytes
# lists keep the legacy packed-buffer interpretation.
#
# The value is a TUPLE sentinel: JSON parameters can only produce
# lists, so a client cannot forge the flag through an ordinary request
# (Parameters uses extra="allow", making any string key wire-settable).
# Pickle (IPC) preserves tuples, so the flag survives the worker hop.
LOGICAL_BYTES_ELEMENTS = "_mlserver_logical_bytes_elements"
LOGICAL_BYTES_SENTINEL = ("mlserver-internal", "logical-bytes-elements")


def set_logical_elements(request_input: InputOrOutput) -> None:
    """Mark an input as carrying logical (opaque) byte elements.

    Used by test fixtures and any internal caller that needs to flag
    programmatic inputs; the binary tensor transport's parser sets the
    sentinel directly on the raw header dict (pre-validation, before
    the RequestInput object exists).
    """
    if request_input.parameters is None:
        request_input.parameters = Parameters()
    setattr(request_input.parameters, LOGICAL_BYTES_ELEMENTS, LOGICAL_BYTES_SENTINEL)


def _is_sentinel(value: Any) -> bool:
    return isinstance(value, tuple) and value == LOGICAL_BYTES_SENTINEL


def _has_logical_elements(input_or_output: InputOrOutput) -> bool:
    params = input_or_output.parameters
    if params is None:
        return False
    value = getattr(params, LOGICAL_BYTES_ELEMENTS, None)
    if _is_sentinel(value):
        return True
    # Adaptive batching aggregates duplicate parameters into lists;
    # every-sentinel means every merged entry carried logical elements
    return (
        isinstance(value, list) and bool(value) and all(_is_sentinel(v) for v in value)
    )


# One canonical mapping lives in types/tensordata.py; the codec
# imports it (never the other way around — the codec depends on the
# types package). _NumpyToDatatype inverts it below, adding the
# string-kind aliases for the reverse direction.
_DatatypeToNumpy = _DATATYPE_NUMPY_NAMES

_NumpyToDatatype = {value: key for key, value in _DatatypeToNumpy.items()}

# NOTE: numpy has more types than v2 protocol
_NumpyToDatatype["object"] = Datatype.BYTES
_NumpyToDatatype["S"] = Datatype.BYTES
_NumpyToDatatype["U"] = Datatype.BYTES


def to_dtype(input_or_output: InputOrOutput) -> "np.dtype":
    dtype = _DatatypeToNumpy[Datatype(input_or_output.datatype)]

    if input_or_output.datatype == "BYTES":
        data = getattr(input_or_output.data, "root", input_or_output.data)
        if is_list_of(data, str):
            # Handle special case of strings being treated as Numpy arrays
            return np.dtype(str)

        if _has_logical_elements(input_or_output) or (
            isinstance(data, np.ndarray) and data.dtype == object
        ):
            # Opaque byte elements (e.g. from the binary tensor
            # transport): each element keeps its exact value and length
            # — no fixed-width truncation, no trailing-NUL stripping.
            # The flag survives container changes (batching converts
            # the object array to a plain list).
            return np.dtype(object)

        # bytes have variable size, so need to specify as part of type
        # TODO: Make elem size variable (and not just the last dimension)
        elem_size = input_or_output.shape[-1]
        return np.dtype((dtype, elem_size))

    return np.dtype(dtype)


# Memoized for base dtypes (the serving hot path): dtype -> Datatype is a
# pure mapping; a cache miss (compound/structured dtypes) falls through to
# the uncached computation below.
_DTYPE_TO_DATATYPE_CACHE: dict = {}


def to_datatype(dtype: np.dtype) -> Datatype:
    cached = _DTYPE_TO_DATATYPE_CACHE.get(dtype)
    if cached is not None:
        return cached

    as_str = str(dtype)

    if as_str not in _NumpyToDatatype:
        # If not present, try with kind
        as_str = getattr(dtype, "kind")

    datatype = _NumpyToDatatype[as_str]
    if dtype.base is dtype:
        _DTYPE_TO_DATATYPE_CACHE[dtype] = datatype
    return datatype


def _to_ndarray(input_or_output: InputOrOutput) -> np.ndarray:
    data = getattr(input_or_output.data, "root", input_or_output.data)
    dtype = to_dtype(input_or_output)

    if Datatype(input_or_output.datatype) == Datatype.BYTES:
        if _has_logical_elements(input_or_output) or (
            isinstance(data, np.ndarray) and data.dtype == object
        ):
            # Logical byte elements: exact values and lengths, with no
            # packed-buffer interpretation.
            return np.array(data, dtype=object)

        if is_list_of(data, bytes):
            # If the inputs is of type `BYTES`, there could be multiple "lists"
            # serialised into multiple buffers.
            # We will deserialise all of them and concatenate them together.
            decoded = [np.frombuffer(buffer, dtype) for buffer in data]
            return np.concatenate(decoded)

    # Ndarray fast path: an ndarray of the target dtype (from the binary REST path)
    # reshapes to the declared shape with no element walk — the win over the list path
    # is the avoided iteration (the copy at the return is the same one the pre-change
    # np.array conversion paid).
    if isinstance(data, np.ndarray) and data.dtype == dtype:
        # Let NumPy validate the reshape (it resolves negative
        # dimensions like [2, -1] by inferring them — the list path
        # always allowed this), then translate reshape failures to a
        # structured InferenceError.
        try:
            # Strip ndarray subclasses BEFORE the reshape: a subclass
            # keeps its dimensional rules through reshape (an np.matrix
            # with declared shape [2] reshapes to (1, 2)), while the
            # pre-change np.array path produced the declared (2,).
            result = np.asarray(data).reshape(input_or_output.shape)
        except ValueError as error:
            from ..errors import InferenceError

            raise InferenceError(
                f"tensor data size {data.size} does not match the "
                f"declared shape {input_or_output.shape}: {error}"
            ) from error
        # PER-DECODE OWNERSHIP (the pre-change contract): every decode returns an
        # independent, writable array — an in-place change to one decode never reaches
        # the input or a later decode. The reshape view alone shares the backing buffer,
        # and the backing is writable in every reachable state: fresh parser buffers,
        # model-constructed requests, and — critically — inputs reconstructed by worker
        # dispatch (queue/ZeroMQ serialization drops the read-only flag the parser set,
        # so a read-only buffer arrives writable in the worker). The copy costs the same
        # one buffer copy per decode the pre-change path paid.
        return result.copy()

    # List and every other root: the pre-change np.array conversion, unchanged. Do not
    # re-add a fromiter fast path: proving every element is a scalar (fromiter silently
    # converts nested lists and truthy iterables — the BOOL wire format depends on it)
    # costs an O(N) Python scan that outweighs the C-level conversion it would guard.
    return np.array(data, dtype)


# The ndarray-native response pipeline runs at EVERY topology: the mode-aware TensorData
# serializer (python mode keeps the array, float32 widened to float64) plus orjson's
# OPT_SERIALIZE_NUMPY render eliminate the Python element list entirely — no
# materialisation work to relocate between processes. Byte-identity with the list path
# is verified by the wire fixtures.


# Small-tensor boundary economy: below this many BYTES of payload, the wire
# root degrades to the plain element list (the pre-ndarray representation).
# The vLLM V1 IPC draws the same per-tensor line (VLLM_MSGPACK_ZERO_COPY_THRESHOLD,
# default 256B): at tiny sizes the ndarray's pickle scaffolding and per-load
# reconstruction churn cost more than the list conversion itself, while at
# dense sizes the native buffer pays for itself. The list and native roots
# render byte-identically — the wire fixtures pin every shape class on BOTH
# paths, so the threshold only selects which representation carries the value.
_WIRE_SMALL_TENSOR_BYTES: int = 256


def _encode_data(data: np.ndarray, datatype: Datatype) -> Any:
    # Non-BYTES tensors keep their NumPy representation (flat view) to the wire.
    if datatype == Datatype.BYTES:
        if np.issubdtype(data.dtype, str):
            # Handle special case of a string Numpy array, where the diff elems
            # need to be encoded as well
            as_list = data.flatten().tolist()
            return list(map(encode_str, as_list))

        if np.issubdtype(data.dtype, bytes):
            # `tobytes` is way faster than tolist, although it's harder to serialise
            # and only makes sense for actual bytes inputs (#253).
            # Note that `.tobytes()` will return a single `bytes` payload, thus we
            # need to encapsulate it into a list so that it's compatible.
            return [data.tobytes()]

        # Opaque byte elements (e.g. object arrays): exact values and
        # lengths as an element list.
        return data.flatten().tolist()

    # A custom ndarray SUBCLASS keeps the legacy LIST conversion at the codec boundary —
    # AFTER the BYTES handling above (whose tolist/tobytes run the subclass's
    # conversions correctly: a blanket tolist here would hand the string path Python
    # strings where the bytestream requires bytes, and split the 'S' packed buffer into
    # unpadded elements). The pre-change path materialised every non-BYTES output
    # through the subclass's own tolist (a model returning a subclass whose tolist maps
    # labels served the mapped values); the ndarray-native paths read the BASE storage
    # and would drop them. Only the exact base class takes the native representation.
    if type(data) is not np.ndarray:
        as_list = data.flatten().tolist()
        if np.issubdtype(data.dtype, np.floating):
            as_list = [None if (v is not None and v != v) else v for v in as_list]
        return as_list

    if isinstance(data, np.ma.MaskedArray):
        # Masked arrays keep the legacy list representation: tolist converts masked
        # entries to None, matching the pre-ndarray wire format (an ndarray root would
        # carry the MaskedArray subclass through to the wire encoders, whose tobytes()
        # substitutes the fill_value). A VISIBLE NaN becomes None too — the legacy
        # convert_nan pass applied it to every floating output.
        as_list = data.flatten().tolist()
        if np.issubdtype(data.dtype, np.floating) and np.isnan(data).any():
            as_list = [None if (v is not None and v != v) else v for v in as_list]
        return as_list

    flat = data.ravel()
    if flat is data or flat.base is not None:
        # ravel returned a view sharing the caller's buffer; copy to detach so
        # post-encode mutation of the model's output (e.g. a model reusing its buffer
        # for the next request) cannot change a response still in flight. Fires for
        # every contiguous output (ravel returns a view of itself) — one memcpy per
        # output tensor, the accepted cost of buffer safety.
        flat = flat.copy()
    if flat.dtype.kind == "f":
        # kind 'f' is exactly np.issubdtype(dtype, np.floating) for base
        # dtypes — a one-attribute check instead of the numerictypes walk.
        nan_mask = np.isnan(flat)
        if nan_mask.any():
            # Canonicalise noncanonical NaN bit patterns (e.g. 0x7FC00001) to the
            # canonical quiet NaN: mask-assignment with the np.nan scalar stores that
            # constant's bits (a scalar broadcast, not an FPU arithmetic op), so every
            # NaN payload collapses to one bit pattern and bit-exact parity checks hold.
            # In-place is safe: flat is private here (explicit copy above, or ravel's
            # own copy for non-contiguous inputs). Verified by
            # TestBufferMutation.test_nan_payload_does_not_mutate_source.
            flat[nan_mask] = np.nan
    if flat.nbytes <= _WIRE_SMALL_TENSOR_BYTES:
        if flat.dtype != np.float32:
            # The documented contract scopes the compact feature to FP32:
            # "applies to NumPy-backed FP32 tensor data." Non-FP32 dtypes
            # have no compact rendering — list conversion is always the
            # cheaper IPC representation regardless of the flag.
            return flat.tolist()
        # The compact-FP32 opt-in requires the ndarray root: orjson's
        # OPT_SERIALIZE_NUMPY writes the shortest float32 round-trip repr
        # from the base-class buffer, while a tolist'd root holds Python
        # floats (widened — the default mode's byte-preserving form).
        # In shared adaptive-batch mode, the ContextVar reflects the
        # request that started the collector task. The AdaptiveBatcher
        # saves each request's compact state at enqueue time and scopes
        # the override around the batch prediction — if ANY co-batched
        # request needs compact, the ndarray root is preserved for the
        # whole batch; each response renderer applies its own setting
        # at the wire boundary.
        from .json import _CompactFloatsFlag, json_compact_floats_enabled

        if not (json_compact_floats_enabled() or _CompactFloatsFlag._default):
            return flat.tolist()
    return flat


def convert_nan(val):
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return None

    return val


@register_input_codec
class NumpyCodec(InputCodec):
    """
    Decodes an request input (response output) as a NumPy array.
    """

    ContentType = "np"
    TypeHint = np.ndarray

    @classmethod
    def can_encode(csl, payload: Any) -> bool:
        return isinstance(payload, np.ndarray)

    @classmethod
    def encode_output(cls, name: str, payload: np.ndarray, **kwargs) -> ResponseOutput:
        datatype = to_datatype(payload.dtype)

        shape = inject_batch_dimension(list(payload.shape))

        return ResponseOutput(
            name=name,
            datatype=datatype,
            shape=shape,
            data=_encode_data(payload, datatype),
            parameters=Parameters(content_type=cls.ContentType),
        )

    @classmethod
    def decode_output(cls, response_output: ResponseOutput) -> np.ndarray:
        """Decode an encoded output, DETACHED from the response.

        The request path may share the input buffer (zero-copy is the
        point for incoming data — the request is consumed once), but
        a decoded OUTPUT is a caller-owned value: the pre-change
        list path allocated a fresh array from the stored list, so
        assigning to a decoded output never reached the response.
        The ndarray fast path's writable view broke that boundary —
        copy here, keep the zero-copy path for decode_input.
        """
        decoded = cls.decode_input(response_output)  # type: ignore
        root = getattr(response_output.data, "root", None)
        if isinstance(decoded, np.ndarray) and isinstance(root, np.ndarray):
            if np.shares_memory(decoded, root):
                # The fast path returned a view of the response's own buffer: copy so
                # mutations of the decoded value cannot reach the stored response.
                return decoded.copy()
        return decoded

    @classmethod
    def encode_input(cls, name: str, payload: np.ndarray, **kwargs) -> RequestInput:
        output = cls.encode_output(name=name, payload=payload)

        # The stored request data is an IMMUTABLE snapshot: an ndarray root is marked
        # read-only, so decode hands out per-decode writable copies (the
        # read-only-backing rule) — a model's in-place preprocessing can never mutate
        # the request a later dump emits, the semantics the pre-change list storage had.
        # _encode_data already detached the buffer, so freezing needs no second copy.
        # List roots (BYTES elements) keep list mutability, as before.
        root = output.data.root
        if isinstance(root, np.ndarray) and root.flags.writeable:
            root.flags.writeable = False

        return RequestInput(
            name=output.name,
            datatype=output.datatype,
            shape=output.shape,
            data=TensorData(root=root),
            parameters=Parameters(content_type=cls.ContentType),
        )

    @classmethod
    def decode_input(cls, request_input: RequestInput) -> np.ndarray:
        model_data = _to_ndarray(request_input)

        try:
            return model_data.reshape(request_input.shape)
        except ValueError as error:
            # A shape mismatch after dtype conversion (e.g. a float64 root with FP32
            # declaration): translate to the same structured InferenceError the
            # matching-dtype fast path raises, not a bare ValueError (a 500).
            from ..errors import InferenceError

            raise InferenceError(
                f"tensor data size {model_data.size} does not match "
                f"the declared shape {request_input.shape}: {error}"
            ) from error


@register_request_codec
class NumpyRequestCodec(SingleInputRequestCodec):
    """
    Decodes the first input (output) of request (response) as a NumPy array.
    This codec can be useful for cases where the whole payload is a single
    NumPy tensor.
    """

    InputCodec = NumpyCodec
    ContentType = NumpyCodec.ContentType
