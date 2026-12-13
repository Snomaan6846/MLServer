import numpy as np

from ..errors import InferenceError
from .json import json_compact_floats_enabled

from functools import lru_cache

from typing import Any

from ..types import RequestInput, ResponseOutput, Parameters, Datatype, TensorData
from ..types.tensordata import _DATATYPE_NUMPY_NAMES

from .base import InputCodec, register_input_codec, register_request_codec
from .utils import SingleInputRequestCodec, InputOrOutput, inject_batch_dimension
from .lists import is_list_of
from .string import encode_str

# Marks logical BYTES elements (the binary tensor transport's
# length-prefixed wire elements), preserving element semantics through
# container changes. A TUPLE sentinel: JSON parameters produce only
# lists, so a client cannot forge the flag; pickle (IPC) preserves it
# across the worker hop.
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


# The canonical mapping lives in types/tensordata.py (import direction:
# codec → types); _NumpyToDatatype inverts it below.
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


# Memoized for the serving hot path: dtype -> Datatype is a pure
# mapping. The bounded LRU admits every dtype (string dtypes included)
# without unbounded growth.
@lru_cache(maxsize=128)
def to_datatype(dtype: np.dtype) -> Datatype:
    as_str = str(dtype)

    if as_str not in _NumpyToDatatype:
        # If not present, try with kind
        as_str = getattr(dtype, "kind")

    return _NumpyToDatatype[as_str]


def _to_ndarray(input_or_output: InputOrOutput) -> np.ndarray:
    """Decode to an INDEPENDENT, writable array.

    The ndarray fast path returns a copy (not the zero-copy reshape
    view): every decode must be detached from the stored root, whose
    backing can be read-only (parser) or writable-but-shared (worker
    dispatch drops the read-only flag through serialisation).
    """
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

    # Ndarray fast path (binary REST): reshape with no element walk;
    # the copy at the return is the one the list path's np.array pays.
    if isinstance(data, np.ndarray) and data.dtype == dtype:
        # Let NumPy validate the reshape (it resolves negative
        # dimensions like [2, -1] by inferring them — the list path
        # always allowed this), then translate reshape failures to a
        # structured InferenceError.
        try:
            # Strip ndarray subclasses BEFORE the reshape: a subclass
            # keeps its dimensional rules through reshape (an np.matrix
            # with declared shape [2] reshapes to (1, 2)), while the
            # np.array conversion produces the declared (2,).
            result = np.asarray(data).reshape(input_or_output.shape)
        except ValueError as error:
            raise InferenceError(
                f"tensor data size {data.size} does not match the "
                f"declared shape {input_or_output.shape}: {error}"
            ) from error
        # PER-DECODE OWNERSHIP: the reshape view shares the backing;
        # worker dispatch can make it writable, so only the copy
        # detaches this decode.
        return result.copy()

    # Do not re-add a fromiter fast path: the element pre-scan costs
    # more than the C-level conversion it would guard.
    return np.array(data, dtype)


# The ndarray-native response pipeline runs at EVERY topology: the mode-aware TensorData
# serializer (python mode keeps the array, float32 widened to float64) plus orjson's
# OPT_SERIALIZE_NUMPY render eliminate the Python element list entirely — no
# materialisation work to relocate between processes. Byte-identity with the list path
# is verified by the wire fixtures.


# Below this payload size the wire root degrades to the element list —
# the same per-tensor line as vLLM V1's VLLM_MSGPACK_ZERO_COPY_THRESHOLD (256B).
_WIRE_SMALL_TENSOR_BYTES: int = 256


def _encode_data(data: np.ndarray, datatype: Datatype) -> Any:
    """Encode a model output tensor for the wire/IPC root.

    BYTES declarations keep their element forms; non-BYTES keep the
    ndarray (flat, detached, NaN-canonicalised) above
    ``_WIRE_SMALL_TENSOR_BYTES``, and degrade to the plain element
    list below it (FP32 exception: the compact-floats opt-in keeps
    the ndarray for any size). A non-base ndarray subclass always
    takes the tolist conversion.
    """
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

    # A subclass keeps the legacy LIST conversion — its tolist carries
    # the subclass's own semantics; the native paths read BASE storage.
    # Ordering after the BYTES handling above is load-bearing (a blanket
    # tolist would break the 'S' packed buffer and string paths).
    if type(data) is not np.ndarray:
        # Masked arrays arrive here too (a MaskedArray subclass): tolist
        # converts masked entries to None, and the floating NaN mapping
        # below applies the legacy convert_nan pass — matching the
        # list-path wire format for both.
        as_list = data.flatten().tolist()
        if np.issubdtype(data.dtype, np.floating):
            as_list = [None if (v is not None and v != v) else v for v in as_list]
        return as_list

    flat = data.ravel()
    if flat is data or flat.base is not None:
        # ravel returned a view of the caller's buffer; copy so post-encode
        # mutation of the model's output cannot change a response in flight.
        flat = flat.copy()
    if flat.dtype.kind == "f":
        # kind 'f' is exactly np.issubdtype(dtype, np.floating) for base
        # dtypes — a one-attribute check instead of the numerictypes walk.
        nan_mask = np.isnan(flat)
        if nan_mask.any():
            # Canonicalise NaN payloads to the quiet NaN: mask-assignment
            # with the np.nan scalar stores its bit pattern, so bit-exact
            # parity holds. Pinned by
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
        if not json_compact_floats_enabled():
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
        a decoded OUTPUT is a caller-owned value: the list path
        allocates a fresh array from the stored list, so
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
        # the request a later dump emits, the same semantics list storage provides.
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
