from typing import Any

from ..types import (
    InferenceRequest,
    InferenceResponse,
    RequestInput,
    RequestOutput,
    ResponseOutput,
    MetadataTensor,
    Parameters,
)
from ..settings import ModelSettings
from .base import (
    find_input_codec,
    find_input_codec_by_payload,
    find_request_codec,
    find_request_codec_by_payload,
    RequestCodec,
    InputCodecLike,
    RequestCodecLike,
)
from .errors import CodecError

DefaultOutputPrefix = "output-"
DefaultInputPrefix = "input-"

InputOrOutput = RequestInput | ResponseOutput
Codec = InputCodecLike | RequestCodecLike

Parametrised = (
    InferenceRequest | RequestInput | RequestOutput | ResponseOutput | InferenceResponse
)
Tagged = MetadataTensor | ModelSettings
DecodedParameterName = "_decoded_payload"


def inject_batch_dimension(shape: list[int]) -> list[int]:
    """
    Utility method to ensure that 1-dimensional shapes
    assume that `[N] == [N, D]`.
    """
    if len(shape) > 1:
        return shape

    return shape + [1]


def _get_content_type(
    request: Parametrised, metadata: Tagged | None = None
) -> str | None:
    if request.parameters and request.parameters.content_type:
        return request.parameters.content_type

    if metadata is not None:
        if metadata.parameters and metadata.parameters.content_type:
            return metadata.parameters.content_type

    return None


def _save_decoded(parametrised_obj: Parametrised, decoded_payload: Any):
    if not parametrised_obj.parameters:
        parametrised_obj.parameters = Parameters()

    setattr(parametrised_obj.parameters, DecodedParameterName, decoded_payload)


def encode_response_output(
    payload: Any,
    request_output: RequestOutput,
    metadata_outputs: dict[str, MetadataTensor] = {},
) -> ResponseOutput | None:
    output_metadata = metadata_outputs.get(request_output.name)
    content_type = _get_content_type(request_output, output_metadata)
    codec = (
        find_input_codec(content_type)
        if content_type
        else find_input_codec_by_payload(payload)
    )

    if not codec:
        return None

    return codec.encode_output(
        name=request_output.name,
        payload=payload,
    )


def encode_inference_response(
    payload: Any,
    model_settings: ModelSettings,
) -> InferenceResponse | None:
    # TODO: Allow users to override codec through model's metadata
    codec = find_request_codec_by_payload(payload)

    if not codec:
        return None

    model_version = None
    if model_settings.parameters:
        model_version = model_settings.parameters.version

    return codec.encode_response(model_settings.name, payload, model_version)


# The batcher sets this marker on inputs it NORMALIZED for merging (distinct from the
# parser's byte-preservation sentinel): the implicit NumPy fallback in
# decode_request_input fires on THIS marker — a standalone binary input keeps its raw
# TensorData (the pre-change behaviour), while a MERGED batch input takes the NumPy
# fallback.
_BATCH_NORMALIZED = "_mlserver_batch_normalized"


def strip_wire_batch_markers(payload: InferenceRequest) -> None:
    """Remove the batcher's internal normalization marker from every
    input's parameters.

    The marker is INTERNAL state: only the batcher sets it, below the
    inference seam, and it must survive the batcher-to-worker
    serialization — so it travels in Parameters (an extra field).
    That makes it forgeable from the wire unless the seam strips it:
    a client sending the key on a STANDALONE input would otherwise
    make decode_request_input treat it as proof that batching
    occurred (state provenance, CWE-345). The inference seam
    (DataPlane payload preparation) calls this before the model —
    and the batcher sets the marker only AFTER that point, on the
    merged request it constructs itself.
    """
    for request_input in payload.inputs:
        params = request_input.parameters
        if params is not None and params.model_extra:
            params.model_extra.pop(_BATCH_NORMALIZED, None)


def decode_request_input(
    request_input: RequestInput,
    metadata_inputs: dict[str, MetadataTensor] = {},
    default_codec: InputCodecLike | None = None,
    skip_implicit_fallback: bool = False,
) -> Any | None:
    input_metadata = metadata_inputs.get(request_input.name)
    content_type = _get_content_type(request_input, input_metadata)
    if content_type is None:
        # Selection order (canonical): explicit parameters, model metadata, an EXISTING
        # decoded value, the CALLER'S default codec, and only then the sentinel-based
        # NumPy fallback. The existing decode reflects the codec that was ACTUALLY
        # selected — it wins over the caller's default, including a cached None; without
        # this check, a later decode with a different default re-decodes through the
        # wrong contract and fails where the first decode succeeded.
        if has_decoded(request_input):
            return get_decoded(request_input)
        if default_codec is not None:
            # The caller's default is scoped to THIS CALL: its result is returned
            # directly, NOT cached — a later decode without the default must not find
            # it.
            return default_codec.decode_input(request_input)
        # The batcher's merged BYTES input carries normalized logical byte elements
        # (per-request content types cleared: any one would mis-decode the others'). The
        # NumPy codec is their consumer — select it before the no-codec None, so
        # MLModel.decode returns the decoded array for merged batches whose models
        # declare no input content type. SKIPPED when a request codec owns the input
        # decode: SingleInputRequestCodec returns a cached value without consulting its
        # InputCodec, and this fallback would preempt it with an ndarray.
        if skip_implicit_fallback:
            return None
        from .numpy import NumpyCodec

        # The implicit NumPy fallback fires ONLY on the BATCHER's normalization marker —
        # the parser's sentinel alone (a standalone binary input with a trailing NUL)
        # does NOT trigger it — and requires a BYTES tensor: a non-BYTES input carrying
        # the marker (a forged parameter the seam did not strip) must never take the
        # NumPy packed-byte path.
        params = request_input.parameters
        if (
            str(request_input.datatype) == "BYTES"
            and params is not None
            and getattr(params, _BATCH_NORMALIZED, None)
        ):
            # Return WITHOUT caching: _save_decoded would make a later
            # model.decode_request(request, default_codec=...) find the cached ndarray
            # and SKIP the request codec (SingleInputRequestCodec checks has_decoded
            # before consulting its InputCodec); the request-codec flows skip this
            # fallback anyway.
            return NumpyCodec.decode_input(request_input)
        return None

    codec = find_input_codec(content_type)
    if codec is None:
        # An UNREGISTERED content_type resolves to no codec: the canonical selection
        # order above applies (existing decoded value, then the caller's default, scoped
        # to this call) — previously the lookup's None ended the selection, returning
        # raw data where the pre-change code fell through to the default.
        if has_decoded(request_input):
            return get_decoded(request_input)
        if default_codec is not None:
            return default_codec.decode_input(request_input)
        return None

    decoded_payload = codec.decode_input(request_input)
    _save_decoded(request_input, decoded_payload)
    return decoded_payload


def decode_inference_request(
    inference_request: InferenceRequest,
    model_settings: ModelSettings | None = None,
    metadata_inputs: dict[str, MetadataTensor] = {},
) -> Any | None:
    # A request codec (metadata-selected below) OWNS the input
    # decode: the implicit sentinel fallback must not run first and cache an ndarray
    # that preempts the request codec's own decoding. Input-level explicit/metadata
    # selectors still run (an input selector outranks the request codec) and populate
    # the cache the request codecs read; the fallback's conversion is neither cached nor
    # returned here.
    request_content_type = _get_content_type(inference_request, model_settings)
    request_codec = (
        find_request_codec(request_content_type)
        if request_content_type is not None
        else None
    )
    for request_input in inference_request.inputs:
        decode_request_input(
            request_input, metadata_inputs, skip_implicit_fallback=True
        )

    if request_codec is not None:
        decoded_payload = request_codec.decode_request(inference_request)
        _save_decoded(inference_request, decoded_payload)
        return decoded_payload

    return inference_request


def has_decoded(parametrised_obj: Parametrised) -> bool:
    if parametrised_obj.parameters:
        return hasattr(parametrised_obj.parameters, DecodedParameterName)

    return False


def get_decoded(parametrised_obj: Parametrised) -> Any:
    if has_decoded(parametrised_obj):
        return getattr(parametrised_obj.parameters, DecodedParameterName)


def get_decoded_or_raw(parametrised_obj: Parametrised) -> Any:
    if not has_decoded(parametrised_obj):
        if isinstance(parametrised_obj, RequestInput):
            # If this is a RequestInput, return its data
            return parametrised_obj.data

        if isinstance(parametrised_obj, ResponseOutput):
            # If this is a ResponseOutput, return its data
            return parametrised_obj.data

        # Otherwise, return full object
        return parametrised_obj

    return get_decoded(parametrised_obj)


class SingleInputRequestCodec(RequestCodec):
    """
    The SingleInputRequestCodec can be used as a "meta-implementation" for other
    codecs. Its goal to decode the whole request simply as the first decoded
    element.
    """

    InputCodec: InputCodecLike | None = None

    @classmethod
    def can_encode(cls, payload: Any) -> bool:
        if cls.InputCodec is None:
            return False

        return cls.InputCodec.can_encode(payload)

    @classmethod
    def encode_response(
        cls,
        model_name: str,
        payload: Any,
        model_version: str | None = None,
        **kwargs,
    ) -> InferenceResponse:
        if cls.InputCodec is None:
            raise NotImplementedError(
                f"No input codec found for {type(cls)} request codec"
            )

        output = cls.InputCodec.encode_output(
            f"{DefaultOutputPrefix}1", payload, **kwargs
        )
        return InferenceResponse(
            model_name=model_name,
            model_version=model_version,
            parameters=Parameters(content_type=cls.ContentType),
            outputs=[output],
        )

    @classmethod
    def decode_response(cls, response: InferenceResponse) -> Any:
        if len(response.outputs) != 1:
            raise CodecError(
                f"The '{cls.ContentType}' codec only supports a single output tensor "
                f"({len(response.outputs)} were received)"
            )

        first_output = response.outputs[0]
        if not has_decoded(first_output) and cls.InputCodec is not None:
            decoded_payload = cls.InputCodec.decode_output(first_output)  # type: ignore
            _save_decoded(first_output, decoded_payload)

        return get_decoded_or_raw(first_output)

    @classmethod
    def encode_request(cls, payload: Any, **kwargs) -> InferenceRequest:
        if cls.InputCodec is None:
            raise NotImplementedError(
                f"No input codec found for {type(cls)} request codec"
            )

        inp = cls.InputCodec.encode_input(f"{DefaultInputPrefix}1", payload, **kwargs)
        return InferenceRequest(
            inputs=[inp], parameters=Parameters(content_type=cls.ContentType)
        )

    @classmethod
    def decode_request(cls, request: InferenceRequest) -> Any:
        if len(request.inputs) != 1:
            raise CodecError(
                f"The '{cls.ContentType}' codec only supports a single input tensor "
                f"({len(request.inputs)} were received)"
            )

        first_input = request.inputs[0]
        if not has_decoded(first_input) and cls.InputCodec is not None:
            decoded_payload = cls.InputCodec.decode_input(first_input)  # type: ignore
            _save_decoded(first_input, decoded_payload)

        return get_decoded_or_raw(first_input)
