from collections.abc import Callable
from typing import Literal

from fastapi import status
from fastapi.routing import APIRoute
from numpy import ndarray
from starlette.types import Scope

from pydantic import TypeAdapter

from ..codecs import json as _json_codec
from ..codecs.json import _coerce_numpy_scalars, json_mode_convert
from ..handlers.custom import CustomHandler
from ..types import InferenceResponse, Parameters, ResponseOutput, TensorData
from ..types import tensordata

# Serialize through the DECLARED schema: a custom runtime returning an
# InferenceResponse subclass emits only the declared fields on the wire.
response_adapter: TypeAdapter[InferenceResponse] = TypeAdapter(InferenceResponse)

# Transport-owned headers the model-supplied set must not override.
_TRANSPORT_OWNED_HEADERS = frozenset(
    {"content-type", "content-length", "inference-header-content-length"}
)


def filter_transport_headers(headers: dict[str, str]) -> dict[str, str]:
    """Drop the transport-owned headers: the transport recomputes
    them from the rendered body, so model-supplied values must not
    override them. Shared by all JSON-rendering paths (endpoint,
    worker, binary fallback)."""
    return {
        k: v
        for k, v in headers.items()
        if str(k).lower() not in _TRANSPORT_OWNED_HEADERS
    }


# Parameters take the same declared-schema route: subclass-only fields
# never reach the client; nested models in the extras keep their
# serializer configurations.
_PARAMETERS_ADAPTER: TypeAdapter[Parameters] = TypeAdapter(Parameters)


def _is_plain_wire_params(params: Parameters) -> bool:
    """True when the parameters render through the fast path
    byte-for-byte: the canonical shapes every serving path produces —
    ``Parameters(content_type=...)`` for outputs, the cleared-headers
    shape for responses. Anything richer (extras, subclass fields,
    live headers, non-str content types, other declared fields)
    declines to the full declared-schema conversion, which preserves
    nested serializers.
    """
    if type(params) is not Parameters:
        return False
    if getattr(params, "__pydantic_extra__", None):
        return False
    if not set(params.model_fields_set) <= {"content_type", "headers"}:
        return False
    if params.headers is not None:
        return False
    content_type = params.content_type
    if content_type is not None and type(content_type) is not str:
        return False
    return True


def _plain_params_dict(params: Parameters) -> dict:
    # {} when content_type is cleared/unset (byte-identical to the full
    # path's exclude_unset+exclude_none render); an attribute-assigned
    # content_type (not in model_fields_set) is omitted.
    if params.content_type is None or "content_type" not in params.model_fields_set:
        return {}
    return {"content_type": params.content_type}


# Sentinel: a `data` field the model never set (model_construct bypasses
# the required-field check) stays OMITTED on the wire.
_OMIT = object()


# Types whose pydantic JSON-mode conversion is the identity. NOT
# subclasses: numpy scalars (np.float32 subclasses float) and Decimal
# keep journeying through json_mode_convert, whose conversion they
# semantically need.
_PLAIN_WIRE_SCALARS = (int, float, str, bool)


def _plain_wire_root(root):
    """The plain-path data for a root, or None to decline the output."""
    if type(root) is ndarray and tensordata.is_native_eligible(root):
        # Same shared call the full path makes: the two cannot diverge.
        return tensordata.prepare_native_render(root)
    if isinstance(root, (list, tuple)):
        # Plain-scalar element lists render identically through either
        # path. Anything else — bytes elements, nested models, exotic
        # values — declines: the full path's declared-schema machinery
        # owns the canonical fallback and error surface for those
        # payload classes (the list probe must never substitute its own).
        if root and not all(
            type(element) in _PLAIN_WIRE_SCALARS or element is None for element in root
        ):
            return None
        # Verified-exact scalars: pydantic's JSON-mode conversion is the
        # identity for these types, so the adapter walk is redundant here —
        # the same bytes render straight through orjson. json_mode_convert
        # stays the conversion for every unverified shape (the full path and
        # the exotic classes below).
        if type(root) is list:
            return root
        return list(root)
    return None


def _plain_wire_output(output: ResponseOutput) -> dict | None:
    output_type = type(output)
    if output_type is not ResponseOutput or "data" not in output.model_fields_set:
        if output_type is not ResponseOutput:
            return None
        data = _OMIT
    else:
        if type(output.data) is not TensorData:
            return None
        data = _plain_wire_root(output.data.root)
        if data is None:
            return None
    params = output.parameters
    if params is not None and not _is_plain_wire_params(params):
        return None
    wire_output: dict = {}
    output_fields_set = output.model_fields_set
    for field_name in output_type.model_fields:
        if field_name not in output_fields_set:
            continue
        if field_name == "name":
            if output.name is None:
                # exclude_none: the full path omits a set-to-None name.
                continue
            if type(output.name) is not str:
                # Non-canonical metadata (datetime, Decimal, etc.):
                # orjson renders it differently from the declared
                # schema's JSON-mode conversion — decline the whole
                # output so the full renderer owns the conversion.
                return None
            wire_output["name"] = output.name
        elif field_name == "shape":
            if output.shape is not None:
                if not isinstance(output.shape, list) or not all(
                    type(elem) is int for elem in output.shape
                ):
                    # Non-canonical metadata (datetime in a shape element,
                    # etc.): orjson renders it differently from the
                    # declared schema's JSON-mode conversion — decline.
                    return None
                wire_output["shape"] = output.shape
        elif field_name == "datatype":
            if output.datatype is not None:
                if not isinstance(output.datatype, str):
                    # Non-canonical metadata (datetime, etc.): the same
                    # +00:00 / Z divergence as name above.
                    return None
                wire_output["datatype"] = output.datatype
        elif field_name == "parameters":
            if params is not None:
                # Shared render: an eligible params object may be the empty
                # shape (content_type unset) — the wire then carries the
                # empty object, never a null content_type.
                wire_output["parameters"] = _plain_params_dict(params)
        elif field_name == "data":
            if data is not _OMIT:
                wire_output["data"] = data
        else:
            # Unknown field (subclass-declared or future schema): the
            # full renderer owns anything outside the handled set.
            return None
    return wire_output


def _try_plain_wire(response: InferenceResponse) -> dict | None:
    """Build the wire dict directly for the plain response shape — no
    per-request skeleton adapter dump. Eligibility is EXACT and declines
    everything unusual: response/output subclasses, rich parameters,
    exotic roots, unset or non-scalar data, fields outside the handled
    set. Key ORDER follows the model's declared field order (the adapter
    dump's own emission order); exclusion flags follow exclude_unset +
    exclude_none: bypass construction (model_construct,
    object.__setattr__, model_copy) leaves a field outside
    model_fields_set, and the full path's exclude_unset omits it — the
    plain path must match. Byte-identity for the eligible subset is
    pinned by the wire-identity fixtures.
    """
    try:
        response_type = type(response)
        if response_type is not InferenceResponse:
            return None
        fields_set = response.model_fields_set
        params = response.parameters
        if params is not None and not _is_plain_wire_params(params):
            return None
        # Bypass-constructed metadata (model_copy update, model_construct,
        # object.__setattr__) can carry exotic types the orjson encoder
        # cannot serialize — a Decimal model_version that the declared
        # schema's JSON mode renders as a string. Exactly str is safe.
        if response.id is not None and type(response.id) is not str:
            return None
        if response.model_name is not None and type(response.model_name) is not str:
            return None
        if (
            response.model_version is not None
            and type(response.model_version) is not str
        ):
            return None
        params_wire = _plain_params_dict(params) if params is not None else None
        wire: dict = {}
        for field_name in response_type.model_fields:
            if field_name == "id":
                if "id" in fields_set and response.id is not None:
                    wire["id"] = response.id
            elif field_name == "model_name":
                if "model_name" not in fields_set or response.model_name is None:
                    return None
                wire["model_name"] = response.model_name
            elif field_name == "model_version":
                if "model_version" in fields_set and response.model_version is not None:
                    wire["model_version"] = response.model_version
            elif field_name == "parameters":
                if "parameters" in fields_set and params_wire is not None:
                    wire["parameters"] = params_wire
            elif field_name == "outputs":
                # `and`, not `or`: unset OR set-to-None both omit the key
                # under the full path's exclude_unset + exclude_none.
                if "outputs" in fields_set and response.outputs is not None:
                    outputs_wire = []
                    for output in response.outputs or []:
                        wire_output = _plain_wire_output(output)
                        if wire_output is None:
                            return None
                        outputs_wire.append(wire_output)
                    wire["outputs"] = outputs_wire
            else:
                # Unknown field (subclass-declared or future schema):
                # the full renderer owns anything outside the handled set.
                return None
        return wire
    except Exception:
        # Any structural surprise in the probe — a half-constructed
        # model_construct response with missing attributes, a converter
        # raising mid-build — declines to the full path, which owns the
        # fallback semantics for every payload class. The probe must
        # never become the failure surface: worst case is a slower,
        # byte-identical render.
        return None


def encode_inference_response_bytes(response: InferenceResponse) -> bytes:
    """Render an inference response to JSON bytes (the REST wire)."""
    plain = _try_plain_wire(response)
    if plain is not None:
        try:
            return _json_codec.encode_to_json_bytes(plain, native_numpy=True)
        except Exception:
            # A probe-admitted shape the orjson encoder cannot serialize
            # (e.g. a bypass-constructed metadata value of an exotic type)
            # must not surface as a 500 — the declared-schema renderer
            # owns the conversion for every payload class.
            pass
    return _encode_full_wire_bytes(response)


def _dump_skeleton(
    response: InferenceResponse, mode: Literal["json", "python"]
) -> dict:
    """Skeleton dump: the outputs' tensor data is excluded (the data gets
    exactly ONE pass below, not a pydantic walk plus a pass)."""
    return response_adapter.dump_python(
        response,
        mode=mode,
        by_alias=True,
        exclude_unset=True,
        exclude_none=True,
        exclude={"outputs": {"__all__": {"data"}}},
    )


def _convert_parameters(params: Parameters | None) -> dict | None:
    """Convert an ORIGINAL parameters object to its wire dict (piecewise
    JSON mode — for when the whole-tree JSON-mode walk failed)."""
    if params is None:
        return None
    # A copy: the caller's model keeps its original numpy metadata.
    params = params.model_copy()
    extras = params.model_extra or {}
    if extras:
        coerced = _coerce_numpy_scalars(dict(extras))
        for k, v in coerced.items():
            setattr(params, k, v)
    # The DECLARED schema governs the wire: subclass fields never reach
    # the client; nested models keep their serializers. Failure propagates.
    return _PARAMETERS_ADAPTER.dump_python(
        params,
        mode="json",
        by_alias=True,
        exclude_unset=True,
        exclude_none=True,
    )


def _encode_full_wire_bytes(response: InferenceResponse) -> bytes:
    """Full declared-schema fallback render (see
    encode_inference_response_bytes — used when the plain-path probe
    declines or its encode fails). Builds a python-mode skeleton whose
    ndarray roots flow to orjson's OPT_SERIALIZE_NUMPY while the
    METADATA keeps the declared schema's JSON-mode scalar conversion
    (Decimal -> str, timedelta -> ISO) — one serializer for the
    frontend endpoint AND the worker, identical bytes. orjson renders
    some types DIFFERENTLY from the schema's JSON mode (a UTC datetime
    becomes +00:00 instead of Z); the data routing below respects that.
    Escalation: JSON-mode skeleton → python-mode skeleton with piecewise
    parameter conversion (a loose numpy scalar aborts the JSON-mode
    walk) → the schema's full JSON-mode conversion for the WHOLE
    render.
    """

    try:
        try:
            # JSON mode preserves nested models' serializer configs
            # (ser_json_timedelta="float") through the model boundary.
            dumped = _dump_skeleton(response, "json")
            outputs = dumped.get("outputs") or []
        except Exception:
            # A loose numpy scalar aborts the JSON-mode walk: python-mode
            # skeleton + piecewise parameter conversion.
            dumped = _dump_skeleton(response, "python")
            outputs = dumped.get("outputs") or []

            # ORIGINAL parameters objects, not the python-mode dump
            # (which strips nested model boundaries).
            converted = _convert_parameters(response.parameters)
            if converted is not None:
                dumped["parameters"] = converted
            for output, output_model in zip(outputs, response.outputs or []):
                converted = _convert_parameters(output_model.parameters)
                if converted is not None:
                    output["parameters"] = converted
        for output, output_model in zip(outputs, response.outputs or []):
            # An unset data field stays OMITTED (exclude_unset parity).
            if "data" not in output_model.model_fields_set:
                continue
            root = output_model.data.root
            if type(output_model.data) is not TensorData:
                # A TensorData SUBCLASS's own serializer can substitute a
                # different buffer or shape — route through the declared
                # JSON-mode adapter.
                output["data"] = TypeAdapter(TensorData).dump_python(
                    output_model.data,
                    mode="json",
                    by_alias=True,
                    exclude_unset=True,
                    exclude_none=True,
                )
            elif tensordata.is_native_eligible(root):
                # Direct call to the shared buffer preparation — cheaper
                # than the pydantic wrap-serializer, same implementation.
                output["data"] = tensordata.prepare_native_render(root)
            elif isinstance(root, ndarray):
                # Non-eligible ndarray roots (FP16, complex, object,
                # datetime, masked): the ORIGINAL TensorData in JSON mode
                # with the wire flags — the only materialisation.
                output["data"] = output_model.data.model_dump(
                    mode="json",
                    by_alias=True,
                    exclude_unset=True,
                    exclude_none=True,
                )
            else:
                # Every non-ndarray root takes the same single adapter
                # walk; json_mode_convert fails closed to the fallback.
                output["data"] = json_mode_convert(root)
        return _json_codec.encode_to_json_bytes(dumped, native_numpy=True)
    except Exception:
        # The schema's full JSON-mode conversion (same bytes, tolist'd
        # data) is the fallback for the WHOLE render.
        return _json_codec.encode_to_json_bytes(
            response_adapter.dump_python(
                response,
                mode="json",
                by_alias=True,
                exclude_unset=True,
                exclude_none=True,
            )
        )


def to_status_code(flag: bool, error_code: int = status.HTTP_400_BAD_REQUEST) -> int:
    """
    Convert a boolean flag into a HTTP status code.
    """
    if flag:
        return status.HTTP_200_OK

    return error_code


def matches(
    route: APIRoute, custom_handler: CustomHandler, handler_method: Callable
) -> bool:
    if route.endpoint != handler_method:
        return False

    scope = to_scope(custom_handler)
    match, _ = route.matches(scope)
    if match == match.NONE:
        return False

    return True


def to_scope(custom_handler: CustomHandler) -> Scope:
    return {
        "type": "http",
        "method": custom_handler.rest_method,
        "path": custom_handler.rest_path,
    }
