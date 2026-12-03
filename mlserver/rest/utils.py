from collections.abc import Callable

from fastapi import status
from fastapi.routing import APIRoute
from numpy import ndarray
from starlette.types import Scope

from pydantic import TypeAdapter

from ..codecs.json import json_mode_convert
from ..handlers.custom import CustomHandler
from ..types import InferenceResponse, Parameters, TensorData

# Serialize through the DECLARED schema: a custom runtime returning
# an InferenceResponse subclass emits only the declared fields on the
# wire (the response_model validation path dropped subclass-only
# fields the same way).
_RESPONSE_ADAPTER: TypeAdapter[InferenceResponse] = TypeAdapter(InferenceResponse)

# Metadata takes the same declared-schema route: a Parameters subclass
# instance dumps through the base schema (subclass-only fields never
# reach the client), while nested models in the extras keep their own
# serializer configurations and serialization aliases.
_PARAMETERS_ADAPTER: TypeAdapter[Parameters] = TypeAdapter(Parameters)


def encode_inference_response_bytes(response: InferenceResponse) -> bytes:
    """Render an inference response to JSON bytes (the REST wire)."""
    # Python-mode dump: ndarray roots flow to orjson's
    # OPT_SERIALIZE_NUMPY (the compact-floats opt-in applies); the
    # METADATA (parameters) keeps the JSON-mode scalar conversion
    # (Decimal -> str, timedelta -> ISO duration) the
    # response-model path performed. Used by BOTH the frontend
    # endpoint and the worker's JSON rendering — one serializer,
    # identical bytes.
    # Late-bound: tests patch the codec module's encoder in place
    # to observe the serving path's inputs.
    from ..codecs.json import encode_to_json_bytes

    try:
        # Skeleton dump: the outputs' tensor data is excluded — pydantic's
        # walk over a list root is pure identity for plain scalars, and
        # the data needs exactly ONE pass (below), not a walk plus a
        # pass. Each root then re-attaches as the LAST key of its output
        # (the schema's declaration order): ndarray roots go through the
        # TensorData serializer (the native buffer path, identical to the
        # full dump's treatment); every other root takes the schema's
        # JSON-mode conversion — orjson renders some
        # natively-serialisable types DIFFERENTLY than the schema's JSON
        # mode (a UTC datetime becomes +00:00 instead of Z) with no
        # exception to trip the fallback below.
        try:
            # JSON-mode skeleton: preserves serializers configured on
            # nested models in the parameters (e.g.
            # ser_json_timedelta="float"), which the response-model
            # path also honoured — a python-mode skeleton would strip
            # the model boundary and lose the configuration.
            dumped = _RESPONSE_ADAPTER.dump_python(
                response,
                mode="json",
                by_alias=True,
                exclude_unset=True,
                exclude_none=True,
                exclude={"outputs": {"__all__": {"data"}}},
            )
            outputs = dumped.get("outputs") or []
        except Exception:
            # Values pydantic's JSON-mode walk cannot convert (a loose
            # numpy scalar aborts the whole tree): build the skeleton in
            # python mode and convert the metadata piecewise (the
            # coercion path handles them).
            dumped = _RESPONSE_ADAPTER.dump_python(
                response,
                by_alias=True,
                exclude_unset=True,
                exclude_none=True,
                exclude={"outputs": {"__all__": {"data"}}},
            )
            outputs = dumped.get("outputs") or []
            # Use the ORIGINAL parameters objects (not the python-mode
            # dump, which strips nested model boundaries and their
            # serializer configurations). Coerce loose numpy scalars
            # from the model's extra fields first (nested pydantic
            # models survive the coercion), then serialize with the
            # model's own JSON-mode conversion (which respects
            # configured serializers like ser_json_timedelta).
            from ..codecs.json import _coerce_numpy_scalars

            def _convert_parameters(params):
                if params is None:
                    return None
                # A copy: the caller's model keeps its original numpy
                # metadata even when a later stage fails — the coercion
                # must not leak into the response object.
                params = params.model_copy()
                extras = getattr(params, "__pydantic_extra__", {}) or {}
                if extras:
                    coerced = _coerce_numpy_scalars(dict(extras))
                    for k, v in coerced.items():
                        params.__pydantic_extra__[k] = v
                # The DECLARED schema governs the wire (matching the
                # pre-change worker's adapter dump): a Parameters
                # subclass's own fields never reach the client, while
                # nested models in the extras keep their serializer
                # configurations and serialization aliases. A failure
                # propagates to the full-schema fallback below rather
                # than serving metadata that skipped JSON-mode
                # serializers.
                return _PARAMETERS_ADAPTER.dump_python(
                    params,
                    mode="json",
                    by_alias=True,
                    exclude_unset=True,
                    exclude_none=True,
                )

            converted = _convert_parameters(response.parameters)
            if converted is not None:
                dumped["parameters"] = converted
            for output, output_model in zip(outputs, response.outputs or []):
                converted = _convert_parameters(output_model.parameters)
                if converted is not None:
                    output["parameters"] = converted
        for output, output_model in zip(outputs, response.outputs or []):
            root = output_model.data.root
            if isinstance(root, ndarray) and TensorData._native_render_eligible(root):
                # Eligible for the native buffer render: one dump
                # returns the ndarray straight to orjson's
                # OPT_SERIALIZE_NUMPY. The internal-render context
                # keeps a read-only batch-split view zero-copy
                # (public dumps get a copy).
                output["data"] = output_model.data.model_dump(
                    exclude_unset=True,
                    context={"_mlserver_internal_render": True},
                )
            elif isinstance(root, ndarray):
                # NOT native-eligible (FP16, complex, object, datetime
                # or masked roots serialize to a list whose exotic
                # elements need the JSON-mode conversion — orjson
                # renders a UTC datetime as +00:00 where the schema's
                # JSON mode renders Z): serialize from the ORIGINAL
                # TensorData in JSON mode with the wire flags — model
                # serializers run, aliases and exclusion flags apply,
                # and a genuine failure propagates to the full-schema
                # fallback. The eligibility check above means this is
                # the ONLY materialisation — the discarded python-mode
                # probe it replaces built a second, unused list.
                output["data"] = output_model.data.model_dump(
                    mode="json",
                    by_alias=True,
                    exclude_unset=True,
                    exclude_none=True,
                )
            else:
                # Every non-ndarray root — a bare pydantic model, a
                # list containing models, or a plain scalar list —
                # takes the SAME single adapter walk (json_mode_convert
                # passes by_alias/exclude_unset/exclude_none through to
                # nested models; verified identical to per-element
                # model_dump). A per-element hasattr pre-scan would add
                # O(N) Python cost on the plain-list happy path — the
                # exact render path this change exists to speed up.
                # json_mode_convert fails closed: a value it cannot
                # convert propagates to the full-schema fallback.
                output["data"] = json_mode_convert(root)
        return encode_to_json_bytes(dumped)
    except Exception:
        # Not eligible for native tensor encoding — or the construction
        # above raised (a conversion of an exotic root): the schema's
        # full JSON-mode conversion (the adapter the response-model path
        # used — same bytes, tolist'd data) is the fallback for the
        # WHOLE render, never just the final encode.
        return encode_to_json_bytes(
            _RESPONSE_ADAPTER.dump_python(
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
