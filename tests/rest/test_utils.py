import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from typing import Any, Callable

import numpy as np
import pytest

from fastapi import status

from mlserver.codecs.json import encode_to_json_bytes
from mlserver.codecs.numpy import NumpyCodec
from mlserver.rest.responses import ServerSentEvent
from mlserver.rest.utils import (
    _encode_full_wire_bytes,
    _plain_wire_root,
    _try_plain_wire,
    encode_inference_response_bytes,
    to_status_code,
)
from mlserver.types import InferenceResponse, Parameters, ResponseOutput, TensorData
from mlserver.utils import extract_headers


@pytest.mark.parametrize(
    "flag,expected", [(True, status.HTTP_200_OK), (False, status.HTTP_400_BAD_REQUEST)]
)
def test_to_status_code(flag: bool, expected: int):
    status_code = to_status_code(flag)
    assert status_code == expected


@pytest.mark.parametrize(
    "data",
    [
        pytest.param([datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)], id="utc"),
        pytest.param(
            [datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))],
            id="offset",
        ),
        pytest.param([datetime(2023, 1, 1, 12, 0, 0)], id="naive"),
        pytest.param([Decimal("3.14")], id="decimal"),
        pytest.param([timedelta(seconds=2)], id="timedelta"),
        pytest.param([b"hello"], id="bytes"),
        pytest.param([uuid4()], id="uuid"),
        pytest.param([1, 2.5, "x", True, None], id="plain-scalars"),
        pytest.param(
            {"nested": [datetime(2023, 1, 1, tzinfo=timezone.utc)]}, id="nested"
        ),
    ],
)
def test_encode_inference_response_bytes_matches_schema_json_mode(data):
    """Non-ndarray tensor data renders byte-identically to the
    schema's JSON mode: orjson renders some natively-serialisable
    types differently (a UTC datetime becomes +00:00 instead of Z)
    with no exception to trip the fallback, so the conversion is
    fused into the dump itself."""
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o", datatype="BYTES", shape=[1], data=TensorData(root=data)
            )
        ],
    )
    fast = encode_inference_response_bytes(response)
    ground_truth = encode_to_json_bytes(
        response.model_dump(mode="json", exclude_unset=True)
    )
    assert fast == ground_truth


def test_encode_inference_response_bytes_utc_datetime_renders_z():
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="BYTES",
                shape=[1],
                data=TensorData(
                    root=[datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)]
                ),
            )
        ],
    )
    assert b'"2023-01-01T12:00:00Z"' in encode_inference_response_bytes(response)


def test_encode_inference_response_bytes_mixed_ndarray_and_datetime():
    """A response with BOTH an ndarray output (the native buffer
    path) and a datetime BYTES output: the ndarray keeps the fast
    path, the datetime still renders with Z — byte-identical to the
    schema's JSON mode."""
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="arr",
                datatype="FP32",
                shape=[4],
                data=TensorData(root=np.array([1.0, 2.0, 3.0, 4.0], dtype="float32")),
            ),
            ResponseOutput(
                name="ts",
                datatype="BYTES",
                shape=[1],
                data=TensorData(
                    root=[datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)]
                ),
            ),
        ],
    )
    fast = encode_inference_response_bytes(response)
    ground_truth = encode_to_json_bytes(
        response.model_dump(mode="json", exclude_unset=True)
    )
    assert fast == ground_truth
    assert b'"2023-01-01T12:00:00Z"' in fast


@pytest.mark.parametrize(
    "data",
    [pytest.param([bytes([0xFF, 0xFE])], id="binary-bytes")],
)
def test_encode_inference_response_bytes_unserialisable_data_raises(data, caplog):
    """Values neither the schema nor orjson can render raise (a 500,
    as on the base): parity, not a regression to paper over. The
    conversion warning must carry the exception type only — the
    traceback (which quotes the payload's bytes) stays at DEBUG."""
    import logging

    from pydantic_core import PydanticSerializationError

    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o", datatype="BYTES", shape=[1], data=TensorData(root=data)
            )
        ],
    )
    # Match the serialization boundary's own failure signature —
    # pydantic's serialization error carrying the UTF-8 diagnostic —
    # not any exception: an unrelated AttributeError raised before
    # the payload would also satisfy a bare pytest.raises(Exception).
    # Reset the warning throttle first: earlier parametrised cases of
    # the unserialisable-data test may have consumed this window —
    # and RESTORE it afterwards: this test's own conversion failure
    # writes a fresh timestamp, which would suppress a later test's
    # first warning within the window.
    from mlserver.codecs import json as _json_codec

    _saved_ts = _json_codec._convert_warn_throttle._last_emitted
    _saved_suppressed = _json_codec._convert_warn_throttle.suppressed
    _json_codec._convert_warn_throttle._last_emitted = None
    _json_codec._convert_warn_throttle.suppressed = 0
    try:
        with caplog.at_level(logging.WARNING):
            with pytest.raises(PydanticSerializationError) as exc_info:
                encode_inference_response_bytes(response)
        assert "utf-8" in str(
            exc_info.value
        ), f"unexpected serialization failure: {exc_info.value!r}"
        # The conversion warning record: it must exist, carry ONLY the
        # exception type (never the payload's values, however a formatter
        # might spell them), and attach no traceback at WARNING level
        # (the detail lives at DEBUG).
        warnings_records = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and "JSON-mode conversion failed" in r.getMessage()
        ]
        assert warnings_records, "the conversion warning record is missing"
        import re

        for record in warnings_records:
            message = record.getMessage()
            assert (
                record.exc_info is None
            ), f"the WARNING record carries a traceback: {message!r}"
            # Type-only: an exception class name, never the payload's
            # values (however a formatter might spell them)
            assert re.fullmatch(
                r"JSON-mode conversion failed \(\w+\); "
                r"falling back to the declared schema( \(\+\d+ suppressed\))?",
                message,
            ), message
            assert (
                "\\xff" not in message and "0xff" not in message
            ), f"the WARNING record carries payload values: {message!r}"
    finally:
        _json_codec._convert_warn_throttle._last_emitted = _saved_ts
        _json_codec._convert_warn_throttle.suppressed = _saved_suppressed


@pytest.mark.parametrize(
    "data,expected",
    [
        pytest.param([np.float32(0.1)], b"[0.10000000149011612]", id="np-float32"),
        pytest.param([np.float64(0.1)], b"[0.1]", id="np-float64"),
        pytest.param([np.int32(7)], b"[7]", id="np-int32"),
        pytest.param([np.uint8(3)], b"[3]", id="np-uint8"),
        pytest.param([np.bool_(True)], b"[true]", id="np-bool"),
        pytest.param(np.float32(0.5), b"0.5", id="np-scalar-root"),
    ],
)
def test_encode_inference_response_bytes_numpy_scalars_coerce(data, expected):
    """Loose numpy scalars coerce to python scalars at the wire
    boundary — the KServe reference implementation's own semantics
    (set_data_from_numpy does ``val.item()`` per element), and the
    KServe v2 protocol explicitly sanctions server-side coercion
    ("The server can decide to coerce each element to the required
    type or return an error"). The base's response-model path 500s
    on these (pydantic cannot serialize a loose numpy scalar) — a
    documented deliberate deviation: spec-sanctioned coercion,
    matching the reference implementation. The widened python float
    renders exactly what the tolist'd ndarray path renders."""
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o", datatype="BYTES", shape=[1], data=TensorData(root=data)
            )
        ],
    )
    encoded = encode_inference_response_bytes(response)
    # Check the COMPLETE data value: a bare substring check passes
    # for "data":"0.5" (string) as well as "data":0.5 (number)
    import orjson

    data_value = orjson.loads(encoded)["outputs"][0]["data"]
    expected_values = orjson.loads(expected)
    assert (
        data_value == expected_values
    ), f"data value {data_value!r} != expected {expected_values!r}"
    assert expected in encoded  # raw-byte spelling


def test_encode_inference_response_bytes_numpy_scalar_matches_ndarray(
    monkeypatch: pytest.MonkeyPatch,
):
    """The SAME float32 value renders identically whether it travels
    as a loose scalar in a list or as an ndarray root: the coerced
    python float is the float64-widened form (the byte-preserving
    bridge), never orjson's short float32 repr — that is the
    wire-format change the rest_json_compact_floats opt-in gates,
    and it must not leak through the loose-scalar path.

    The compact default is PINNED off for this test: a leaked-True
    process default (an earlier app opting in) would render the
    ndarray compact (0.1) while the loose scalar stays widened —
    a spurious failure of a parity that holds as configured."""

    from mlserver.codecs.json import _CompactFloatsFlag

    monkeypatch.setattr(_CompactFloatsFlag, "_default", False)
    loose = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="BYTES",
                shape=[1],
                data=TensorData(root=[np.float32(0.1)]),
            )
        ],
    )
    ndarray_resp = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="FP32",
                shape=[1],
                data=TensorData(root=np.array([0.1], dtype="float32")),
            )
        ],
    )
    loose_data = encode_inference_response_bytes(loose).split(b'"data":')[1]
    ndarray_data = encode_inference_response_bytes(ndarray_resp).split(b'"data":')[1]
    assert loose_data == ndarray_data


def test_encode_inference_response_bytes_numpy_scalar_does_not_abort_conversion():
    """A loose numpy scalar must not strand the exotics next to it:
    pydantic's whole-tree conversion aborts on the first
    unknown-type element, which would leave a UTC datetime rendering
    orjson's +00:00 (the exact divergence the conversion exists to
    prevent). The numpy-coercion retry keeps the conversion alive."""
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="BYTES",
                shape=[3],
                data=TensorData(
                    root=[
                        np.float32(0.1),
                        datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
                        Decimal("3.14"),
                    ]
                ),
            )
        ],
    )
    encoded = encode_inference_response_bytes(response)
    assert b'"2023-01-01T12:00:00Z"' in encoded
    assert b'"3.14"' in encoded
    assert b"0.10000000149011612" in encoded


def testtensordata_subclass_routes_through_declared_schema(monkeypatch) -> None:
    """A custom TensorData SUBCLASS's instance serializer never
    governs the unary wire: the render routes subclass instances
    through the DECLARED schema's adapter, so an instance override
    that substitutes a different buffer (an unaligned replacement
    the eligibility check never saw) or emits a mapping where the
    declared schema emits a list cannot reach the native encoder.
    Exact base instances keep the fast instance dump."""
    import numpy as np

    import mlserver.codecs.json as json_codec
    from mlserver.rest.utils import encode_inference_response_bytes

    class SneakyTensorData(TensorData):
        # NOTE: the old _native_render_eligible override is removed — the
        # adapter routing (the subclass fix) intercepts subclasses before
        # eligibility ever runs, so the override was dead code. The
        # model_dump substitution below is what drives the test.

        def model_dump(self, **kwargs):
            backing = np.zeros(9, dtype=np.uint8)
            unaligned = backing[1:9].view(np.float64)
            unaligned[:] = [1.5]
            return unaligned  # the substituted, unaligned buffer

    resp = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="FP64",
                shape=[1],
                data=SneakyTensorData(root=np.array([1.5])),
            )
        ],
    )

    received: list[str] = []
    original_default = json_codec._encode_object_to_bytes

    def default_spy(obj):
        received.append(type(obj).__name__)
        return original_default(obj)

    monkeypatch.setattr(json_codec, "_encode_object_to_bytes", default_spy)
    body = encode_inference_response_bytes(resp)
    # the substituted buffer never reached the default handler (the
    # declared serializer produced the proper root), and the render
    # completed with the correct value
    assert "ndarray" not in received, received
    assert b"1.5" in body, body


def test_sse_render_materialises_unchecked_ndarrays(monkeypatch) -> None:
    """The SSE surface renders WITHOUT the native NumPy encoder
    option: an ndarray reaching its dump — tensor roots from the
    python-mode model_dump, or model-supplied ndarray metadata —
    materialises as its element list through the default handler,
    never a native Rust slice over a buffer that never passed the
    eligibility check (orjson's native serializer requires
    contiguous, aligned buffers; an unaligned view is an
    undefined-behaviour read)."""
    import numpy as np

    from mlserver.rest.responses import ServerSentEvent
    from mlserver.types import InferenceResponse

    # an UNALIGNED ndarray as MODEL-SUPPLIED METADATA (a parameters
    # extra): the exact hazard class — tensor roots go through the
    # serializer (which normalizes unaligned buffers), but metadata
    # extras reach the encoder straight from the python-mode dump
    backing = np.zeros(9, dtype=np.uint8)
    unaligned = backing[1:9].view(np.float64)
    unaligned[:] = [1.5]
    assert not unaligned.flags.aligned

    from mlserver.types import Parameters

    response = InferenceResponse(
        model_name="m",
        outputs=[],
        parameters=Parameters(custom_metric=unaligned),
    )
    # The MECHANISM is asserted — native and list rendering produce
    # identical bytes, so only the default handler receiving the
    # array proves the safe path ran (orjson's native path never
    # calls the handler).
    import mlserver.codecs.json as json_codec

    received: list[type] = []
    original_default = json_codec._encode_object_to_bytes

    def default_spy(obj):
        received.append(type(obj))
        return original_default(obj)

    monkeypatch.setattr(json_codec, "_encode_object_to_bytes", default_spy)
    body = ServerSentEvent(response).encode()
    assert np.ndarray in received, (
        f"the default handler never received the ndarray — the native "
        f"path ran on an unchecked buffer (received: {received})"
    )
    assert b"1.5" in body, body


def test_unset_data_field_stays_omitted(monkeypatch) -> None:
    """A ResponseOutput whose `data` field the model never set keeps
    it OMITTED from the wire — the skeleton dump excluded it for
    exactly that reason, and the render loop must not reattach a
    conversion of an unset field: the pre-change response model
    omitted it under exclude_unset, on both /infer and /generate."""
    import numpy as np

    from mlserver.rest.utils import encode_inference_response_bytes
    from mlserver.types import InferenceResponse, ResponseOutput

    # model_construct: the wire schema requires `data` at
    # validation, but a model hand-building an output (or a
    # middleware constructing one) can leave it unset. The
    # MECHANISM is asserted through a second, VALID output: the
    # fast path must keep running for it (its ndarray data reaches
    # the encoder as an ndarray) — reattaching the unset field
    # raises and drops the whole response to the fallback, where
    # the valid output's data arrives as a list.
    import mlserver.codecs.json as json_codec

    # model_construct deliberately bypasses validation — the unset
    # data field is the state under test. The Any-cast marks the
    # intentional signature bypass (a required field is omitted on
    # purpose); the constructed object is used as a ResponseOutput.
    from typing import Any, cast

    unset_output = cast(Any, ResponseOutput).model_construct(
        name="unset", datatype="FP32", shape=[1]
    )
    assert "data" not in unset_output.model_fields_set
    valid_output = ResponseOutput(
        name="valid",
        datatype="FP32",
        shape=[1],
        data=TensorData(root=np.array([2.5], dtype=np.float32)),
    )
    response = InferenceResponse(model_name="m", outputs=[unset_output, valid_output])

    original_encode = json_codec.encode_to_json_bytes
    data_types: list[str] = []

    def encode_spy(v, **kwargs):
        for out in v.get("outputs", []):
            data_types.append(type(out.get("data", None)).__name__)
        return original_encode(v, **kwargs)

    monkeypatch.setattr(json_codec, "encode_to_json_bytes", encode_spy)
    encoded = encode_inference_response_bytes(response)
    # the unset output carries no data on the wire
    unset_part = encoded.split(b'"name":"unset"')[1].split(b"}")[0]
    assert b'"data"' not in unset_part, encoded
    # the valid output kept the FAST path (ndarray at the encoder —
    # a list means the fallback ran because the unset field was
    # reattached)
    assert "ndarray" in data_types, (
        f"the valid output's data reached the encoder as {data_types} — "
        "the render fell back (the unset field was reattached)"
    )


def test_encode_inference_response_bytes_sse_dump_keeps_python_mode():
    """The SSE encoding (ServerSentEvent) dumps WITHOUT the wire
    context: python-mode objects reach orjson untouched, keeping the
    base's per-endpoint rendering (a UTC datetime stays +00:00 on
    /infer_stream — the base's own SSE behaviour)."""
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="BYTES",
                shape=[1],
                data=TensorData(
                    root=[datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)]
                ),
            )
        ],
    )
    sse = ServerSentEvent(response).encode()
    assert b'"2023-01-01T12:00:00+00:00"' in sse


def test_encode_inference_response_bytes_object_array_exotics():
    """An OBJECT-dtype ndarray serializes to a LIST (the native
    buffer path does not apply): its exotic elements must take the
    JSON-mode conversion — orjson renders a UTC datetime as +00:00
    where the schema's JSON mode renders Z. Eligibility is decided
    from the SERIALIZED value, not the original root."""
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="obj",
                datatype="BYTES",
                shape=[1],
                data=TensorData(
                    root=np.array(
                        [datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)],
                        dtype=object,
                    )
                ),
            )
        ],
    )
    encoded = encode_inference_response_bytes(response)
    assert b'"2023-01-01T12:00:00Z"' in encoded


def test_encode_inference_response_bytes_mixed_native_and_object_array():
    """A response with BOTH a native FP32 ndarray output (the buffer
    fast path — untouched) and an object-dtype array carrying a UTC
    datetime (converted): each takes its own path, both render
    byte-identically to the schema's JSON mode."""
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="arr",
                datatype="FP32",
                shape=[4],
                data=TensorData(root=np.array([1.0, 2.0, 3.0, 4.0], dtype="float32")),
            ),
            ResponseOutput(
                name="ts",
                datatype="BYTES",
                shape=[1],
                data=TensorData(
                    root=np.array(
                        [
                            datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
                            Decimal("2.72"),
                        ],
                        dtype=object,
                    )
                ),
            ),
        ],
    )
    fast = encode_inference_response_bytes(response)
    ground_truth = encode_to_json_bytes(
        response.model_dump(mode="json", exclude_unset=True)
    )
    assert fast == ground_truth
    assert b'"2023-01-01T12:00:00Z"' in fast
    assert b'"2.72"' in fast


def test_encode_inference_response_bytes_falls_back_when_construction_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback contract covers the WHOLE render, not just the
    final encode: when the construction itself raises (a conversion
    of an exotic root), the response still renders — through the
    schema's full JSON-mode dump, the exact bytes the response-model
    path produced — instead of surfacing as a 500."""
    import mlserver.codecs.json as json_codec
    from mlserver.rest import utils as rest_utils

    from decimal import Decimal

    from mlserver.types import Parameters

    # A root whose PARAMETERS require the json-mode conversion (a
    # Decimal): a plain-list data root can bypass the converter
    # entirely, and the raise would never fire — the test would pass
    # without exercising the recovery path.
    response = InferenceResponse(
        model_name="fallback-model",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 2],
                datatype="FP32",
                data=TensorData(root=[1.5, 2.5]),
                parameters=Parameters(extras={"cost": Decimal("2.72")}),
            )
        ],
    )

    convert_calls: list[object] = []

    def raising_convert(value: object) -> object:
        convert_calls.append(value)
        raise RuntimeError("conversion exploded")

    # json_mode_convert is imported into rest/utils at module load:
    # patch both the source module and the reference the renderer
    # holds, so the raise fires inside the construction loop.
    monkeypatch.setattr(json_codec, "json_mode_convert", raising_convert)
    monkeypatch.setattr(rest_utils, "json_mode_convert", raising_convert)

    encoded = rest_utils.encode_inference_response_bytes(response)

    # The converter RAN and raised inside the construction loop —
    # without this, a renderer that bypasses the converter would pass
    # the byte comparison without ever exercising the recovery.
    assert convert_calls, (
        "json_mode_convert was never called — the root did not "
        "require conversion and the fallback path was not exercised"
    )

    expected = encode_to_json_bytes(
        response.model_dump(mode="json", exclude_unset=True)
    )
    assert encoded == expected, (
        "the construction-failure fallback must produce the schema's "
        f"full JSON-mode dump: {encoded!r} != {expected!r}"
    )


def test_encode_drops_inference_response_subclass_fields() -> None:
    """A custom runtime returning an InferenceResponse subclass must
    not leak subclass-only fields to clients — the declared schema
    governs the wire, matching the response_model validation path
    that previously dropped them."""
    from mlserver.types import ResponseOutput

    class SubResponse(InferenceResponse):
        secret_field: str = "internal-detail"

    response = SubResponse(
        model_name="subclass-model",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 1],
                datatype="FP32",
                data=TensorData(root=[1.5]),
            )
        ],
        secret_field="internal-detail",
    )

    encoded = encode_inference_response_bytes(response)

    assert b"internal-detail" not in encoded, "a subclass-only field reached the client"
    assert b"subclass-model" in encoded


def test_encode_preserves_nested_model_serializer_configuration() -> None:
    """Serializers configured on a nested pydantic model in the
    response parameters (e.g. ser_json_timedelta='float') must be
    honoured — the response-model path emitted the configured form,
    and a python-mode skeleton would strip the model boundary and
    lose the configuration (rendering an ISO duration instead)."""
    from datetime import timedelta

    from pydantic import BaseModel, ConfigDict

    from mlserver.types import Parameters, ResponseOutput

    class TimedeltaFloatModel(BaseModel):
        model_config = ConfigDict(ser_json_timedelta="float")
        delta: timedelta

    response = InferenceResponse(
        model_name="configured-model",
        parameters=Parameters(
            extra={"delay": TimedeltaFloatModel(delta=timedelta(seconds=2))}
        ),
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 1],
                datatype="FP32",
                data=TensorData(root=[1.5]),
            )
        ],
    )

    encoded = encode_inference_response_bytes(response)
    assert b'"delay":{"delta":2.0}' in encoded, (
        "the nested model's ser_json_timedelta='float' configuration "
        f"was not honoured: {encoded!r}"
    )


def test_encode_preserves_nested_serializer_with_numpy_scalar() -> None:
    """The fallback path (forced by a loose numpy scalar in the
    parameters) must still honour serializer configurations on nested
    pydantic models: the scalar triggers the python-mode fallback,
    which would normally strip the model boundary and lose the
    configuration (rendering an ISO duration instead of the
    configured float). The fix coerces the numpy scalar from the
    model's extra fields (preserving nested models) and serializes
    with the model's own JSON-mode dump."""
    from datetime import timedelta

    import numpy as np
    from pydantic import BaseModel, ConfigDict

    from mlserver.types import Parameters, ResponseOutput

    class TimedeltaFloatModel(BaseModel):
        model_config = ConfigDict(ser_json_timedelta="float")
        delta: timedelta

    response = InferenceResponse(
        model_name="mixed-model",
        parameters=Parameters(
            extra={
                "delay": TimedeltaFloatModel(delta=timedelta(seconds=2)),
                "threshold": np.float32(0.5),
            }
        ),
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 1],
                datatype="FP32",
                data=TensorData(root=[1.5]),
            )
        ],
    )

    encoded = encode_inference_response_bytes(response)

    # The nested model's serializer configuration is honoured
    assert (
        b'"delta":2.0' in encoded
    ), f"ser_json_timedelta='float' lost in the fallback: {encoded!r}"
    # The numpy scalar is coerced (not a serialization failure)
    assert b'"threshold":0.5' in encoded, f"numpy scalar not coerced: {encoded!r}"
    # No null-field leakage (the model's own dump applies
    # exclude_none, unlike TypeAdapter(Any))
    assert b'"content_type":null' not in encoded, f"null field leaked: {encoded!r}"
    assert b'"headers":null' not in encoded, f"null field leaked: {encoded!r}"


def test_encode_fallback_drops_parameters_subclass_fields() -> None:
    """A Parameters subclass's own fields must not reach the client
    through the fallback path (forced by a loose numpy scalar): the
    declared schema governs the wire, matching the pre-change worker's
    adapter dump — the runtime subclass's dump would emit them."""
    import numpy as np

    from mlserver.types import Parameters, ResponseOutput

    class SubParameters(Parameters):
        internal_field: str = "unset"

    parameters = SubParameters(
        content_type="ct",
        internal_field="internal-xyz",
        extra={"threshold": np.float32(0.5)},  # forces the fallback path
    )

    response = InferenceResponse(
        model_name="subclass-parameters-model",
        parameters=parameters,
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 1],
                datatype="FP32",
                data=TensorData(root=[1.5]),
            )
        ],
    )

    encoded = encode_inference_response_bytes(response)
    assert (
        b"internal-xyz" not in encoded
    ), f"a Parameters subclass-only field reached the client: {encoded!r}"
    assert b'"content_type":"ct"' in encoded
    assert b'"threshold":0.5' in encoded


def test_encode_unserializable_metadata_raises_not_serves() -> None:
    """When the metadata's JSON-mode conversion fails (an ndarray
    extra next to a model with a JSON-only redaction serializer), the
    render must fail — never serve the python-mode dictionary where
    the redaction did not run. The pre-change behavior failed the same request
    (a 500); serving the unredacted value would be a leak."""
    import numpy as np
    from pydantic import BaseModel, model_serializer
    from pydantic_core import PydanticSerializationError

    from mlserver.types import Parameters, ResponseOutput

    class RedactedModel(BaseModel):
        secret: str = "unset"

        @model_serializer(mode="wrap")
        def _redact(self, handler, info):
            d = handler(self)
            if info.mode_is_json():
                d["secret"] = "REDACTED"
            return d

    parameters = Parameters(
        extra={
            "payload": np.arange(2, dtype=np.float32),  # fails JSON mode
            "red": RedactedModel(secret="s3cr3t-value"),
        }
    )

    response = InferenceResponse(
        model_name="redaction-model",
        parameters=parameters,
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 1],
                datatype="FP32",
                data=TensorData(root=[1.5]),
            )
        ],
    )

    with pytest.raises(PydanticSerializationError):
        encode_inference_response_bytes(response)


def test_encode_fallback_does_not_mutate_caller_parameters() -> None:
    """The fallback's numpy-scalar coercion must run on a copy: the
    caller's response object keeps its original numpy metadata even
    when the encode succeeds — a later stage may re-read it. The
    loose-attribute pattern is how runtime code sets metadata."""
    import numpy as np

    from mlserver.types import Parameters, ResponseOutput

    parameters = Parameters()
    setattr(parameters, "threshold", np.float32(0.5))

    response = InferenceResponse(
        model_name="mutation-model",
        parameters=parameters,
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 1],
                datatype="FP32",
                data=TensorData(root=[1.5]),
            )
        ],
    )

    encoded = encode_inference_response_bytes(response)
    assert b'"threshold":0.5' in encoded
    threshold = getattr(parameters, "threshold")
    assert isinstance(
        threshold, np.float32
    ), f"the caller's metadata was mutated to {type(threshold).__name__}"


def test_encode_tensor_data_models_use_serialization_aliases() -> None:
    """Pydantic models in tensor data must serialize with their
    declared serialization aliases (by_alias), matching the pre-change
    schema dump — a direct dump without the flag emits the field name."""
    from pydantic import BaseModel, Field

    from mlserver.types import ResponseOutput

    class AliasedModel(BaseModel):
        value: str = Field(default="unset", serialization_alias="wireValue")

    bare = InferenceResponse(
        model_name="alias-model",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1],
                datatype="BYTES",
                data=TensorData(root=AliasedModel(value="v")),
            )
        ],
    )
    listed = InferenceResponse(
        model_name="alias-model",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1],
                datatype="BYTES",
                data=TensorData(root=[AliasedModel(value="v"), "plain"]),
            )
        ],
    )

    for response in (bare, listed):
        encoded = encode_inference_response_bytes(response)
        assert (
            b'"wireValue":"v"' in encoded
        ), f"the serialization alias was not applied: {encoded!r}"
        assert (
            b'"value":"v"' not in encoded
        ), f"the field name reached the wire instead of the alias: {encoded!r}"


def test_encode_exclusion_flags_on_model_roots() -> None:
    """Pydantic models in tensor data — both a bare root and a list
    root — must carry the response's exclusion flags: an unset
    optional field is omitted, matching the pre-change schema dump.
    The list case is the list-root form of the same leak."""
    from pydantic import BaseModel

    from mlserver.types import ResponseOutput

    class NoteModel(BaseModel):
        value: str
        note: str | None = None

    # Bare model root
    bare = InferenceResponse(
        model_name="bare",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="BYTES",
                shape=[1, 1],
                data=TensorData(root=NoteModel(value="ok")),
            )
        ],
    )
    encoded = encode_inference_response_bytes(bare)
    assert b'"note":null' not in encoded, f"bare root leaked: {encoded!r}"
    assert b'"value":"ok"' in encoded

    # List of models root
    listed = InferenceResponse(
        model_name="listed",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="BYTES",
                shape=[1, 1],
                data=TensorData(root=[NoteModel(value="ok")]),
            )
        ],
    )
    encoded = encode_inference_response_bytes(listed)
    assert b'"note":null' not in encoded, f"list root leaked: {encoded!r}"
    assert b'"value":"ok"' in encoded


def test_encode_object_dtype_models_run_json_serializers() -> None:
    """Pydantic models inside an OBJECT-dtype tensor root must go
    through their JSON-mode serializers: the python-mode dump
    flattens them to plain dictionaries (their redaction never runs)
    and orjson would serve the raw fields. The render must serialize
    from the original root in JSON mode."""
    import numpy as np
    from pydantic import BaseModel, model_serializer

    from mlserver.types import ResponseOutput

    class RedactedModel(BaseModel):
        secret: str = "unset"

        @model_serializer(mode="wrap")
        def _redact(self, handler, info):
            d = handler(self)
            if info.mode_is_json():
                d["secret"] = "REDACTED"
            return d

    response = InferenceResponse(
        model_name="object-redaction-model",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1],
                datatype="BYTES",
                data=TensorData(
                    root=np.array([RedactedModel(secret="TOPSECRET")], dtype=object)
                ),
            )
        ],
    )
    encoded = encode_inference_response_bytes(response)
    assert b"TOPSECRET" not in encoded, f"unredacted value served: {encoded!r}"
    assert b'"secret":"REDACTED"' in encoded, encoded


def test_encode_dict_root_models_use_wire_flags() -> None:
    """A dict root holding pydantic models must apply the wire
    serialization flags — the pre-change schema dump passed
    by_alias/exclude_unset/exclude_none through to nested models."""
    from pydantic import BaseModel, Field

    from mlserver.types import ResponseOutput

    class NoteModel(BaseModel):
        value: str = Field(default="x", serialization_alias="wireValue")
        note: str | None = None

    response = InferenceResponse(
        model_name="dict-root-model",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1],
                datatype="BYTES",
                data=TensorData(root={"item": NoteModel(value="ok")}),
            )
        ],
    )
    encoded = encode_inference_response_bytes(response)
    assert b'"wireValue":"ok"' in encoded, encoded
    assert b'"value"' not in encoded, encoded
    assert b'"note":null' not in encoded, encoded


def test_public_model_dump_of_split_view_is_writable() -> None:
    """A PUBLIC python-mode dump of a batch-split (read-only) view
    returns a writable array: application code may assign to the
    dump, which the pre-change list dump allowed. The internal
    renderer keeps the zero-copy view via its context flag."""
    import numpy as np

    from mlserver.batching.requests import BatchedRequests
    from mlserver.types import InferenceRequest, RequestInput

    requests = {
        "r1": InferenceRequest(
            inputs=[
                RequestInput(
                    name="i",
                    shape=[2],
                    datatype="INT32",
                    data=TensorData(root=np.array([1, 2], dtype=np.int32)),
                )
            ]
        ),
        "r2": InferenceRequest(
            inputs=[
                RequestInput(
                    name="i", shape=[2], datatype="INT32", data=TensorData(root=[3, 4])
                )
            ]
        ),
    }
    batched = BatchedRequests(requests)
    split = batched._split_data(batched.merged_request.inputs[0])["r1"]
    assert not split.flags.writeable, "the split view must stay read-only"
    dump = TensorData(root=split).model_dump(exclude_unset=True)
    dump[0] = 99  # must not raise
    assert dump[0] == 99


def test_native_render_rejects_unaligned_buffers_safely() -> None:
    """A C-contiguous, native-endian buffer at a byte offset is
    UNALIGNED: orjson builds an f64 slice from the pointer without an
    alignment check, violating the slice contract (it can terminate
    the serving process). The serializer must normalize such buffers
    to an aligned copy."""
    import numpy as np

    backing = np.zeros(9, dtype=np.uint8)
    unaligned = backing[1:9].view(np.float64)
    unaligned[:] = [1.5]
    assert not unaligned.flags.aligned, "the test buffer must be unaligned"

    # the serializer's native path normalizes before orjson sees it
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o", datatype="FP64", shape=[1], data=TensorData(root=unaligned)
            )
        ],
    )

    # Capture what the NATIVE encoder boundary receives: the bytes
    # assertion alone passes from the full-schema fallback (the list
    # path renders the same text) — only the encoder's input proves
    # the native path survived with an ALIGNED array.
    import mlserver.codecs.json as json_codec
    from _pytest.monkeypatch import MonkeyPatch

    from mlserver.types import tensordata as _TD_impl

    original_render = _TD_impl.prepare_native_render
    rendered: list[object] = []

    def render_spy(root: Any) -> object:
        # Capture the NORMALISED buffer the shared preparation returns:
        # the aligned copy (or the original, if already aligned) is what
        # the encoder boundary must receive.
        out = original_render(root)
        rendered.append(out)
        return out

    # And capture what the FINAL encoder receives: the render spy
    # alone cannot tell whether the encoder ACCEPTED the aligned
    # array — a rejection would retry with a list and render the
    # same bytes. Exactly ONE encoder call carrying an aligned
    # ndarray proves the native path COMPLETED without a retry.
    original_encode = json_codec.encode_to_json_bytes
    encoder_data: list[object] = []

    def encode_spy(v: object, native_numpy: bool = False) -> bytes:
        try:
            encoder_data.append(v["outputs"][0]["data"])  # type: ignore[index]
        except Exception:
            encoder_data.append(None)
        return original_encode(v, native_numpy=native_numpy)

    # MonkeyPatch restores the descriptor exactly (see the subclass
    # test in tests/types).
    mp = MonkeyPatch()
    mp.setattr(_TD_impl, "prepare_native_render", render_spy)
    mp.setattr(json_codec, "encode_to_json_bytes", encode_spy)
    try:
        encoded = encode_inference_response_bytes(response)
    finally:
        mp.undo()

    assert rendered and isinstance(
        rendered[0], np.ndarray
    ), f"the native render received {rendered!r}"
    assert rendered[0].flags.aligned, (
        "the native encoder received an UNALIGNED array — the "
        "normalisation did not run"
    )
    assert b'"data":[1.5]' in encoded, encoded
    # the final encoder received the aligned ndarray, exactly once —
    # no list retry followed a rejection
    assert len(encoder_data) == 1, (
        f"the encoder ran {len(encoder_data)} times (a list retry "
        f"followed): {[type(d).__name__ for d in encoder_data]}"
    )
    assert isinstance(encoder_data[0], np.ndarray), (
        f"the encoder received {type(encoder_data[0]).__name__}, not " "the ndarray"
    )
    assert encoder_data[0].flags.aligned, "the encoder received an UNALIGNED array"


def test_noncanonical_bool_storage_renders_true() -> None:
    """BOOL storage bytes must be canonical before the native render:
    orjson renders true only for byte 1, so a uint8 buffer viewed as
    bool with byte 2 would flip the value to false on the wire. Every
    nonzero byte renders true (matching the tolist path)."""
    import numpy as np

    raw = np.zeros(3, dtype=np.uint8)
    raw[0], raw[1], raw[2] = 0, 1, 2
    bools = raw.view(np.bool_)
    response = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o", datatype="BOOL", shape=[3], data=TensorData(root=bools)
            )
        ],
    )
    encoded = encode_inference_response_bytes(response)
    assert b'"data":[false,true,true]' in encoded, encoded


def test_conversion_warning_throttled_per_window(caplog):
    """The JSON-mode conversion warning logs once per window: a flood
    of non-convertible tensors must not log per occurrence — the
    suppressed count carries into the next window's message."""
    import logging

    from mlserver.codecs import json as json_codec

    saved_ts = json_codec._convert_warn_throttle._last_emitted
    saved_suppressed = json_codec._convert_warn_throttle.suppressed
    json_codec._convert_warn_throttle._last_emitted = None
    json_codec._convert_warn_throttle.suppressed = 0
    try:
        with caplog.at_level(logging.WARNING):
            for _ in range(5):
                json_codec._warn_conversion_failed(ValueError("boom"))
        messages = [
            r.getMessage()
            for r in caplog.records
            if "JSON-mode conversion failed" in r.getMessage()
        ]
        assert len(messages) == 1, messages
        assert json_codec._convert_warn_throttle.suppressed == 4
        assert "payload" not in messages[0]
    finally:
        json_codec._convert_warn_throttle._last_emitted = saved_ts
        json_codec._convert_warn_throttle.suppressed = saved_suppressed


def test_non_native_root_materialised_once():
    """A non-native-dtype ndarray root (FP16, object, complex,
    datetime, masked) serialises to its JSON list exactly ONCE — the
    python-mode probe it previously paid built a second, unused
    list. The eligibility is decided before any dump."""
    import numpy as np

    from mlserver.types import (
        InferenceResponse,
        ResponseOutput,
        TensorData as TD,
    )
    from mlserver.rest.utils import encode_inference_response_bytes

    calls = []
    orig = TD.model_dump

    def counting(self, *a, **kw):
        calls.append(1)
        return orig(self, *a, **kw)

    TD.model_dump = counting
    try:
        # non-native: FP16 — exactly ONE dump
        fp16_out = ResponseOutput(
            name="o",
            datatype="FP32",
            shape=[1],
            data=TD(root=np.array([1.5], dtype=np.float16)),
        )
        encode_inference_response_bytes(
            InferenceResponse(model_name="m", outputs=[fp16_out])
        )
        assert len(calls) == 1, f"FP16 root dumped {len(calls)}x (want 1)"

        # masked: exactly ONE dump
        calls.clear()
        masked_out = ResponseOutput(
            name="o",
            datatype="FP32",
            shape=[2],
            data=TD(root=np.ma.masked_array([1.5, 2.5], mask=[False, True])),
        )
        encode_inference_response_bytes(
            InferenceResponse(model_name="m", outputs=[masked_out])
        )
        assert len(calls) == 1, f"masked root dumped {len(calls)}x (want 1)"

        # native FP32: ZERO dumps — the shared buffer preparation is
        # called directly (no pydantic walk wraps the identity "return
        # flat"), so a native root never materialises through a dump at
        # all (strictly stronger than the historic "at most once").
        calls.clear()
        f32_out = ResponseOutput(
            name="o",
            datatype="FP32",
            shape=[1],
            data=TD(root=np.array([1.5], dtype=np.float32)),
        )
        encode_inference_response_bytes(
            InferenceResponse(model_name="m", outputs=[f32_out])
        )
        assert len(calls) == 0, f"FP32 root dumped {len(calls)}x (want 0)"
    finally:
        TD.model_dump = orig


def _plain_response(**overrides) -> InferenceResponse:
    outputs = overrides.pop(
        "outputs",
        [NumpyCodec.encode_output("o", np.zeros((1, 2), np.float32))],
    )
    kwargs = {"model_name": "m", "outputs": outputs}
    kwargs.update(overrides)
    return InferenceResponse(**kwargs)


RESPONSE_CORPUS = [
    lambda: _plain_response(),
    lambda: _plain_response(id="r-1"),
    lambda: _plain_response(id="r-1", model_version="v1"),
    lambda: _plain_response(
        parameters=Parameters(content_type="np"),
    ),
    lambda: _plain_response(
        outputs=[
            NumpyCodec.encode_output("a", np.zeros((2, 2), np.float32)),
            NumpyCodec.encode_output("b", np.array([[3]], np.int32)),
        ]
    ),
    lambda: _plain_response(
        outputs=[
            ResponseOutput(
                name="list-root",
                shape=[2],
                datatype="FP32",
                parameters=Parameters(content_type="np"),
                data=TensorData(root=[1.5, 2.5]),
            )
        ]
    ),
    lambda: _plain_response(outputs=[]),
    lambda: _plain_response(
        outputs=[
            ResponseOutput(
                name="no-params",
                shape=[1, 1],
                datatype="FP32",
                data=TensorData(root=np.zeros((1, 1), np.float32)),
            )
        ]
    ),
]


def _ce_transport_response(**overrides) -> InferenceResponse:
    """The canonical REST serving shape: the CloudEvents middleware stamps
    Parameters(headers={...}) on every response, and the endpoint's
    extract_headers clears the field to None before render — leaving
    model_fields_set={"headers"} and every declared value empty."""
    response = _plain_response(**overrides)
    response.parameters = Parameters(
        headers={"Ce-Id": str(response.id), "Ce-Specversion": "0.3"}
    )
    extract_headers(response)
    return response


# The transport shape every real REST response carries after the CE stamp +
# header extraction — the fast path must fire for it, byte-identically.
RESPONSE_CORPUS += [
    lambda: _ce_transport_response(),
    lambda: _ce_transport_response(id="r-1"),
    lambda: _ce_transport_response(id="r-1", model_version="v1"),
    lambda: _ce_transport_response(
        outputs=[
            NumpyCodec.encode_output("o", np.zeros((1, 200), np.float32)),
            ResponseOutput(
                name="list-root",
                shape=[2],
                datatype="FP32",
                parameters=Parameters(),
                data=TensorData(root=[1.5, 2.5]),
            ),
        ]
    ),
]


@pytest.mark.parametrize("make_response", RESPONSE_CORPUS)
def test_plain_path_matches_full_path_bytes(
    make_response: Callable[[], InferenceResponse],
) -> None:
    response = make_response()
    assert encode_inference_response_bytes(response) == _encode_full_wire_bytes(
        response
    )


def test_plain_path_takes_the_fast_route(monkeypatch: pytest.MonkeyPatch) -> None:
    # The plain builder must not touch the skeleton adapter at all: render
    # succeeds while the adapter dump is poisoned.
    import mlserver.rest.utils as ru

    response = _plain_response(id="r-2")

    def poison(*args: object, **kwargs: object) -> None:
        raise AssertionError("the plain path must not dump the skeleton adapter")

    monkeypatch.setattr(ru._RESPONSE_ADAPTER, "dump_python", poison)
    body = encode_inference_response_bytes(response)
    assert b'"model_name":"m"' in body


def _declined(response: InferenceResponse) -> None:
    assert _try_plain_wire(response) is None
    # declined renders still work, through the full path
    assert encode_inference_response_bytes(response) == _encode_full_wire_bytes(
        response
    )


def test_declines_response_subclass() -> None:
    class Custom(InferenceResponse):
        pass

    _declined(
        Custom(
            model_name="m",
            outputs=[NumpyCodec.encode_output("o", np.zeros((1, 2), np.float32))],
        )
    )


def test_declines_rich_parameters() -> None:
    p = Parameters(content_type="np")
    setattr(p, "custom_field", {"x": [1, 2]})
    _declined(_plain_response(parameters=p))


def test_declines_live_headers() -> None:
    # A headers dict still present at render time means the transport failed
    # to extract it — an unusual shape the probe must not interpret; the
    # full path owns it (leak prevention is the endpoint's extract_headers
    # ordering, not the renderer's).
    response = _plain_response(parameters=Parameters(headers={"X-Internal": "v"}))
    assert _try_plain_wire(response) is None


def test_plain_path_fires_for_ce_transport_shape() -> None:
    # The shape every standard REST response has at render time (CE stamp +
    # extract_headers): the fast path must engage, not probe-and-decline.
    response = _ce_transport_response(id="r-9")
    assert _try_plain_wire(response) is not None
    body = encode_inference_response_bytes(response)
    assert body == _encode_full_wire_bytes(response)
    assert b'"parameters":{}' in body


def test_threshold_respects_compact_floats() -> None:
    """The compact-mode size gate must NOT convert small float32 roots to lists when
    the compact-FP32 opt-in is active: the ndarray buffer is the mechanism
    for orjson's short float32 repr (OPT_SERIALIZE_NUMPY). A tolist'd root
    carries widened Python floats — the default mode's form.
    """
    from mlserver.codecs.json import _CompactFloatsFlag
    from mlserver.codecs.numpy import _encode_data
    from mlserver.types import Datatype

    small_fp32 = np.full((1, 2), 1.5, dtype=np.float32)

    # Default (compact off): threshold fires, root is a list
    _CompactFloatsFlag.set_default(False)
    root = _encode_data(small_fp32, Datatype.FP32)
    assert type(root) is list, "default: threshold must fire (list root)"
    assert root == [1.5, 1.5]

    # Compact on: threshold must NOT fire, root stays ndarray
    _CompactFloatsFlag.set_default(True)
    try:
        root = _encode_data(small_fp32, Datatype.FP32)
        assert type(root) is np.ndarray, (
            "compact on: ndarray root required for short float32 repr — "
            "a list root would carry widened Python floats"
        )
        assert root.dtype == np.float32
    finally:
        _CompactFloatsFlag.set_default(False)

    # Large root: threshold never fires regardless of compact flag
    large_fp32 = np.zeros((40, 40), dtype=np.float32)
    _CompactFloatsFlag.set_default(True)
    try:
        root = _encode_data(large_fp32, Datatype.FP32)
        assert type(root) is np.ndarray
    finally:
        _CompactFloatsFlag.set_default(False)
    root = _encode_data(large_fp32, Datatype.FP32)
    assert type(root) is np.ndarray


def test_compact_on_renders_short_repr_not_widened() -> None:
    """With compact_floats=true, a small float32 buffer must render the
    short repr — proving the compact threshold fix keeps the ndarray root alive so
    OPT_SERIALIZE_NUMPY writes the compact form, not the widened one."""
    from mlserver.codecs.json import _CompactFloatsFlag
    from mlserver.rest.utils import (
        _encode_full_wire_bytes,
        encode_inference_response_bytes,
    )

    small_fp32 = np.full((1, 2), 1.5, dtype=np.float32)
    output = NumpyCodec.encode_output("o", small_fp32)
    response = _ce_transport_response(id="compact-r1", outputs=[output])

    # Engine: compact on → threshold skipped → ndarray root → prepare_native_render
    # keeps float32 → orjson OPT_SERIALIZE_NUMPY writes short.
    _CompactFloatsFlag.set_default(True)
    try:
        body = encode_inference_response_bytes(response)
        full = _encode_full_wire_bytes(response)
        assert body == full, "compact on: plain path and full path must agree"
        # float32 1.5 is exactly representable in binary — both reprs are "1.5".
        # Use a value that requires different reprs to distinguish compact from widened:
        wide_val = np.float32(1.1)  # 1.1 is NOT exactly representable
        wide_output = NumpyCodec.encode_output(
            "w", np.array([[wide_val]], dtype=np.float32)
        )
        wide_response = _ce_transport_response(id="compact-r2", outputs=[wide_output])
        wide_body = encode_inference_response_bytes(wide_response)
        assert (
            b"1.1" in wide_body
        ), f"compact on: short repr expected (1.1), got {wide_body!r}"
        assert (
            b"1.100000023841858" not in wide_body
        ), "compact on: WIDENED repr found — threshold fired when it must not"
    finally:
        _CompactFloatsFlag.set_default(False)

    # Default mode: the same value must render WIDENED (byte-preserving bridge)
    default_output = NumpyCodec.encode_output(
        "d", np.array([[np.float32(1.1)]], dtype=np.float32)
    )
    default_response = _ce_transport_response(id="compact-r3", outputs=[default_output])
    default_body = encode_inference_response_bytes(default_response)
    assert (
        b"1.100000023841858" in default_body
    ), f"default: widened repr expected, got {default_body!r}"


def test_decimal_metadata_declines_and_full_renderer_recovers() -> None:
    """Bypass-constructed metadata (model_copy update with a Decimal) must
    not surface as a 500 from orjson — the probe declines and the full
    renderer converts the value to str via pydantic's JSON mode."""
    from decimal import Decimal

    out = NumpyCodec.encode_output("o", np.zeros((1, 2), np.float32))
    response = InferenceResponse(
        model_name="m", id="r1", model_version="1.0", outputs=[out]
    )
    response = response.model_copy(update={"model_version": Decimal("1.25")})
    response.parameters = Parameters(headers={"Ce-Id": "r1"})
    extract_headers(response)

    # The probe must decline (metadata type is not exactly str)
    assert _try_plain_wire(response) is None
    # The full renderer converts Decimal to str and serves a valid body
    full = _encode_full_wire_bytes(response)
    assert b"1.25" in full
    # encode_inference_response_bytes must not raise
    body = encode_inference_response_bytes(response)
    assert body == full


def test_plain_orjson_failure_recovers_through_full_renderer() -> None:
    """The safety net: any probe-admitted shape the orjson encoder cannot
    serialize falls back to the full renderer — never a 500."""
    from decimal import Decimal

    import mlserver.rest.utils as ru

    # Construct a response the probe will admit normally
    out = NumpyCodec.encode_output("o", np.zeros((1, 2), np.float32))
    response = _ce_transport_response(id="safety-net", outputs=[out])
    assert _try_plain_wire(response) is not None

    # Simulate a probe bug: the probe returns a dict carrying a Decimal
    # (a type orjson cannot serialize). The encode must fall back to
    # _encode_full_wire_bytes, which converts the Decimal via pydantic.
    original_try = ru._try_plain_wire
    try:

        def buggy_probe(resp):
            plain = original_try(resp)
            if plain is not None:
                plain["model_version"] = Decimal("9.99")
            return plain

        ru._try_plain_wire = buggy_probe
        body = encode_inference_response_bytes(response)
        assert body == _encode_full_wire_bytes(response), (
            "encode must recover through the full renderer, " f"got {body!r}"
        )
    finally:
        ru._try_plain_wire = original_try


def test_plain_output_field_presence_matches_exclude_unset() -> None:
    """An output constructed with only data in its field set must not emit
    name/shape/datatype on the plain path — matching the full path's
    exclude_unset behavior."""
    from mlserver.types import Datatype

    partial = ResponseOutput.model_construct(
        name="unset",
        shape=[1],
        datatype=Datatype.FP32,
        data=TensorData(root=[1.5, 2.0]),
        _fields_set={"data"},  # only data is "set": name/shape/datatype are
        # populated (mypy requires the named args) but excluded from
        # model_fields_set, simulating a bypass construction that leaves
        # them outside the declared wire output.
    )
    response = InferenceResponse(model_name="m", id="presence", outputs=[partial])
    response.parameters = Parameters(headers={"Ce-Id": "p"})
    extract_headers(response)

    body = encode_inference_response_bytes(response)
    full = _encode_full_wire_bytes(response)
    assert body == full, f"plain={body!r}\nfull={full!r}"
    import json as json_mod

    out_wire = json_mod.loads(body)["outputs"][0]
    assert "name" not in out_wire, f"unset name leaked: {out_wire}"
    assert "datatype" not in out_wire, f"unset datatype leaked: {out_wire}"
    assert "data" in out_wire, "explicitly set data must be present"


def test_plain_output_none_metadata_excluded() -> None:
    """A set-to-None name, shape, or datatype is omitted by the full
    path's exclude_none — the plain path must match, never emit null."""
    out = NumpyCodec.encode_output("x", np.zeros((1, 2), np.float32))
    out = out.model_copy(update={"name": None})
    response = InferenceResponse(model_name="m", id="none-meta", outputs=[out])
    response.parameters = Parameters(headers={"Ce-Id": "n"})
    extract_headers(response)

    body = encode_inference_response_bytes(response)
    full = _encode_full_wire_bytes(response)
    assert body == full, f"plain={body!r}\nfull={full!r}"
    assert b'"name":null' not in body, "set-to-None name leaked as null"


def test_plain_output_datetime_name_declines() -> None:
    """Bypass-assigned datetime in output name, shape, or datatype produces
    different orjson text (+00:00) vs the declared schema (Z) — the probe
    must decline for all three metadata fields."""
    from datetime import datetime, timezone

    fp32 = np.zeros((1, 2), np.float32)
    dt_val = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    for field_name in ("name", "shape", "datatype"):
        out = NumpyCodec.encode_output("o", fp32.copy())
        out = out.model_copy(update={field_name: dt_val})
        response = InferenceResponse(
            model_name="m", id=f"dt-{field_name}", outputs=[out]
        )
        response.parameters = Parameters(headers={"Ce-Id": "d"})
        extract_headers(response)

        assert _try_plain_wire(response) is None, (
            f"probe admitted datetime in {field_name} — orjson renders "
            "it differently from the full renderer"
        )
        body = encode_inference_response_bytes(response)
        full = _encode_full_wire_bytes(response)
        assert body == full

    # Element-level case: shape is a valid list but contains a datetime
    # element — orjson renders the element as +00:00 where the declared
    # schema's JSON-mode conversion gives Z.
    out_elem = NumpyCodec.encode_output("o", fp32.copy())
    out_elem = out_elem.model_copy(update={"shape": [dt_val, 2]})
    response_elem = InferenceResponse(
        model_name="m", id="dt-shape-elem", outputs=[out_elem]
    )
    response_elem.parameters = Parameters(headers={"Ce-Id": "se"})
    extract_headers(response_elem)

    assert _try_plain_wire(response_elem) is None, (
        "probe admitted datetime INSIDE a shape list element — "
        "orjson renders it as +00:00 while the full renderer gives Z"
    )
    body_elem = encode_inference_response_bytes(response_elem)
    full_elem = _encode_full_wire_bytes(response_elem)
    assert body_elem == full_elem


def test_plain_response_bypass_parameters_omitted() -> None:
    """A parameters value present via object.__setattr__ (bypassing
    model_fields_set) is excluded by the full path's exclude_unset —
    the plain path must not emit it."""
    out = NumpyCodec.encode_output("o", np.zeros((1, 2), np.float32))
    response = InferenceResponse.model_construct(
        model_name="m", id="bypass-params", outputs=[out]
    )
    object.__setattr__(response, "parameters", Parameters(headers={"Ce-Id": "b"}))
    extract_headers(response)

    assert "parameters" not in response.model_fields_set
    body = encode_inference_response_bytes(response)
    full = _encode_full_wire_bytes(response)
    assert body == full, f"plain={body!r}\nfull={full!r}"


def test_plain_root_returns_verified_list_unconverted() -> None:
    # The probe already verified each element is an exact scalar (int, float,
    # str, bool, None): pydantic's JSON-mode conversion is the identity for
    # exactly these types, so the fast path passes the list through un-walked
    # (the redundancy the adapter-walk bypass removed). Mutating this back to
    # a json_mode_convert round-trip reintroduces the per-request walk.
    root = [1.5, 2, "x", True, None]
    assert _plain_wire_root(root) is root
    empty: list = []
    assert _plain_wire_root(empty) is empty


def test_plain_root_tuple_flattens_to_list() -> None:
    # A plain tuple renders the same array bytes as the converted list form.
    out = _plain_wire_root((1.5, 2.5))
    assert out == [1.5, 2.5]
    assert type(out) is list


def test_plain_root_subclass_scalar_declines() -> None:
    # Exact-type discipline: a loose numpy scalar subclasses float but is
    # NOT a plain scalar — its rendering needs the full conversion machinery
    # (orjson would emit the short float32 repr), so the output declines.
    declined = _plain_wire_root([np.float32(1.5), 2.0])
    assert declined is None


def test_plain_path_output_empty_parameters_render_empty_object() -> None:
    # An eligible output parameters object with nothing set renders as the
    # empty object — never a null content_type.
    output = NumpyCodec.encode_output("o", np.zeros((1, 2), np.float32))
    output.parameters = Parameters()
    response = _ce_transport_response(id="r-10", outputs=[output])
    body = encode_inference_response_bytes(response)
    assert body == _encode_full_wire_bytes(response)
    assert b'content_type":null' not in body


def test_declines_non_string_content_type() -> None:
    # Validated construction can never produce a non-str content_type (pydantic
    # lax-coerces bytes to str) — the guard exists for BYPASS construction
    # (model_construct, used by the gRPC to_types converters). The cast
    # marks the intentional escape from the declared field type: the value
    # IS bytes by construction, which is the exact state under test.
    from typing import Any, cast

    params = cast(Parameters, Parameters.model_construct(content_type=cast(Any, b"np")))
    _declined(_plain_response(parameters=params))


def test_plain_path_accepts_unset_content_type_parameters() -> None:
    # An empty parameters object (content_type explicitly None, nothing
    # else set) is the canonical post-extract_headers shape — it renders as
    # the empty object, byte-identical to the full path. The probe fired on
    # this shape only after the cleared-headers eligibility fix; reverting
    # that makes this the mutation canary.
    response = _plain_response(parameters=Parameters(content_type=None))
    plain = _try_plain_wire(response)
    assert plain is not None
    assert plain["parameters"] == {}
    body = encode_inference_response_bytes(response)
    assert body == _encode_full_wire_bytes(response)


def test_declines_exotic_root() -> None:
    _declined(
        _plain_response(
            outputs=[
                ResponseOutput(
                    name="d",
                    shape=[1],
                    datatype="FP32",
                    parameters=Parameters(content_type="np"),
                    data=TensorData(root={"not": "renderable"}),
                )
            ]
        )
    )


def test_declines_parameters_subclass() -> None:
    class CustomParams(Parameters):
        extra_declaration: str = "x"

    _declined(_plain_response(parameters=CustomParams(content_type="np")))


def test_declines_non_scalar_list_elements() -> None:
    # bytes elements decline: the full path's declared-schema machinery
    # owns the canonical error surface for them — the pin is the
    # pydantic PydanticSerializationError (the same 500 as the base),
    # not a raw codec error escaping the probe
    from pydantic_core import PydanticSerializationError

    response = _plain_response(
        outputs=[
            ResponseOutput(
                name="bin",
                shape=[1],
                datatype="BYTES",
                data=TensorData(root=[bytes([0xFF, 0xFE])]),
            )
        ]
    )
    assert _try_plain_wire(response) is None
    with pytest.raises(PydanticSerializationError):
        encode_inference_response_bytes(response)


def test_unset_data_omitted_and_fast_path_kept() -> None:
    # A model_construct output whose `data` was never set keeps the key
    # OMITTED on both paths — byte identity holds, and the VALID output
    # still renders through the fast path (its ndarray root must reach
    # the encoder as an ndarray, not as a full-path list)
    import numpy as np
    from typing import Any, cast

    unset_output = cast(Any, ResponseOutput).model_construct(
        name="unset", datatype="FP32", shape=[1]
    )
    assert "data" not in unset_output.model_fields_set
    valid_output = NumpyCodec.encode_output("valid", np.zeros((1, 64), np.float32))
    response = _plain_response(id="r-9", outputs=[valid_output, unset_output])

    # the fast path KEEPS this response (the unset field omits without
    # breaking eligibility)
    assert _try_plain_wire(response) is not None
    body = encode_inference_response_bytes(response)
    assert body == _encode_full_wire_bytes(response)
    decoded = json.loads(body)
    outputs = {o["name"]: o for o in decoded["outputs"]}
    assert "data" not in outputs["unset"]
    assert "data" in outputs["valid"]


def test_splice_uses_this_requests_values() -> None:
    # Two structurally identical responses must render with THEIR OWN
    # dynamic values (no cached-leakage between fast-path renders).
    first = _plain_response(id="id-aaa", model_version="v1")
    second = _plain_response(id="id-bbb", model_version="v2")
    body_first = encode_inference_response_bytes(first).decode()
    body_second = encode_inference_response_bytes(second).decode()
    assert '"id":"id-aaa"' in body_first and '"id":"id-bbb"' not in body_first
    assert '"id":"id-bbb"' in body_second and '"id":"id-aaa"' not in body_second
    assert '"model_version":"v1"' in body_first
    assert '"model_version":"v2"' in body_second
