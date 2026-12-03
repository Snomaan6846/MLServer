from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import numpy as np
import pytest

from fastapi import status

from mlserver.codecs.json import encode_to_json_bytes
from mlserver.rest.responses import ServerSentEvent
from mlserver.rest.utils import encode_inference_response_bytes, to_status_code
from mlserver.types import InferenceResponse, ResponseOutput, TensorData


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

    _saved_ts = _json_codec._convert_warn_ts
    _saved_suppressed = _json_codec._convert_warn_suppressed
    _json_codec._convert_warn_ts = None
    _json_codec._convert_warn_suppressed = 0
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
        _json_codec._convert_warn_ts = _saved_ts
        _json_codec._convert_warn_suppressed = _saved_suppressed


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


def test_encode_inference_response_bytes_numpy_scalar_matches_ndarray():
    """The SAME float32 value renders identically whether it travels
    as a loose scalar in a list or as an ndarray root: the coerced
    python float is the float64-widened form (the byte-preserving
    bridge), never orjson's short float32 repr — that is the
    wire-format change the rest_json_compact_floats opt-in gates,
    and it must not leak through the loose-scalar path."""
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
    monkeypatch,
):
    """The fallback contract covers the WHOLE render, not just the
    final encode: when the construction itself raises (a conversion
    of an exotic root), the response still renders — through the
    schema's full JSON-mode dump, the exact bytes the response-model
    path produced — instead of surfacing as a 500."""
    import mlserver.codecs.json as json_codec
    from mlserver.rest import utils as rest_utils

    response = InferenceResponse(
        model_name="fallback-model",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, 2],
                datatype="FP32",
                data=TensorData(root=[1.5, 2.5]),
            )
        ],
    )

    def raising_convert(value):
        raise RuntimeError("conversion exploded")

    # json_mode_convert is imported into rest/utils at module load:
    # patch both the source module and the reference the renderer
    # holds, so the raise fires inside the construction loop.
    monkeypatch.setattr(json_codec, "json_mode_convert", raising_convert)
    monkeypatch.setattr(rest_utils, "json_mode_convert", raising_convert)

    encoded = rest_utils.encode_inference_response_bytes(response)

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
    The list case is CodeRabbit's reported scenario."""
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

    # List of models root (the reported scenario)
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

    from mlserver.types import InferenceResponse, ResponseOutput, TensorData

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
    encoded = encode_inference_response_bytes(response)
    assert b'"data":[1.5]' in encoded, encoded


def test_noncanonical_bool_storage_renders_true() -> None:
    """BOOL storage bytes must be canonical before the native render:
    orjson renders true only for byte 1, so a uint8 buffer viewed as
    bool with byte 2 would flip the value to false on the wire. Every
    nonzero byte renders true (matching the tolist path)."""
    import numpy as np

    from mlserver.types import InferenceResponse, ResponseOutput, TensorData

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

    saved_ts = json_codec._convert_warn_ts
    saved_suppressed = json_codec._convert_warn_suppressed
    json_codec._convert_warn_ts = None
    json_codec._convert_warn_suppressed = 0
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
        assert json_codec._convert_warn_suppressed == 4
        assert "payload" not in messages[0]
    finally:
        json_codec._convert_warn_ts = saved_ts
        json_codec._convert_warn_suppressed = saved_suppressed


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

        # native FP32: exactly ONE dump (the buffer render)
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
        assert len(calls) == 1, f"FP32 root dumped {len(calls)}x (want 1)"
    finally:
        TD.model_dump = orig
