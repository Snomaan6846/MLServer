"""Wire-identity test suite for the buffer-native response pipeline.

The contract under test: the ndarray-native pipeline (mode-aware
TensorData serializer + orjson OPT_SERIALIZE_NUMPY) produces BYTE-IDENTICAL
wire output to the equivalent Python-list representation (the reference form)
on every datatype, shape, and edge value — the guarantee that inference
consumers are unaffected.

Positive: every native dtype, mixed outputs, multi-dim shapes, the full
REST path (exclude_unset semantics), the SSE path, json-mode pins.
Negative: non-native dtypes take the list path; the custom-handler
break is loud with a canonical fix.
Edge: NaN (canonical + noncanonical bits), +/-inf, -0.0, empty, single
element, extreme values, detection-scale payloads.
"""

import json

from typing import Any

import numpy as np
import orjson
import pytest

from mlserver.codecs.json import encode_to_json_bytes
from mlserver.codecs.numpy import NumpyCodec
from mlserver.rest.responses import ServerSentEvent
from mlserver.types import InferenceResponse, TensorData

NATIVE_DTYPES = [
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
]

# complex is not a KServe datatype (the codec rejects it by design);
# float16 is the non-native dtype that CAN reach the serializer
NON_NATIVE_DTYPES = ["float16"]


def _response(payload: np.ndarray) -> InferenceResponse:
    output = NumpyCodec.encode_output(name="output-0", payload=payload)
    return InferenceResponse(model_name="m", outputs=[output])


def _reference_bytes(payload: np.ndarray) -> bytes:
    """Reference form: the json-mode dump (the unchanged tolist path)
    rendered with the same encoder — exactly what the pre-change
    pipeline produced, including every field the codec sets."""
    resp = _response(payload)
    return orjson.dumps(resp.model_dump(mode="json", exclude_unset=True))


def _wire_bytes(payload: np.ndarray) -> bytes:
    """The new pipeline through the SERVING ENTRY itself
    (encode_inference_response_bytes): the internal render (ndarray
    via context flag) plus the vetted native encoder call — matching
    what the serving path actually does, including the
    native-numpy scoping."""
    from mlserver.rest.utils import encode_inference_response_bytes

    return encode_inference_response_bytes(_response(payload))


# ---------------------------------------------------------------------
# Positive: byte-identity per dtype
# ---------------------------------------------------------------------


@pytest.mark.parametrize("dtype", NATIVE_DTYPES)
def test_wire_bytes_identical_per_dtype(dtype):
    payload = np.array([[1, 2], [3, 4]], dtype=dtype)
    assert _wire_bytes(payload) == _reference_bytes(payload)


@pytest.mark.parametrize("dtype", NATIVE_DTYPES)
def test_json_mode_dump_unchanged_per_dtype(dtype):
    """model_dump_json keeps today's list output on every dtype."""
    payload = np.array([[1, 2], [3, 4]], dtype=dtype)
    resp = _response(payload)
    assert isinstance(resp.model_dump(mode="json")["outputs"][0]["data"], list)


def test_wire_bytes_identical_mixed_outputs():
    """One response with FP32 + FP64 + INT32 + BOOL outputs, through
    the ACTUAL serving entry (encode_inference_response_bytes — the
    native ndarray render with the metadata's JSON-mode conversion)."""
    payloads = [
        np.array([[1.5, 2.5]], dtype=np.float32),
        np.array([[1.5, 2.5]], dtype=np.float64),
        np.array([[1, 2]], dtype=np.int32),
        np.array([[True, False]], dtype=np.bool_),
    ]
    outputs = [
        NumpyCodec.encode_output(name=f"o{i}", payload=p)
        for i, p in enumerate(payloads)
    ]
    resp = InferenceResponse(model_name="m", outputs=outputs)

    from mlserver.rest.utils import encode_inference_response_bytes

    wire = encode_inference_response_bytes(resp)
    ref = orjson.dumps(resp.model_dump(mode="json", exclude_unset=True))
    assert wire == ref


@pytest.mark.parametrize("shape", [(4,), (2, 2), (2, 2, 2), (1, 1, 1, 4)])
def test_wire_bytes_identical_multidim(shape):
    payload = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
    assert _wire_bytes(payload) == _reference_bytes(payload)


def test_wire_bytes_identical_detection_scale():
    """A measured workload shape: 28K float32 values."""
    rng = np.random.default_rng(42)
    payload = (rng.random(28_000) * 100).astype(np.float32)
    assert _wire_bytes(payload) == _reference_bytes(payload)


@pytest.mark.parametrize(
    "label, make",
    [
        # subclass strip: orjson accepts only the base ndarray class —
        # a matrix root (2D reshape semantics) must render like tolist
        ("subclass-matrix", lambda: np.matrix([[1.5, 2.5]], dtype=np.float32)),
        # contiguity: a strided view must be normalised to C-order
        ("strided", lambda: np.arange(8, dtype=np.float32)[::2]),
        (
            "fortran-order",
            lambda: np.asfortranarray(np.arange(4, dtype=np.float32).reshape(2, 2)),
        ),
        # bool canonicalisation: storage byte 2 is truthy but orjson
        # renders true only for byte 1 — every nonzero normalises to 1
        (
            "noncanonical-bool",
            lambda: np.array([2, 0, 1], dtype=np.uint8).view(np.bool_),
        ),
    ],
)
def test_wire_bytes_identical_structural_variants(label, make):
    """Every structural normalisation in the native render (subclass
    strip, contiguity, alignment, bool canonicalisation) must produce
    bytes identical to the list-path reference."""
    payload = make()
    assert _wire_bytes(payload) == _reference_bytes(payload), label


def test_wire_bytes_identical_misaligned_direct_root():
    """A misaligned view reaches the serializer only through DIRECT
    TensorData construction — the codec's _encode_data ravels and
    copies, realigning before the serializer sees it, so the
    parametrised case above could pass with the serializer's
    alignment guard removed. The render must copy to an aligned
    buffer here, byte-identical to the list-path reference."""
    from mlserver.types import ResponseOutput

    payload = np.zeros(9, dtype=np.uint8)[1:9].view(np.float32)
    assert not payload.flags.aligned, "the fixture lost its misalignment"
    output = ResponseOutput(
        name="output-0", datatype="FP32", shape=[2], data=TensorData(root=payload)
    )
    resp = InferenceResponse(model_name="m", outputs=[output])
    wire = encode_to_json_bytes(
        resp.model_dump(exclude_unset=True, context={"_mlserver_internal_render": True})
    )
    ref = orjson.dumps(resp.model_dump(mode="json", exclude_unset=True))
    assert wire == ref


def test_wire_bytes_identical_bigendian_root():
    """Byteorder normalisation: a big-endian ndarray root reaches the
    serializer only through direct TensorData construction (the codec
    rejects non-native dtypes at encode, on the pre-change too); the
    native render normalises to the platform order like tolist did."""
    from mlserver.types import ResponseOutput

    payload = np.array([1.5, 2.5], dtype=">f4")
    output = ResponseOutput(
        name="output-0", datatype="FP32", shape=[2], data=TensorData(root=payload)
    )
    resp = InferenceResponse(model_name="m", outputs=[output])
    wire = encode_to_json_bytes(
        resp.model_dump(exclude_unset=True, context={"_mlserver_internal_render": True})
    )
    ref = orjson.dumps(resp.model_dump(mode="json", exclude_unset=True))
    assert wire == ref


def test_sse_wire_bytes_identical():
    """The SSE path (ServerSentEvent.encode) renders the same body as
    the pre-change list form."""
    payload = np.array([1.5, 2.5, 3.5], dtype=np.float32)
    resp = _response(payload)
    sse = ServerSentEvent(resp).encode()

    ref = b"data: " + orjson.dumps(resp.model_dump(mode="json")) + b"\n\n"
    assert sse == ref


def test_full_rest_path_byte_identity(monkeypatch) -> None:
    """The exact unary REST semantics: the endpoint's actual serving
    entry (encode_inference_response_bytes — the native ndarray render
    for FP32, the JSON-mode metadata conversion). A hand-rolled
    flagless model_dump here would compare the public list path
    against itself and never exercise the native branch. The spy on
    the internal-only copy hook PROVES the native branch fired (the
    list fallback renders identical bytes and cannot be distinguished
    by the comparison alone)."""
    payload = np.array([[1.5, 2.5]] * 100, dtype=np.float32)
    assert payload.nbytes > 256  # above the threshold: the native branch fires
    resp = _response(payload)
    from mlserver.rest.utils import encode_inference_response_bytes

    seen: list[str] = []
    from mlserver.types import tensordata

    original = tensordata.prepare_native_render

    def spy(root: Any) -> object:
        seen.append(type(root).__name__)
        return original(root)

    monkeypatch.setattr(tensordata, "prepare_native_render", spy)

    # Record what the ENCODER boundary receives too: the render hook
    # fires before orjson, and a rejected ndarray would fall back to
    # a list with identical bytes — only the encoder's input type
    # proves the native result survived.
    import mlserver.codecs.json as _jsoncodec

    original_encode = _jsoncodec.encode_to_json_bytes
    encode_types: list[str] = []

    def encode_spy(value: object, native_numpy: bool = False) -> bytes:
        if isinstance(value, dict):
            for out in value.get("outputs", []):
                if isinstance(out, dict) and "data" in out:
                    encode_types.append(type(out["data"]).__name__)
        return original_encode(value, native_numpy=native_numpy)

    # The serving path imports encode_to_json_bytes at call time from
    # this module, so patching it here intercepts the boundary.
    monkeypatch.setattr(_jsoncodec, "encode_to_json_bytes", encode_spy)

    wire = encode_inference_response_bytes(resp)
    assert seen == ["ndarray"], (
        f"the native render never fired (calls: {seen}) — the response "
        "took the list path"
    )
    assert encode_types == ["ndarray"], (
        f"the encoder received {encode_types} — the native ndarray was "
        "rejected and the response fell back to the list path"
    )
    ref = _reference_bytes(payload)
    assert wire == ref


# ---------------------------------------------------------------------
# Negative: non-native dtypes, the custom-handler contract
# ---------------------------------------------------------------------


@pytest.mark.parametrize("dtype", NON_NATIVE_DTYPES)
def test_non_native_dtype_takes_list_path(dtype):
    """Dtypes orjson cannot render natively keep the list path —
    wire identity still holds (through the json-safe list). The dump
    carries the INTERNAL render context: a flagless dump returns a
    list for every dtype (public dumps always list), so only the
    internal context exercises the serializer's native-branch dtype
    gate this test exists to pin."""
    payload = np.array([1.5, 2.5], dtype=dtype)

    dumped = _response(payload).model_dump(
        exclude_unset=True, context={"_mlserver_internal_render": True}
    )
    data = dumped["outputs"][0]["data"]
    assert isinstance(data, list), (
        f"the internal render returned {type(data).__name__} for a "
        f"non-native dtype ({dtype}) — the native branch must refuse it"
    )
    # the encoder renders the list identically to the reference
    wire = encode_to_json_bytes(dumped)
    ref = _reference_bytes(payload)
    assert wire == ref


def test_masked_array_keeps_list_path():
    masked = np.ma.MaskedArray([1.5, 2.5, 3.5], mask=[False, True, False])
    output = NumpyCodec.encode_output(name="o", payload=masked)
    dumped = InferenceResponse(model_name="m", outputs=[output]).model_dump()
    assert isinstance(dumped["outputs"][0]["data"], list)
    assert dumped["outputs"][0]["data"][1] is None


def test_custom_handler_json_dumps_works():
    """The pre-change contract restored: json.dumps on a python-mode
    model_dump works — public dumps return lists (JSON-serializable),
    matching the pre-ndarray pipeline. The internal serving path
    (orjson + OPT_SERIALIZE_NUMPY) uses the context flag for the
    zero-copy ndarray render."""
    payload = np.array([1.5], dtype=np.float32)
    dumped = _response(payload).model_dump()
    result = json.dumps(dumped)
    assert "1.5" in result


def test_custom_handler_fix_mode_json_works():
    """The canonical fix: mode='json' returns the JSON-safe list."""
    payload = np.array([1.5, 2.5], dtype=np.float32)
    dumped = _response(payload).model_dump(mode="json")
    assert json.dumps(dumped)  # no raise
    assert dumped["outputs"][0]["data"] == [1.5, 2.5]


# ---------------------------------------------------------------------
# Edge cases: special values, sizes, extremes
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "special",
    [
        np.nan,
        -np.nan,
        np.inf,
        -np.inf,
        -0.0,
        np.finfo(np.float32).max,
        np.finfo(np.float64).max,
        np.finfo(np.float64).tiny,
    ],
)
def test_wire_bytes_identical_special_values(special):
    payload = np.array([1.0, special, 3.0], dtype=np.float64)
    assert _wire_bytes(payload) == _reference_bytes(payload)


def test_wire_bytes_identical_noncanonical_nan():
    """A noncanonical NaN bit pattern (0x7FC00001): the codec
    canonicalises on the detached copy; the wire renders null exactly
    like the list reference (whose tolist also yields NaN -> null)."""
    import struct

    noncanonical = struct.unpack("<f", struct.pack("<I", 0x7FC00001))[0]
    payload = np.array([1.5, noncanonical], dtype=np.float32)
    wire = _wire_bytes(payload)
    ref = _reference_bytes(payload)
    # both render the NaN as null; compare the full response bytes
    # (a change to any element or its spelling must fail here)
    assert wire == ref, (
        f"noncanonical-NaN wire bytes diverged from the reference: "
        f"{wire!r} != {ref!r}"
    )
    assert orjson.loads(wire)["outputs"][0]["data"][1] is None


def test_wire_bytes_identical_all_nan():
    payload = np.array([np.nan, np.nan], dtype=np.float32)
    assert _wire_bytes(payload) == _reference_bytes(payload)


def test_wire_bytes_identical_empty():
    payload = np.array([], dtype=np.float32)
    assert _wire_bytes(payload) == _reference_bytes(payload)


def test_wire_bytes_identical_single_element():
    payload = np.array([7.25], dtype=np.float32)
    assert _wire_bytes(payload) == _reference_bytes(payload)


def test_wire_bytes_identical_int_extremes():
    payload = np.array(
        [np.iinfo(np.int64).min, -1, 0, 1, np.iinfo(np.int64).max], dtype=np.int64
    )
    assert _wire_bytes(payload) == _reference_bytes(payload)


def test_wire_bytes_identical_negative_zero():
    """-0.0 must render as -0.0 on both paths (not collapsed to 0.0)."""
    payload = np.array([-0.0, 0.0], dtype=np.float32)
    wire = _wire_bytes(payload)
    assert b"-0.0" in wire
    assert wire == _reference_bytes(payload)


def test_source_buffer_not_mutated_by_serialization():
    """Serializing must not touch the model's output buffer (the
    detach-copy invariant, at the serializer layer)."""
    payload = np.array([1.5, 2.5], dtype=np.float32)
    original_bits = payload.view(np.uint32).copy()

    _wire_bytes(payload)

    np.testing.assert_array_equal(payload.view(np.uint32), original_bits)


# ---------------------------------------------------------------------
# The compact-FP32 opt-in (rest_json_compact_floats)
# ---------------------------------------------------------------------


def test_compact_floats_default_off(monkeypatch):
    """Default: the widened bridge — byte-identical to the reference
    form (the pre-change pipeline's output)."""
    import mlserver.codecs.json as _jsoncodec

    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", False)
    payload = np.array([0.1, 1.5], dtype=np.float32)
    wire = _wire_bytes(payload)
    ref = _reference_bytes(payload)
    assert wire == ref
    # the widened float64 text (the reference form), not the short repr
    assert b"0.10000000149011612" in wire


def test_compact_floats_opt_in(monkeypatch):
    """Opt-in: shortest float32 repr — smaller bytes, same float32
    values, DIFFERENT text (the documented trade)."""
    import mlserver.codecs.json as _jsoncodec

    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", True)
    payload = np.array([0.1, 1.5] * 100, dtype=np.float32)
    assert payload.nbytes > 256  # above the threshold: the compact native render
    wire = _wire_bytes(payload)
    ref = _reference_bytes(payload)

    # text differs, values identical after float32 round-trip
    assert wire != ref
    parsed = orjson.loads(wire)["outputs"][0]["data"]
    ref_parsed = orjson.loads(ref)["outputs"][0]["data"]
    assert [np.float32(v) for v in parsed] == [np.float32(v) for v in ref_parsed]
    # the compact form is present, the widened form is not
    assert b'"0.1"' in wire or b",0.1," in wire or b"[0.1," in wire
    assert b"0.10000000149011612" not in wire


def test_compact_floats_opt_in_smaller_payload(monkeypatch):
    """The reason to opt in: ~50% smaller FP32 responses."""
    rng = np.random.default_rng(7)
    payload = (rng.random(28_000) * 100).astype(np.float32)

    import mlserver.codecs.json as _jsoncodec

    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", False)
    wide = _wire_bytes(payload)
    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", True)
    compact = _wire_bytes(payload)

    assert len(compact) < len(wide) * 0.75  # measured ~52%


def test_compact_floats_json_mode_unaffected(monkeypatch):
    """The opt-in only touches python-mode rendering: json-mode
    (model_dump_json) keeps the list form either way."""
    import mlserver.codecs.json as _jsoncodec

    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", True)
    payload = np.array([0.1, 1.5], dtype=np.float32)
    resp = _response(payload)
    assert resp.model_dump_json()  # no raise, list path
    assert isinstance(resp.model_dump(mode="json")["outputs"][0]["data"], list)


def test_compact_floats_other_dtypes_unaffected(monkeypatch):
    """The opt-in only concerns FP32: float64/int/bool render
    identically in both modes."""
    import mlserver.codecs.json as _jsoncodec

    for dtype in ("float64", "int32", "bool"):
        monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", True)
        payload = np.array([1, 2], dtype=dtype)
        assert _wire_bytes(payload) == _reference_bytes(payload)


def test_compact_floats_special_values_unchanged(monkeypatch):
    """The opt-in changes value reprs only: NaN/inf render null and
    -0.0 keeps its sign in BOTH modes (special-value handling is
    mode-independent). The compact leg carries the INTERNAL render
    context: a flagless dump takes the list path for every dtype,
    where the compact flag has no effect — only the internal context
    reaches the native float32 branch the flag governs."""
    import mlserver.codecs.json as _jsoncodec

    payload = np.array([0.1, np.nan, np.inf, -np.inf, -0.0], dtype=np.float32)
    td = TensorData(root=payload)

    def _internal_dump():
        return td.model_dump(
            exclude_unset=True, context={"_mlserver_internal_render": True}
        )

    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", False)
    wide = encode_to_json_bytes({"d": _internal_dump()}, native_numpy=True)
    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", True)
    compact = encode_to_json_bytes({"d": _internal_dump()}, native_numpy=True)

    # the compact leg really is compact: the shortest-repr token for
    # 0.1 replaces the widened form (the mode under test is live)
    assert b"0.10000000149011612" in wide
    assert b"0.1" in compact and b"0.10000000149011612" not in compact

    for out in (wide, compact):
        parsed = orjson.loads(out)["d"]
        assert parsed[1] is None  # nan -> null
        assert parsed[2] is None  # inf -> null
        assert parsed[3] is None  # -inf -> null
        assert parsed[4] == 0.0 and str(parsed[4]) == "-0.0"  # sign kept
    assert b"-0.0" in wide and b"-0.0" in compact


@pytest.mark.parametrize("special", [np.nan, -np.nan, np.inf, -np.inf])
def test_orjson_renders_special_values_as_null(special):
    """Pin orjson's special-value rendering (the encoder's contract):
    every NaN/inf form -> null, on both the list and ndarray paths —
    the reason the wire stays byte-identical without explicit
    conversion in python mode."""
    assert orjson.dumps([special]) == b"[null]"
    arr = np.array([special], dtype=np.float64)
    assert orjson.dumps(arr, option=orjson.OPT_SERIALIZE_NUMPY) == b"[null]"


def _listed_response(values: list, datatype: str, shape: list) -> InferenceResponse:
    from mlserver.types import ResponseOutput

    return InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=shape,
                datatype=datatype,
                parameters={"content_type": "np"},
                data=TensorData(root=values),
            )
        ],
    )


def test_strided_root_renders_identically_to_the_list_path():
    """A strided 1-D view (e.g. probs[:, 1]) must render byte-identical
    to its list form: orjson's native rendering requires a contiguous
    C array, and the SSE path has no fallback — a strided root would
    500 there where the list path worked."""
    # NOTE: constructed manually — NumpyCodec's encode-side copy
    # already normalizes strided arrays, so the hazard's real path is
    # a model building TensorData directly (bypassing the codec).
    strided = np.arange(8, dtype=np.float64)[::2]

    native = _manual_response(strided, "FP64")
    listed = _listed_response(strided.tolist(), "FP64", list(native.outputs[0].shape))

    # Internal context on the ndarray leg: a flagless dump returns a
    # list for every dtype, so contiguity normalization removal would
    # leave this test green. The internal dump exercises the native
    # render path.
    native_dumped = native.model_dump(
        exclude_unset=True, context={"_mlserver_internal_render": True}
    )
    assert isinstance(native_dumped["outputs"][0]["data"], np.ndarray), (
        "the native render did not fire — the contiguity normalization "
        "this test pins is on the native path"
    )
    assert encode_to_json_bytes(native_dumped) == encode_to_json_bytes(
        listed.model_dump()
    )


def _manual_response(root, datatype: str) -> InferenceResponse:
    from mlserver.types import ResponseOutput

    return InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="output-0",
                shape=[1, len(root)],
                datatype=datatype,
                parameters={"content_type": "np"},
                data=TensorData(root=root),
            )
        ],
    )


def test_big_endian_root_renders_identically_to_the_list_path():
    """A big-endian root (dtype '>f8') has dtype.name 'float64' and
    reaches the native return, where orjson raises on non-native
    endianness. It must render byte-identical to its list form."""
    big_endian = np.array([1.5, 2.5, -0.0], dtype=">f8")

    native = _manual_response(big_endian, "FP64")
    listed = _listed_response(
        big_endian.tolist(), "FP64", list(native.outputs[0].shape)
    )

    # Internal context: exercises the byte-order normalization on the
    # native path (a flagless dump takes the list path and cannot
    # catch its removal).
    native_dumped = native.model_dump(
        exclude_unset=True, context={"_mlserver_internal_render": True}
    )
    assert isinstance(native_dumped["outputs"][0]["data"], np.ndarray), (
        "the native render did not fire — the byte-order normalization "
        "this test pins is on the native path"
    )
    assert encode_to_json_bytes(native_dumped) == encode_to_json_bytes(
        listed.model_dump()
    )


def test_sse_encode_handles_strided_and_big_endian_roots():
    """ServerSentEvent.encode renders the python-mode dump directly
    with no fallback: strided and big-endian roots must render (the
    pre-normalization behaviour was a 500)."""
    # float64/strided and big-endian: the dtypes that reach the
    # direct native return (float32 always normalizes through the
    # astype widening bridge)
    strided = _manual_response(np.arange(6, dtype=np.float64)[::2], "FP64")
    event = ServerSentEvent(strided)
    assert b"data: " in event.encode()

    big_endian = _manual_response(np.array([1.5, 2.5], dtype=">f8"), "FP64")
    event = ServerSentEvent(big_endian)
    assert b"data: " in event.encode()


def test_float32_bridge_renders_widened_form_through_model_dump(
    monkeypatch: pytest.MonkeyPatch,
):
    """The float32-to-float64 byte-identity bridge, exercised through
    the full TensorData path: a float32 root containing a value whose
    shortest text differs from its widened form (0.1) must render the
    widened float64 text — identical to the list path."""
    arr = np.array([0.1, -0.0, 3.4e38], dtype=np.float32)

    native = _manual_response(arr, "FP32")
    listed = _listed_response(arr.tolist(), "FP32", list(native.outputs[0].shape))

    # Internal context: the widening bridge (float32 -> float64) runs
    # INSIDE the native render path. A flagless dump already returns
    # Python floats (the widened form), so the token assertion below
    # would pass even without the bridge. Assert the dumped buffer is
    # float64 BEFORE the byte comparison.
    # Compact-float mode must be OFF BEFORE the dump: model_dump
    # reads the flag at dump time (True keeps the float32 root, False
    # runs the widening bridge), so a polluted process default would
    # fail the dtype assertion before this patch takes effect.
    import mlserver.codecs.json as _jsoncodec

    monkeypatch.setattr(_jsoncodec._CompactFloatsFlag, "_default", False)
    native_dumped = native.model_dump(
        exclude_unset=True, context={"_mlserver_internal_render": True}
    )
    native_data = native_dumped["outputs"][0]["data"]
    assert isinstance(native_data, np.ndarray), (
        "the native render did not fire — the widening bridge is on " "the native path"
    )
    assert (
        native_data.dtype == np.float64
    ), f"the widening bridge did not run: dtype={native_data.dtype}"
    native_bytes = encode_to_json_bytes(native_dumped)
    listed_bytes = encode_to_json_bytes(listed.model_dump(exclude_unset=True))
    assert native_bytes == listed_bytes
    # The widened form (0.1's float32 value as float64), not the
    # shortest float32 text "0.1"
    assert b"0.10000000149011612" in native_bytes
