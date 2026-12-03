"""Endpoint-level tests for the binary tensor extension.

Exercises the full HTTP application with ``rest_binary_tensor``
enabled — route composition, per-output negotiation, error mapping,
metrics accounting and header propagation.  Mirrors the httpx/ASGI
pattern of ``test_worker_body_errors.py``.
"""

from collections.abc import Callable, Generator
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from httpx import AsyncClient
import numpy as np
import orjson
import pytest

from mlserver.handlers import DataPlane, ModelRepositoryHandlers
from mlserver.model import MLModel
from mlserver.parallel.model import ParallelModel
from mlserver.rest.app import create_app
from mlserver.types import (
    InferenceResponse,
    Parameters,
    ResponseOutput,
    TensorData,
)

AppFactory = Callable[[bool], FastAPI]

# The sum model sums along axis 1: inputs are [batch, features].
INPUT_SHAPE = [1, 3]
INPUT_VALUES = [1.0, 2.0, 3.0]  # sum = 6.0


def _json_payload(outputs: list | None = None, parameters: dict | None = None):
    request: dict = {
        "inputs": [
            {
                "name": "input-0",
                "datatype": "FP32",
                "shape": INPUT_SHAPE,
                "data": INPUT_VALUES,
            }
        ]
    }
    if outputs is not None:
        request["outputs"] = outputs
    if parameters is not None:
        request["parameters"] = parameters
    return orjson.dumps(request)


def _framed_body(header: dict, payload: bytes = b"") -> tuple[bytes, int]:
    header_bytes = orjson.dumps(header)
    return header_bytes + payload, len(header_bytes)


def _binary_input_header(outputs: list | None = None, parameters: dict | None = None):
    tensor = np.array(INPUT_VALUES, dtype="<f4")
    header: dict = {
        "inputs": [
            {
                "name": "input-0",
                "datatype": "FP32",
                "shape": INPUT_SHAPE,
                "parameters": {"binary_data_size": tensor.nbytes},
            }
        ]
    }
    if outputs is not None:
        header["outputs"] = outputs
    if parameters is not None:
        header["parameters"] = parameters
    return _framed_body(header, tensor.tobytes())


async def _post_framed(client: AsyncClient, body: bytes, header_length: int):
    return await client.post(
        "/v2/models/sum-model/infer",
        content=body,
        headers={
            "Content-Type": "application/octet-stream",
            "Inference-Header-Content-Length": str(header_length),
        },
    )


async def _post_json(client: AsyncClient, payload: bytes):
    return await client.post(
        "/v2/models/sum-model/infer",
        content=payload,
        headers={"Content-Type": "application/json"},
    )


def _parse_framed(response) -> tuple[dict, bytes]:
    header_length = int(response.headers["inference-header-content-length"])
    return (
        orjson.loads(response.content[:header_length]),
        response.content[header_length:],
    )


@pytest.fixture
def binary_app(
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
    sum_model: MLModel,
) -> Generator[AppFactory, None, None]:
    """Non-parallel app for success-path tests (real inference happens)."""

    def factory(worker_json: bool) -> FastAPI:
        data_plane._settings.rest_worker_json = worker_json
        data_plane._settings.rest_binary_tensor = True
        return create_app(data_plane._settings, data_plane, model_repository_handlers)

    lookup = AsyncMock(return_value=sum_model)
    with patch.object(data_plane._model_registry, "get_model", lookup):
        yield factory


@pytest.fixture(params=[False, True], ids=["nonparallel", "parallel"])
def binary_error_app(
    request: pytest.FixtureRequest,
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
    sum_model: MLModel,
) -> Generator[AppFactory, None, None]:
    """App for error-path tests on both model forms (no inference happens)."""
    model = ParallelModel(sum_model, Mock()) if request.param else sum_model
    lookup = AsyncMock(return_value=model)

    def factory(worker_json: bool) -> FastAPI:
        data_plane._settings.rest_worker_json = worker_json
        data_plane._settings.rest_binary_tensor = True
        return create_app(data_plane._settings, data_plane, model_repository_handlers)

    with patch.object(data_plane._model_registry, "get_model", lookup):
        yield factory


class TestOutputNegotiation:
    """KServe per-output binary resolution through the HTTP app."""

    async def test_json_request_can_request_binary_outputs(self, binary_app):
        """KServe allows binary responses to JSON requests."""
        payload = _json_payload(
            outputs=[{"name": "total", "parameters": {"binary_data": True}}]
        )
        async with AsyncClient(app=binary_app(False), base_url="http://test") as client:
            response = await _post_json(client, payload)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        header, payload_bytes = _parse_framed(response)
        assert header["outputs"][0]["parameters"]["binary_data_size"] == 4
        assert np.frombuffer(payload_bytes, dtype="<f4") == 6.0

    async def test_framed_global_binary_without_explicit_outputs(self, binary_app):
        """binary_data_output=true with no outputs listed applies to all."""
        body, header_length = _binary_input_header(
            parameters={"binary_data_output": True}
        )
        async with AsyncClient(app=binary_app(False), base_url="http://test") as client:
            response = await _post_framed(client, body, header_length)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        header, _ = _parse_framed(response)
        assert header["outputs"][0]["parameters"]["binary_data_size"] == 4

    async def test_mixed_outputs_resolved_per_output(
        self, data_plane, model_repository_handlers, sum_model
    ):
        """One binary + one JSON output in a single framed response."""

        async def predict(payload):
            return InferenceResponse(
                model_name="sum-model",
                outputs=[
                    ResponseOutput(
                        name="a", datatype="FP32", shape=[1], data=TensorData([1.0])
                    ),
                    ResponseOutput(
                        name="b", datatype="FP32", shape=[1], data=TensorData([2.0])
                    ),
                ],
            )

        lookup = AsyncMock(return_value=sum_model)
        with patch.object(sum_model, "predict", AsyncMock(side_effect=predict)):
            with patch.object(data_plane._model_registry, "get_model", lookup):
                data_plane._settings.rest_worker_json = False
                data_plane._settings.rest_binary_tensor = True
                app = create_app(
                    data_plane._settings, data_plane, model_repository_handlers
                )
                payload = _json_payload(
                    outputs=[
                        {"name": "a", "parameters": {"binary_data": True}},
                        {"name": "b", "parameters": {"binary_data": False}},
                    ]
                )
                async with AsyncClient(app=app, base_url="http://test") as client:
                    response = await _post_json(client, payload)

        assert response.status_code == 200
        header, payload_bytes = _parse_framed(response)
        outputs = {o["name"]: o for o in header["outputs"]}
        assert outputs["a"]["parameters"]["binary_data_size"] == 4
        assert "binary_data_size" not in outputs["b"].get("parameters", {})
        assert outputs["b"]["data"] == [2.0]
        assert len(payload_bytes) == 4  # only the binary output's bytes

    async def test_unrepresentable_narrowing_is_structured_500(
        self, data_plane, model_repository_handlers, sum_model
    ):
        """A model output whose values cannot be represented under the
        declared datatype fails the negotiated binary response loudly:
        a structured 500, never a mistyped inline-JSON 200 (a binary
        client would read floats under an INT32 declaration)."""

        async def predict(payload):
            return InferenceResponse(
                model_name="sum-model",
                outputs=[
                    ResponseOutput(
                        name="a",
                        datatype="INT32",
                        shape=[2],
                        data=TensorData(root=np.array([1.5, 2.5], dtype=np.float64)),
                    )
                ],
            )

        lookup = AsyncMock(return_value=sum_model)
        with patch.object(sum_model, "predict", AsyncMock(side_effect=predict)):
            with patch.object(data_plane._model_registry, "get_model", lookup):
                data_plane._settings.rest_worker_json = False
                data_plane._settings.rest_binary_tensor = True
                app = create_app(
                    data_plane._settings, data_plane, model_repository_handlers
                )
                payload = _json_payload(
                    outputs=[{"name": "a", "parameters": {"binary_data": True}}]
                )
                async with AsyncClient(app=app, base_url="http://test") as client:
                    response = await _post_json(client, payload)

        assert response.status_code == 500
        assert "outside the destination range" in response.json()["detail"]

    async def test_all_json_explicit_outputs_return_plain_json(self, binary_app):
        """Explicitly all-JSON outputs must not produce an empty framed response."""
        payload = _json_payload(
            outputs=[{"name": "total", "parameters": {"binary_data": False}}]
        )
        async with AsyncClient(app=binary_app(False), base_url="http://test") as client:
            response = await _post_json(client, payload)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        assert "inference-header-content-length" not in response.headers
        assert response.json()["outputs"][0]["data"] == [6.0]

    async def test_default_json_response(self, binary_app):
        body, header_length = _binary_input_header()
        async with AsyncClient(app=binary_app(False), base_url="http://test") as client:
            response = await _post_framed(client, body, header_length)

        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/json"
        assert "inference-header-content-length" not in response.headers


class TestErrorMapping:
    """Malformed binary metadata gets 4xx, never 500."""

    @pytest.mark.parametrize(
        "header",
        [
            {"inputs": None},
            {"inputs": [42]},
            {"inputs": [{"shape": [1], "datatype": "FP32"}]},  # missing name
            {"inputs": [{"name": "x", "shape": ["a"], "datatype": "FP32"}]},
            {"inputs": [{"name": "x", "shape": [1], "datatype": [1]}]},
        ],
        ids=["null-inputs", "scalar-item", "missing-name", "bad-shape", "bad-datatype"],
    )
    async def test_malformed_metadata_is_400(self, binary_error_app, header):
        body, header_length = _framed_body(header, b"\x00" * 4)
        async with AsyncClient(
            app=binary_error_app(False), base_url="http://test"
        ) as client:
            response = await _post_framed(client, body, header_length)

        assert response.status_code == 400
        assert response.headers["content-type"] == "application/json"
        assert "detail" in response.json()

    async def test_malformed_gzip_is_400(self, binary_error_app):
        """Body-read errors keep the JSON 400 on the binary route too."""
        from gzip import compress

        async with AsyncClient(
            app=binary_error_app(False), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v2/models/sum-model/infer",
                content=compress(b"{}", mtime=0)[:-4],
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
            )

        assert response.status_code == 400
        assert response.json() == {"detail": "There was an error parsing the body"}

    async def test_text_plain_json_body_rejected(self, binary_error_app):
        """JSON-shaped text/plain bodies get the validation response."""
        async with AsyncClient(
            app=binary_error_app(False), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v2/models/sum-model/infer",
                content=_json_payload(),
                headers={"Content-Type": "text/plain"},
            )

        assert response.status_code == 422


class TestMetricsAccounting:
    async def test_single_accounting_per_request(self, binary_app, data_plane, mocker):
        spy = mocker.spy(DataPlane, "_infer_metrics")

        body, header_length = _binary_input_header(
            outputs=[{"name": "total", "parameters": {"binary_data": True}}]
        )
        async with AsyncClient(app=binary_app(False), base_url="http://test") as client:
            response = await _post_framed(client, body, header_length)

        assert response.status_code == 200
        assert spy.call_count == 1


@pytest.fixture
def header_app(
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
    sum_model: MLModel,
) -> Generator[FastAPI, None, None]:
    """Non-parallel app whose model sets response headers (CloudEvents-style)."""

    async def predict(payload):
        return InferenceResponse(
            model_name="sum-model",
            model_version="v1.2.3",
            outputs=[
                ResponseOutput(
                    name="total", datatype="FP32", shape=[1, 1], data=TensorData([6.0])
                )
            ],
            parameters=Parameters(
                headers={"x-model-result": "kept", "ce-id": "abc-123"}
            ),
        )

    lookup = AsyncMock(return_value=sum_model)
    with patch.object(sum_model, "predict", AsyncMock(side_effect=predict)):
        with patch.object(data_plane._model_registry, "get_model", lookup):
            data_plane._settings.rest_worker_json = False
            data_plane._settings.rest_binary_tensor = True
            yield create_app(
                data_plane._settings, data_plane, model_repository_handlers
            )


@pytest.fixture
def spoofing_header_app(
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
    sum_model: MLModel,
) -> Generator[FastAPI, None, None]:
    """Non-parallel app whose model echoes transport-owned headers."""

    async def predict(payload):
        return InferenceResponse(
            model_name="sum-model",
            model_version="v1.2.3",
            outputs=[
                ResponseOutput(
                    name="total", datatype="FP32", shape=[1, 1], data=TensorData([6.0])
                )
            ],
            parameters=Parameters(
                headers={
                    # Must not relabel the binary frame as JSON:
                    "content-type": "application/json",
                    # Must not fork the framing header into two values:
                    "inference-header-content-length": "bogus",
                    "content-length": "999",
                    # Model metadata survives:
                    "x-model-result": "kept",
                }
            ),
        )

    lookup = AsyncMock(return_value=sum_model)
    with patch.object(sum_model, "predict", AsyncMock(side_effect=predict)):
        with patch.object(data_plane._model_registry, "get_model", lookup):
            data_plane._settings.rest_worker_json = False
            data_plane._settings.rest_binary_tensor = True
            yield create_app(
                data_plane._settings, data_plane, model_repository_handlers
            )


class TestResponseHeaders:
    async def test_binary_response_preserves_model_headers(self, header_app):
        """Model/CloudEvents headers survive on binary responses."""
        body, header_length = _binary_input_header(
            outputs=[{"name": "total", "parameters": {"binary_data": True}}]
        )
        async with AsyncClient(app=header_app, base_url="http://test") as client:
            response = await _post_framed(client, body, header_length)

        assert response.status_code == 200
        assert response.headers["x-model-result"] == "kept"
        assert "abc-123" in response.headers["ce-id"]
        assert "inference-header-content-length" in response.headers
        # The internal headers representation must not leak into the
        # binary JSON header.
        header, _ = _parse_framed(response)
        assert "headers" not in (header.get("parameters") or {})

    async def test_model_cannot_override_transport_headers(self, spoofing_header_app):
        """Model-supplied transport headers (content-type, an echoed
        lowercase inference-header-content-length, content-length) are
        dropped: the binary frame keeps its octet-stream label, and the
        framing header has exactly one authoritative value."""
        body, header_length = _binary_input_header(
            outputs=[{"name": "total", "parameters": {"binary_data": True}}]
        )
        async with AsyncClient(
            app=spoofing_header_app, base_url="http://test"
        ) as client:
            response = await _post_framed(client, body, header_length)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        assert response.headers["x-model-result"] == "kept"
        # Exactly one framing header, carrying the real header length
        ihcl_values = response.headers.get_list("inference-header-content-length")
        assert len(ihcl_values) == 1
        header, binary = _parse_framed(response)
        assert ihcl_values == [str(len(response.content) - len(binary))]
        # Content-length describes the actual body, not the model's value
        assert response.headers["content-length"] == str(len(response.content))


class TestRouteComposition:
    async def test_all_json_overrides_under_true_default_return_plain_json(
        self, binary_app
    ):
        """Every output overriding binary_data=False returns plain JSON
        even when the request-wide default is True."""
        payload = _json_payload(
            outputs=[
                {"name": "total", "parameters": {"binary_data": False}},
                {"name": "extra", "parameters": {"binary_data": False}},
            ],
            parameters={"binary_data_output": True},
        )
        async with AsyncClient(app=binary_app(False), base_url="http://test") as client:
            response = await _post_json(client, payload)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        assert "inference-header-content-length" not in response.headers

    async def test_worker_json_path_preserved_for_json_bodies(self, binary_app, mocker):
        """With both settings on, JSON bodies keep the worker JSON path."""
        from mlserver.rest.worker import RawEndpoints

        spy = mocker.spy(RawEndpoints, "infer")
        app = binary_app(worker_json=True)

        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await _post_json(client, _json_payload())

        assert response.status_code == 200
        assert spy.call_count == 1

    async def test_worker_json_path_preserves_binary_negotiation(self, binary_app):
        """Binary-output negotiation survives the worker JSON composition."""
        app = binary_app(worker_json=True)
        payload = _json_payload(
            outputs=[{"name": "total", "parameters": {"binary_data": True}}]
        )
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await _post_json(client, payload)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        header, payload_bytes = _parse_framed(response)
        assert header["outputs"][0]["parameters"]["binary_data_size"] == 4
        assert np.frombuffer(payload_bytes, dtype="<f4") == 6.0

    async def test_worker_json_global_binary_output_negotiation(self, binary_app):
        """Request-wide binary_data_output also survives the composition."""
        app = binary_app(worker_json=True)
        payload = _json_payload(parameters={"binary_data_output": True})
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await _post_json(client, payload)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        header, _ = _parse_framed(response)
        assert header["outputs"][0]["parameters"]["binary_data_size"] == 4

    async def test_escaped_negotiation_key_composes_correctly(self, binary_app):
        """An escaped JSON key spelling still negotiates binary output."""
        app = binary_app(worker_json=True)
        payload = (
            b'{"inputs":[{"name":"input-0","datatype":"FP32","shape":[1,3],'
            b'"data":[1,2,3]}],"parameters":{"binary_\\u0064ata_output":true}}'
        )
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await _post_json(client, payload)

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        header, _ = _parse_framed(response)
        assert header["outputs"][0]["parameters"]["binary_data_size"] == 4

    async def test_worker_json_plain_requests_still_delegate(self, binary_app, mocker):
        """Requests without binary markers keep the worker JSON path."""
        from mlserver.rest.worker import RawEndpoints

        spy = mocker.spy(RawEndpoints, "infer")
        app = binary_app(worker_json=True)

        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await _post_json(client, _json_payload())

        assert response.status_code == 200
        assert spy.call_count == 1

    async def test_binary_frames_take_binary_path_with_worker_json(
        self, binary_app, mocker
    ):
        from mlserver.rest.worker import RawEndpoints

        spy = mocker.spy(RawEndpoints, "infer")
        app = binary_app(worker_json=True)

        body, header_length = _binary_input_header()
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await _post_framed(client, body, header_length)

        assert response.status_code == 200
        # The binary frame bypasses the worker JSON path entirely.
        assert spy.call_count == 0


class TestBatchingCompatibility:
    def test_array_inputs_restored_before_list_batching(
        self, data_plane: DataPlane, sum_model: MLModel
    ):
        """A batched model must never see ndarray-backed inputs."""
        from mlserver.types import InferenceRequest, RequestInput

        tensor = np.arange(4, dtype="<f4").reshape(2, 2)
        payload = InferenceRequest(
            inputs=[
                RequestInput(
                    name="input-0",
                    datatype="FP32",
                    shape=[2, 2],
                    data=TensorData(tensor.reshape(-1)),
                )
            ]
        )

        model = Mock(spec=sum_model)
        # A batcher actually installs under this configuration
        # (max_batch_size > 1 AND max_batch_time > 0 — load_batching's
        # condition, which the restore gate matches exactly).
        model.settings.max_batch_size = 2
        model.settings.max_batch_time = 0.1

        data_plane._settings.grpc_raw_input_buffers = False
        data_plane._prepare_payload(payload, model)

        restored = getattr(payload.inputs[0].data, "root", payload.inputs[0].data)
        assert not isinstance(restored, np.ndarray)
        assert list(restored) == list(tensor.reshape(-1))

    def test_unbatched_models_keep_array_inputs(
        self, data_plane: DataPlane, sum_model: MLModel
    ):
        """Without batching, the compact representation is preserved."""
        from mlserver.types import InferenceRequest, RequestInput

        tensor = np.arange(4, dtype="<f4")
        payload = InferenceRequest(
            inputs=[
                RequestInput(
                    name="input-0",
                    datatype="FP32",
                    shape=[4],
                    data=TensorData(tensor),
                )
            ]
        )

        model = Mock(spec=sum_model)
        model.settings.max_batch_size = 0
        model.settings.max_batch_time = 0

        data_plane._settings.grpc_raw_input_buffers = False
        data_plane._prepare_payload(payload, model)

        restored = getattr(payload.inputs[0].data, "root", payload.inputs[0].data)
        assert isinstance(restored, np.ndarray)


def test_inline_json_data_compact_mode_excludes_masked_and_strided():
    """The compact inline FP32 path must keep masked arrays on the
    list rendering (the native renderer accepts only the base ndarray
    class, and tolist preserves masked entries as null) and must
    normalize strided buffers to contiguous before the native
    rendering (orjson rejects non-contiguous arrays)."""
    import numpy as np

    from mlserver.codecs.json import (
        json_compact_floats_enabled,
        set_json_compact_floats,
    )
    from mlserver.rest.binary import _inline_json_data

    masked = np.ma.masked_array(
        [1.0, 2.0, 3.0], mask=[False, True, False], dtype=np.float32
    )
    strided = np.arange(6, dtype=np.float32)[::2]

    # Save the incoming flag: force-disabling on cleanup would flip
    # the setting for every later test when it was already enabled.
    incoming_compact = json_compact_floats_enabled()
    set_json_compact_floats(True)  # normally set at MLServer bootstrap
    try:
        # Masked: the list path — masked entries render as null
        masked_result = _inline_json_data(masked)
        assert masked_result == [1.0, None, 3.0], masked_result

        # Strided: renders natively (normalized to contiguous)
        strided_result = _inline_json_data(strided)
        assert strided_result.flags.c_contiguous, strided_result.flags
        np.testing.assert_array_equal(strided_result, [0.0, 2.0, 4.0])
    finally:
        set_json_compact_floats(incoming_compact)


def test_inline_json_data_compact_mode_preserves_matrix_shape():
    """The compact inline FP32 path must render an ndarray subclass
    (e.g. np.matrix) with the same shape as the plain JSON path: the
    subclass keeps its dimensional rules through reshape (a matrix
    reshapes to (1, N)), so stripping the subclass first would
    flatten it — a wire difference between the two paths."""
    import numpy as np
    import orjson

    from mlserver.codecs.json import (
        json_compact_floats_enabled,
        set_json_compact_floats,
    )
    from mlserver.rest.binary import _inline_json_data
    from mlserver.types import TensorData

    matrix = np.matrix([[1.1, 2.2]], dtype=np.float32)

    incoming_compact = json_compact_floats_enabled()
    set_json_compact_floats(True)  # normally set at MLServer bootstrap
    try:
        inline = _inline_json_data(matrix)
        # The plain JSON path's rendering: the TensorData serializer's
        # native branch (INTERNAL render — the orjson serving path
        # that _inline_json_data's contract mirrors). A public dump
        # takes the list path (widened), which is a different path
        # than the inline compact rendering.
        serialized = TensorData(root=matrix).model_dump(
            exclude_unset=True, context={"_mlserver_internal_render": True}
        )
        option = orjson.OPT_SERIALIZE_NUMPY
        assert orjson.dumps(inline, option=option) == orjson.dumps(
            serialized, option=option
        ), (
            "the compact inline rendering diverged from the plain "
            "JSON path for an ndarray subclass root"
        )
    finally:
        set_json_compact_floats(incoming_compact)


def test_encode_output_bytes_integer_narrowing_packs_or_refuses():
    """A wider integer array under a narrower integer declaration
    keeps the binary chunk when every value fits (the pre-change
    struct path packed it) and refuses only when a value would wrap —
    the wire format must not silently change for lossless values."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    fits = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[1],
        data=TensorData(root=np.array([7], dtype=np.int64)),
    )
    packed = _encode_output_bytes(fits)
    assert packed == np.array([7], dtype="<i4").tobytes(), packed

    wraps = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[1],
        data=TensorData(root=np.array([2**40], dtype=np.int64)),
    )
    # An unprovable narrowing raises (surfaced as a structured 500 at
    # the endpoint): silently downgrading the negotiated binary output
    # to inline JSON would emit values that do not match the declared
    # datatype — protocol-invalid for binary clients.
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(wraps)

    # Cross-kind narrowing (float to integer) can never be proven
    # lossless — the same structured refusal, not a mistyped fallback
    cross_kind = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[2],
        data=TensorData(root=np.array([1.5, 2.5], dtype=np.float64)),
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(cross_kind)

    # A LIST root keeps the pre-change np.asarray semantics (the
    # truncating conversion the list path always performed) — only
    # ndarray roots carry the checked refusal.
    list_root = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[2],
        data=TensorData(root=[1.5, 2.5]),
    )
    assert _encode_output_bytes(list_root) == np.array([1, 2], dtype="<i4").tobytes()

    empty = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[0],
        data=TensorData(root=np.array([], dtype=np.int64)),
    )
    assert _encode_output_bytes(empty) == b""

    # BOOL declarations key on the DATATYPE STRING (the storage dtype
    # is int8, indistinguishable from INT8 by dtype): only exact 0/1
    # values pack — a nonzero byte other than 1 is not a valid V2
    # BOOL wire value (gRPC raw canonicalises; the binary path
    # refuses).
    bool_fits = ResponseOutput(
        name="o",
        datatype="BOOL",
        shape=[2],
        data=TensorData(root=np.array([0, 1], dtype=np.int64)),
    )
    assert _encode_output_bytes(bool_fits) == bytes([0, 1])

    bool_noncanonical = ResponseOutput(
        name="o",
        datatype="BOOL",
        shape=[2],
        data=TensorData(root=np.array([0, 2], dtype=np.int64)),
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(bool_noncanonical)


def test_encode_output_bytes_lossless_float_narrowing():
    """A wider FLOAT array under a narrower float declaration keeps
    the binary chunk — the declared datatype's representation IS the
    contract (the pre-change struct path performed the same cast,
    and the list-backed path's np.asarray does too). Only cross-kind
    narrowing (float to integer) and integer overflow refuse."""
    import numpy as np

    from mlserver.rest.binary import _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    fits = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[1],
        data=TensorData(root=np.array([0.5], dtype=np.float64)),
    )
    packed = _encode_output_bytes(fits)
    assert packed == np.array([0.5], dtype="<f4").tobytes(), packed

    # A lossy float also packs: the FP32 rounding is the declared
    # datatype's contract, not data corruption
    lossy = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[1],
        data=TensorData(root=np.array([1 + 2**-30], dtype=np.float64)),
    )
    packed_lossy = _encode_output_bytes(lossy)
    assert packed_lossy is not None, (
        "same-kind float narrowing must keep the binary chunk — "
        "the pre-change and the list-backed path both performed "
        "the cast"
    )
    assert (
        packed_lossy == np.array([1 + 2**-30], dtype="<f4").tobytes()
    ), "the packed value is the FP32 rounding"

    nan_value = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[1],
        data=TensorData(root=np.array([np.nan], dtype=np.float64)),
    )
    # NaN round-trips as NaN — the pre-change struct path packed it
    assert _encode_output_bytes(nan_value) == np.array([np.nan], dtype="<f4").tobytes()


def test_encode_output_bytes_numeric_object_array_packs_or_refuses():
    """A custom runtime can build values into an object-dtype array:
    numeric elements validate by VALUE and pack exactly as the
    pre-change astype path did; non-numeric and unrepresentable
    values keep the structured refusal."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    # numeric object elements: packed (master parity)
    assert _encode_output_bytes(out("INT8", np.array([7], dtype=object))) == b"\x07"
    assert _encode_output_bytes(out("FP32", np.array([1.5], dtype=object))) == (
        np.array([1.5], dtype="<f4").tobytes()
    )
    # exact 0/1 under BOOL: packed
    assert _encode_output_bytes(out("BOOL", np.array([1], dtype=object))) == b"\x01"

    # unrepresentable: refused
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT8", np.array([300], dtype=object)))
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT8", np.array([1.5], dtype=object)))

    # non-numeric elements: refused
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT8", np.array(["x"], dtype=object)))


def test_encode_output_bytes_object_array_rework_edge_cases():
    """The value-based object-array validation covers the round-11
    rework: bools pack as 0/1 under BOOL, integers beyond int64 pack
    under FP32 (no int64 staging overflow), mixed int/float arrays
    check integer exactness BEFORE the float promotion, and integers
    beyond the destination float's range refuse with the structured
    error (not an unhandled OverflowError)."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o",
            datatype=datatype,
            shape=[len(root) if hasattr(root, "__len__") else 1],
            data=TensorData(root=root),
        )

    # F9: bool under BOOL packs (master parity)
    assert _encode_output_bytes(out("BOOL", np.array([True], dtype=object))) == b"\x01"
    assert _encode_output_bytes(out("BOOL", np.array([False], dtype=object))) == b"\x00"

    # F10: 2^63 under FP32 packs (no int64 staging overflow)
    packed = _encode_output_bytes(out("FP32", np.array([2**63], dtype=object)))
    assert packed == np.array([float(2**63)], dtype="<f4").tobytes()

    # F11: mixed [2^24+1, 0.5] under FP32 refuses (integer not exactly
    # representable — the per-element check catches it before promotion)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([2**24 + 1, 0.5], dtype=object)))

    # OverflowError guard: 10^400 under FP32 refuses with the
    # structured error, not an unhandled OverflowError
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([10**400], dtype=object)))

    # Sanity: exactly-representable integers still pack
    assert (
        _encode_output_bytes(out("FP32", np.array([7, 0.5], dtype=object)))
        == np.array([7.0, 0.5], dtype="<f4").tobytes()
    )


def test_encode_output_bytes_object_integer_beyond_float53_refuses():
    """A Python integer beyond float64's exact range (2^53 + 1) under
    FP32 must refuse: the float64 comparison would round BOTH sides
    to 2^53 and mask the mismatch. The int() comparison catches it."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    # 2^53 + 1 is not exactly representable in float32 (or float64)
    out = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[1],
        data=TensorData(root=np.array([2**53 + 1], dtype=object)),
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out)

    # The SAME integer inside a mixed object array: the per-element
    # integer check must fire BEFORE the same-kind float promotion of
    # the 0.5 peer (the promotion path alone would round the
    # comparison on both sides and pack the changed value).
    out_mixed = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[2],
        data=TensorData(root=np.array([2**53 + 1, 0.5], dtype=object)),
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out_mixed)

    # 2^63 + 1 under FP32: beyond float32's exact range and NOT
    # exactly representable in float64 either — refuses rather than
    # packing the float64-rounded 2^63.
    out_63 = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[1],
        data=TensorData(root=np.array([2**63 + 1], dtype=object)),
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out_63)

    # 2^53 IS exactly representable in float64 (but not float32 —
    # float32 has only 24 mantissa bits, so it rounds)
    out2 = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[1],
        data=TensorData(root=np.array([2**24], dtype=object)),
    )
    assert _encode_output_bytes(out2) is not None

    # An exactly representable large integer inside a mixed object
    # array still packs alongside its float peer.
    out_mixed_ok = ResponseOutput(
        name="o",
        datatype="FP32",
        shape=[2],
        data=TensorData(root=np.array([2**24, 0.5], dtype=object)),
    )
    assert (
        _encode_output_bytes(out_mixed_ok)
        == np.array([float(2**24), 0.5], dtype="<f4").tobytes()
    )
