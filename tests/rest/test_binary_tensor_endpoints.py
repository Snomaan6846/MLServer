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
        declared datatype follows the pre-change astype contract for
        FLOAT sources under integer declarations: the cast packs
        (an FP64 1.5 under INT32 packs as 1, exactly as the
        pre-change path did — byte parity with the plain-JSON path's
        clients). INTEGER sources under float declarations keep the
        exactness refusal (a value that rounds is refused as a
        structured 500, never packed as corrupted bytes)."""

        async def predict(payload):
            return InferenceResponse(
                model_name="sum-model",
                outputs=[
                    ResponseOutput(
                        name="a",
                        datatype="FP32",
                        shape=[2],
                        data=TensorData(
                            root=np.array([2**24 + 1, 2**24 + 2], dtype=np.int64)
                        ),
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

        # Strided: renders natively (normalized to contiguous) — the
        # compact root embeds as a pre-serialized orjson.Fragment
        # (the only array the header's native reader ever sees);
        # its bytes are the array's own compact rendering
        strided_result = _inline_json_data(strided)
        assert orjson.dumps(strided_result) == b"[0.0,2.0,4.0]", strided_result
    finally:
        set_json_compact_floats(incoming_compact)


def test_inline_json_data_compact_mode_preserves_matrix_shape():
    """An ndarray subclass (e.g. np.matrix) takes the tolist() element
    loop, NOT the compact native path (which is exact-base-class only,
    matching the unary renderer's is_native_eligible). The values must
    match the unary REST JSON render — both produce the subclass's own
    tolist() output (widened), never the compact base-storage read."""
    import numpy as np

    from mlserver.codecs.json import (
        json_compact_floats_enabled,
        set_json_compact_floats,
    )
    from mlserver.rest.binary import _inline_json_data
    from mlserver.rest.utils import encode_inference_response_bytes
    from mlserver.types import InferenceResponse, Parameters, ResponseOutput, TensorData
    from mlserver.utils import extract_headers

    matrix = np.matrix([[1.1, 2.2]], dtype=np.float32)

    incoming_compact = json_compact_floats_enabled()
    set_json_compact_floats(True)
    try:
        inline = _inline_json_data(matrix)

        # The unary renderer's actual output for the same matrix:
        # is_native_eligible excludes matrix (not exact ndarray)
        # → model_dump(mode="json") calls the subclass's tolist()
        # → widened Python floats, 2-D shape preserved
        response = InferenceResponse(
            model_name="m",
            id="matrix-shape",
            outputs=[
                ResponseOutput(
                    name="o",
                    datatype="FP32",
                    shape=[1, 2],
                    data=TensorData(root=matrix),
                )
            ],
        )
        response.parameters = Parameters(headers={"Ce-Id": "ms"})
        extract_headers(response)

        unary_body = encode_inference_response_bytes(response)
        # Extract just the "data" value from the unary output
        import json as json_mod

        unary_data = json_mod.loads(unary_body)["outputs"][0]["data"]
        # The inline must produce the SAME values as the unary renderer
        assert inline == unary_data, (
            f"inline={inline!r} differs from unary={unary_data!r} — "
            "the binary inline must match the unary REST JSON "
            "renderer for ndarray subclass roots"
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

    # Cross-kind narrowing (float to integer) follows the pre-change
    # astype contract: the cast packs (1.5 under INT32 packs as 1,
    # exactly as the pre-change path did — the declared datatype's
    # conversion is the wire contract)
    cross_kind = ResponseOutput(
        name="o",
        datatype="INT32",
        shape=[2],
        data=TensorData(root=np.array([1.5, 2.5], dtype=np.float64)),
    )
    assert _encode_output_bytes(cross_kind) == np.array([1, 2], dtype="<i4").tobytes()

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

    # bool under BOOL packs (master parity)
    assert _encode_output_bytes(out("BOOL", np.array([True], dtype=object))) == b"\x01"
    assert _encode_output_bytes(out("BOOL", np.array([False], dtype=object))) == b"\x00"

    # 2^63 under FP32 packs (no int64 staging overflow)
    packed = _encode_output_bytes(out("FP32", np.array([2**63], dtype=object)))
    assert packed == np.array([float(2**63)], dtype="<f4").tobytes()

    # mixed [2^24+1, 0.5] under FP32 refuses (integer not exactly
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


def test_encode_output_bytes_integer_beyond_float_range_refuses():
    """An integer beyond the destination float's range (int32 -2**31
    under FP16) casts to an infinity, and the invalid cast BACK wraps
    to an extreme integer that equals the original value — the
    round-trip alone cannot detect it. The finiteness check on the
    intermediate refuses the packing; finite exact values (32768
    under FP16) keep packing."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    out = ResponseOutput(
        name="o",
        datatype="FP16",
        shape=[1],
        data=TensorData(root=np.array([-2147483648], dtype=np.int32)),
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out)

    # The positive extreme too: int32 2**31 - 1 overflows float16.
    out_pos = ResponseOutput(
        name="o",
        datatype="FP16",
        shape=[1],
        data=TensorData(root=np.array([2147483647], dtype=np.int32)),
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out_pos)

    # A finite exactly-representable integer still packs (32768 is
    # float16-exact: 2**15).
    out_exact = ResponseOutput(
        name="o",
        datatype="FP16",
        shape=[1],
        data=TensorData(root=np.array([32768], dtype=np.int32)),
    )
    assert _encode_output_bytes(out_exact) == np.array([32768.0], dtype="<f2").tobytes()


def test_encode_output_bytes_object_integral_float_roundtrip():
    """An exactly integral float in an object array packs under an
    integer declaration (the pre-change astype packed it, and the
    typed-array cross-kind rule accepts it by value) — the object
    check must not reject by TYPE what the value proves lossless.
    Non-integral floats keep refusing: the cast would drop
    information."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    # exactly integral float under INT: packs, same as a typed array
    packed = _encode_output_bytes(out("INT8", np.array([7.0], dtype=object)))
    assert packed == b"\x07"
    assert (
        _encode_output_bytes(out("INT8", np.array([7.0], dtype=np.float64))) == b"\x07"
    )

    # exact float forms of BOOL's 0/1 pack (the pre-change astype did)
    assert _encode_output_bytes(out("BOOL", np.array([1.0], dtype=object))) == b"\x01"
    assert _encode_output_bytes(out("BOOL", np.array([0.0], dtype=object))) == b"\x00"

    # non-integral / non-0-1 floats keep refusing
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT8", np.array([7.5], dtype=object)))
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("BOOL", np.array([0.5], dtype=object)))


def test_encode_output_bytes_finite_overflow_refuses():
    """A FINITE float beyond the destination float's range (FP64 1e300
    under FP32) overflows to an infinity the model never produced —
    refuse that provable corruption. A source infinity or NaN is
    faithful and keeps packing; finite roundings keep packing."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([1e300], dtype=np.float64)))
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP16", np.array([1e10], dtype=np.float64)))

    # a source infinity the model produced is faithful
    assert _encode_output_bytes(out("FP32", np.array([np.inf], dtype=np.float64))) == (
        np.array([np.inf], dtype="<f4").tobytes()
    )
    # finite roundings and same-width values keep packing
    assert _encode_output_bytes(out("FP32", np.array([0.1], dtype=np.float64))) == (
        np.array([0.1], dtype="<f4").tobytes()
    )
    assert _encode_output_bytes(out("FP64", np.array([1e300], dtype=np.float64)))


def test_inline_json_elements_convert_numpy_scalars():
    """A loose NumPy scalar in an inline JSON list converts to its
    Python value, matching the plain-JSON path's json-mode scalar
    conversion — orjson's OPT_SERIALIZE_NUMPY would otherwise render
    the scalar's shortest form (np.float32(0.1) as 0.1) even with
    compact floats off, diverging from the plain path's widened
    0.10000000149011612."""
    import numpy as np

    from mlserver.rest.binary import _inline_json_data

    result = _inline_json_data([np.float32(0.1), "x"])
    assert result == [0.10000000149011612, "x"], result
    assert isinstance(result[0], float), type(result[0]).__name__

    # nested lists recurse through the same conversion
    nested = _inline_json_data([[np.float32(0.1)], [np.int64(5)]])
    assert nested == [[0.10000000149011612], [5]], nested


def test_encode_output_bytes_object_edge_matrix():
    """The round-16 object-array edge set: an ndarray SUBCLASS (a
    matrix) flattens to its element sequence (not a nested list); an
    exact Decimal is a lossless numeric value (a fractional one stays
    refused); a finite object float beyond the destination's range
    refuses (the same overflow rule the typed-array check applies)."""
    import numpy as np
    from decimal import Decimal

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    # matrix subclass flattens to the element sequence
    assert _encode_output_bytes(out("INT32", np.matrix([[7]], dtype=object))) == (
        np.array([7], dtype="<i4").tobytes()
    )
    # exact Decimal packs; fractional refuses
    assert (
        _encode_output_bytes(out("INT32", np.array([Decimal(7)], dtype=object)))
        == np.array([7], dtype="<i4").tobytes()
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT32", np.array([Decimal("7.5")], dtype=object)))
    # finite object float beyond FP32 range refuses
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([1e300], dtype=object)))
    # a representable object float keeps packing
    assert _encode_output_bytes(out("FP32", np.array([0.1], dtype=object))) == (
        np.array([0.1], dtype="<f4").tobytes()
    )


def test_encode_output_bytes_object_decimal_overflow():
    """A finite Decimal beyond the destination float's range refuses
    : the float-overflow rule applies to Decimal elements alike —
     Decimal("1e400") under FP32 casts to infinity, the same corruption
     a finite float (1e300) is refused for. In-range and rounding
     Decimals pack under the same rules as floats."""
    import numpy as np
    from decimal import Decimal

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    # finite Decimal overflowing FP32: refuse, do not pack +inf
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([Decimal("1e400")], dtype=object)))
    # the finite float overflow still refuses (the existing rule)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([1e300], dtype=object)))
    # the finite DECIMAL overflow refuses identically
    # (the same value a rejected Python float carries)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([Decimal("1e300")], dtype=object)))
    # in-range and rounding Decimals pack under the float rules
    assert (
        _encode_output_bytes(out("FP32", np.array([Decimal(7)], dtype=object)))
        == np.array([7.0], dtype="<f4").tobytes()
    )
    assert (
        _encode_output_bytes(out("FP32", np.array([Decimal("0.5")], dtype=object)))
        == np.array([0.5], dtype="<f4").tobytes()
    )


def test_inline_json_header_rejects_unvetted_ndarray():
    """The header dump carries no NumPy option: the compact FP32
    root embeds as a pre-serialized orjson.Fragment — the only array
    the native reader ever sees (normalized for alignment, contiguity
    and byte order first). An ndarray nested anywhere else (a dict
    value inside the data root) fails the dump with TypeError — the
    pre-change failure mode — instead of an unaligned native read
    (orjson's Rust slice construction checks no alignment; undefined
    behaviour on strict-alignment platforms). Both compact-floats
    settings refuse."""
    import json as _json

    import numpy as np
    import orjson

    from mlserver.codecs.json import (
        json_compact_floats_enabled,
        set_json_compact_floats,
    )
    from mlserver.rest.binary import _inline_json_data, encode_binary_response
    from mlserver.types import InferenceResponse, ResponseOutput, TensorData

    # a byte-offset view into a larger buffer: not aligned
    unaligned = np.zeros(9, dtype=np.uint8)[1:5].view(np.float32)
    assert not unaligned.flags.aligned

    def response():
        return InferenceResponse(
            model_name="m",
            outputs=[
                ResponseOutput(
                    name="o",
                    datatype="FP32",
                    shape=[1],
                    data=TensorData.model_construct(root=[{"x": unaligned}]),
                )
            ],
        )

    incoming = json_compact_floats_enabled()
    try:
        for compact in (False, True):
            set_json_compact_floats(compact)
            with pytest.raises(TypeError):
                encode_binary_response(response(), default_binary=False)

        # the compact ROOT still renders: normalized, embedded as a
        # Fragment, byte-identical to the array's own native dump
        set_json_compact_floats(True)
        root = np.array([1.1, 2.2, 3.3], dtype=np.float32)
        resp = InferenceResponse(
            model_name="m",
            outputs=[
                ResponseOutput(
                    name="o",
                    datatype="FP32",
                    shape=[3],
                    data=TensorData.model_construct(root=root),
                )
            ],
        )
        body, hlen = encode_binary_response(resp, default_binary=False)
        header = _json.loads(body[:hlen])
        assert header["outputs"][0]["data"] == [1.1, 2.2, 3.3]
        inline = _inline_json_data(root)
        assert orjson.dumps(inline) == orjson.dumps(
            root, option=orjson.OPT_SERIALIZE_NUMPY
        )
    finally:
        set_json_compact_floats(incoming)


def test_encode_output_bytes_object_longdouble():
    """Exactly representable NumPy extended-precision scalars pack
    : np.longdouble's .item() stays a NumPy scalar
     (Python has no float128), so the object branch's type filter
     refused it outright — the pre-change astype cast packed
     np.longdouble("7") under INT32. Integrality is checked in the
     ORIGINAL precision (np.floor, never a Python-float coercion);
     fractional values stay refused, and the floating-destination
     overflow rule (finite source casting to infinity refuses) applies
     to longdoubles alike."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    # exactly representable integral longdouble packs under INT32
    assert (
        _encode_output_bytes(out("INT32", np.array([np.longdouble("7")], dtype=object)))
        == np.array([7], dtype="<i4").tobytes()
    )
    # fractional refuses (the cast would drop information)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out("INT32", np.array([np.longdouble("7.5")], dtype=object))
        )
    # non-finite refuses STRUCTURED (an infinity equals its own floor;
    # int(v) raised a raw OverflowError bypassing the mapping)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out("INT32", np.array([np.longdouble("inf")], dtype=object))
        )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out("INT32", np.array([np.longdouble("-inf")], dtype=object))
        )
    # a finite longdouble beyond FP32's range refuses (overflow rule;
    # 1e40 is finite in 80-bit extended precision, inf in float32)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out("FP32", np.array([np.longdouble("1e40")], dtype=object))
        )
    # in-range under FP32 packs
    assert (
        _encode_output_bytes(
            out("FP32", np.array([np.longdouble("0.5")], dtype=object))
        )
        == np.array([0.5], dtype="<f4").tobytes()
    )


def test_encode_output_bytes_object_nonfinite_decimal():
    """A non-finite Decimal under an integer declaration refuses with
    the STRUCTURED error: Decimal("Infinity") equals its
    own to_integral_value() (the integrality check passed), and int(v)
    then raised a raw OverflowError that bypassed the
    BinaryTensorError mapping — an unhandled 500 where the contract
    promises a structured destination-range refusal. Decimal("7")
    still packs; Decimal("7.5") still refuses."""
    import numpy as np
    from decimal import Decimal

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out("INT32", np.array([Decimal("Infinity")], dtype=object))
        )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out("INT32", np.array([Decimal("-Infinity")], dtype=object))
        )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT32", np.array([Decimal("NaN")], dtype=object)))
    # keepers
    assert (
        _encode_output_bytes(out("INT32", np.array([Decimal(7)], dtype=object)))
        == np.array([7], dtype="<i4").tobytes()
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT32", np.array([Decimal("7.5")], dtype=object)))


def test_encode_output_bytes_masked_bool_fill_bytes():
    """BOOL packing must never emit a byte for a masked entry
    :
     MaskedArray.tobytes writes the FILL VALUE at masked positions —
     a masked int64's default fill 999999 emitted byte 63 (violating
     the 0/1 wire contract), and an object array's default fill cannot
     even convert. A fill that happens to emit 0/1 is STILL unframable:
     a masked entry is not that value — the output falls back to
     inline JSON, where masked entries render as null. Unmasked arrays
     are unaffected."""
    import numpy as np

    from mlserver.rest.binary import _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(root):
        return ResponseOutput(
            name="o", datatype="BOOL", shape=[2], data=TensorData(root=root)
        )

    # typed path: the default fill (999999) emits byte 63 — unframable
    assert (
        _encode_output_bytes(
            out(np.ma.masked_array([0, 1], mask=[True, False], dtype=np.int64))
        )
        is None
    )
    # object path: the default fill ('?') cannot convert — unframable
    assert (
        _encode_output_bytes(
            out(np.ma.masked_array(np.array([0, 1], dtype=object), mask=[True, False]))
        )
        is None
    )
    # a fill that happens to emit 0/1 is STILL unframable: a masked
    # entry is not 1 — the inline JSON fallback renders it as null
    assert (
        _encode_output_bytes(
            out(
                np.ma.masked_array(
                    [0, 1], mask=[True, False], dtype=np.int64, fill_value=1
                )
            )
        )
        is None
    )
    # unmasked arrays are unaffected
    assert _encode_output_bytes(
        out(np.ma.masked_array([0, 1], mask=[False, False], dtype=np.int64))
    ) == bytes([0, 1])


def test_inline_json_root_numpy_scalar_converts():
    """A loose NumPy scalar as an inline-JSON ROOT converts to its
    Python value — the same conversion list ELEMENTS
    get: np.float32(0.1) renders the plain-JSON path's widened
    0.10000000149011612, not the native reader's short 0.1 and not a
    header-dump failure (the dump carries no NumPy option). The
    compact FP32 ndarray root path is unchanged."""
    import json as _json

    import numpy as np

    from mlserver.codecs.json import (
        json_compact_floats_enabled,
        set_json_compact_floats,
    )
    from mlserver.rest.binary import encode_binary_response
    from mlserver.types import InferenceResponse, ResponseOutput, TensorData

    def resp(root):
        return InferenceResponse(
            model_name="m",
            outputs=[
                ResponseOutput(
                    name="o",
                    datatype="FP32",
                    shape=[1],
                    data=TensorData.model_construct(root=root),
                )
            ],
        )

    incoming = json_compact_floats_enabled()
    try:
        for compact in (False, True):
            set_json_compact_floats(compact)
            body, hlen = encode_binary_response(
                resp(np.float32(0.1)), default_binary=False
            )
            header = _json.loads(body[:hlen])
            # the scalar conversion is independent of the compact
            # opt-in (a scalar ROOT is not the compact ndarray path)
            assert header["outputs"][0]["data"] == 0.10000000149011612, header

        # the compact FP32 ndarray root path is unchanged (Fragment)
        arr = np.array([1.1, 2.2, 3.3], dtype=np.float32)
        body, hlen = encode_binary_response(resp(arr), default_binary=False)
        header = _json.loads(body[:hlen])
        assert header["outputs"][0]["data"] == [1.1, 2.2, 3.3], header
    finally:
        set_json_compact_floats(incoming)


def test_encode_output_bytes_masked_matrix():
    """The unified masked-array contract:
    a masked entry never emits a byte that misrepresents it as valid
    data. FLOATING destinations take NaN — the missing-signal the
    list path (None -> nan) and the gRPC raw path already emit.
    Integer and BOOL destinations have no faithful byte — the output
    falls back to inline JSON, where masked entries render as null
    (what the plain-JSON path serves for the same response). The
    pre-change path wrote the np.ma FILL VALUE on the wire (1e20 for
    floats, 999999 for int32 — plausible-looking valid data; byte 63
    for bool — violating the 0/1 contract). Unmasked arrays keep the
    fast path byte-for-byte (the guard is a single isinstance)."""
    import json as _json
    import struct as _struct

    import numpy as np

    from mlserver.rest.binary import (
        BinaryTensorError,
        _encode_output_bytes,
        encode_binary_response,
    )
    from mlserver.types import InferenceResponse, ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[2], data=TensorData(root=root)
        )

    # --- floating destinations: NaN (all width combinations) --------
    for datatype, src_dtype, fmt in (
        ("FP32", np.float32, "<2f"),
        ("FP32", np.float64, "<2f"),
        ("FP64", np.float64, "<2d"),
    ):
        masked = np.ma.masked_array([1.5, 2.5], mask=[True, False], dtype=src_dtype)
        raw = _encode_output_bytes(out(datatype, masked))
        assert raw is not None, (datatype, src_dtype)
        values = _struct.unpack(fmt, raw)
        assert np.isnan(values[0]) and values[1] == 2.5, (datatype, values)

    # NaN bytes match the LIST path's rendering (cross-path parity)
    list_raw = _encode_output_bytes(out("FP32", [None, 2.5]))
    masked_raw = _encode_output_bytes(
        out(
            "FP32", np.ma.masked_array([1.5, 2.5], mask=[True, False], dtype=np.float32)
        )
    )
    assert masked_raw == list_raw, (masked_raw, list_raw)

    # --- integer destinations: no faithful byte — inline fallback ---
    for src_dtype in (np.int32, np.int64):
        masked = np.ma.masked_array([7, 8], mask=[True, False], dtype=src_dtype)
        assert _encode_output_bytes(out("INT32", masked)) is None, src_dtype

    # --- BOOL destinations: no faithful byte — inline fallback ------
    for src_dtype in (np.bool_, np.int64):
        masked = np.ma.masked_array([1, 0], mask=[True, False], dtype=src_dtype)
        assert _encode_output_bytes(out("BOOL", masked)) is None, src_dtype

    # --- unmasked arrays: the fast path is untouched ----------------
    assert _encode_output_bytes(out("FP32", np.array([1.5, 2.5], np.float32))) == (
        np.array([1.5, 2.5], dtype="<f4").tobytes()
    )
    assert _encode_output_bytes(out("INT32", np.array([7, 8], np.int32))) == (
        np.array([7, 8], dtype="<i4").tobytes()
    )
    assert _encode_output_bytes(out("BOOL", np.array([1, 0], np.bool_))) == bytes(
        [1, 0]
    )

    # --- all-masked arrays skip (vacuous) narrowing validation: the
    # masked contract owns them (the base
    # raised where the fallback was required)
    assert (
        _encode_output_bytes(
            out(
                "BOOL",
                np.ma.masked_array([1, 0], mask=[True, True], dtype=np.int64),
            )
        )
        is None
    )
    # --- integer-backed masked under a FLOATING destination: convert
    # to the destination dtype BEFORE the NaN fill (np.ma.filled
    # cannot write NaN into an integer-dtype array)
    int_masked = np.ma.masked_array([7, 8], mask=[True, False], dtype=np.int32)
    raw = _encode_output_bytes(out("FP32", int_masked))
    assert raw is not None
    vals = _struct.unpack("<2f", raw)
    assert np.isnan(vals[0]) and vals[1] == 8.0, vals
    # visible-value validation still fires for PARTIALLY-masked
    # wider arrays (the visible value decides the narrowing refusal)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out(
                "BOOL",
                np.ma.masked_array([5, 0], mask=[False, True], dtype=np.int64),
            )
        )

    # --- end to end: the fallback renders masked entries as null ----
    resp = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="INT32",
                shape=[2],
                data=TensorData.model_construct(
                    root=np.ma.masked_array([7, 8], mask=[True, False], dtype=np.int32)
                ),
            )
        ],
    )
    body, hlen = encode_binary_response(resp, default_binary=True)
    header = _json.loads(body[:hlen])
    assert header["outputs"][0]["data"] == [None, 8], header
    assert "binary_data_size" not in (header["outputs"][0].get("parameters") or {})

    # --- end to end: FP masked keeps a binary chunk with NaN --------
    resp_fp = InferenceResponse(
        model_name="m",
        outputs=[
            ResponseOutput(
                name="o",
                datatype="FP32",
                shape=[2],
                data=TensorData.model_construct(
                    root=np.ma.masked_array(
                        [1.5, 2.5], mask=[True, False], dtype=np.float32
                    )
                ),
            )
        ],
    )
    body2, hlen2 = encode_binary_response(resp_fp, default_binary=True)
    header2 = _json.loads(body2[:hlen2])
    assert header2["outputs"][0]["parameters"]["binary_data_size"] == 8, header2
    chunk = _struct.unpack("<2f", body2[hlen2:])
    assert np.isnan(chunk[0]) and chunk[1] == 2.5, chunk


def test_masked_numpy_codec_output_falls_back_to_inline():
    """NumpyCodec's masked-array output (a list with None for masked
    entries) under an integer declaration takes the documented
    inline-JSON fallback — the None values cannot convert to the
    declared datatype, and the pre-change path surfaced that as an
    UNSTRUCTURED 500. The fallback renders the masked entries as
    null, exactly what the plain-JSON path serves."""
    import numpy as np

    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.rest.binary import _encode_output_bytes

    encoded = NumpyCodec.encode_output(
        "o",
        np.ma.masked_array([[1], [2]], mask=[[False], [True]], dtype=np.int32),
    )
    assert list(encoded.data.root) == [1, None]
    # inline fallback, not an unstructured TypeError
    assert _encode_output_bytes(encoded) is None


def test_timedelta_duration_counts_pack_or_refuse():
    """timedelta64 duration COUNTS keep the pre-change wire
    representation (a count of 7 packs as 7.0 under FP32 and 7 under
    INT32), selected by dtype KIND — numpy reports timedelta64 as an
    integer subtype on some versions and not others, so the admission
    is explicit and version-independent. Exactly representable counts
    pack on every declared datatype (including a power-of-two count
    beyond the FP32 mantissa band, which the generic round-trip
    proves exact); counts that would ROUND under the destination
    float, or overflow the destination integer, refuse with the
    structured narrowing error — never an unhandled conversion
    error."""
    import struct

    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    fmt = {"FP32": "<f", "FP16": "<e", "FP64": "<d", "INT32": "<i", "INT64": "<q"}

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    # exact counts pack on every declared datatype
    for datatype, expected in (
        ("FP32", 7.0),
        ("FP16", 7.0),
        ("FP64", 7.0),
        ("INT32", 7),
        ("INT64", 7),
    ):
        raw = _encode_output_bytes(out(datatype, np.array([7], dtype="timedelta64[s]")))
        assert raw is not None, datatype
        assert struct.unpack(fmt[datatype], raw)[0] == expected, datatype

    # a power-of-two count beyond the mantissa band is exactly
    # representable — the round-trip proves it and the count packs
    raw = _encode_output_bytes(out("FP32", np.array([2**40], dtype="timedelta64[s]")))
    assert raw is not None
    assert struct.unpack("<f", raw)[0] == float(2**40)

    # a count that would ROUND under FP32 packs its rounding — the
    # pre-change astype contract (parity: the pre-change path packed
    # the same rounded float)
    raw_round = _encode_output_bytes(
        out("FP32", np.array([2**40 + 1], dtype="timedelta64[s]"))
    )
    assert raw_round is not None
    assert struct.unpack("<f", raw_round)[0] == float(2**40)

    # a count beyond INT32's range keeps the value-checked integer
    # narrowing refusal (the wrap the pre-change astype produced is
    # silent corruption — the never-pack-wrapped-garbage contract)
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("INT32", np.array([2**40], dtype="timedelta64[s]")))


def test_int_to_float_saturation_refuses():
    """An integer whose float cast rounds BEYOND the source type's
    range must refuse even on platforms where the back-cast
    saturates: uint64(2**64-1) under FP32 casts to
    2**64 (finite), and a saturating back-cast returns 2**64-1 =
    the original — the round-trip alone cannot detect the rounding.
    The Python-integer comparison (int(cast) != int(original)) is
    exact regardless of the back-cast behavior. Exact values keep
    packing."""
    import struct

    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[1], data=TensorData(root=root)
        )

    # the saturation case: the integer comparison catches the rounding
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([2**64 - 1], dtype=np.uint64)))

    # keepers: exactly representable integers keep packing
    for val, dt in ((7, "uint64"), (2**24, "int32"), (0, "int64")):
        raw = _encode_output_bytes(out("FP32", np.array([val], dtype=dt)))
        assert raw is not None, (val, dt)
        packed = struct.unpack("<f", raw)[0]
        assert packed == val, (val, dt, packed)


def test_int_to_float_mantissa_band_fast_path():
    """The mantissa-band fast path: every integer with
    magnitude strictly below 2**(nmant+1) is exactly representable in
    the destination float (FP32: 2**24, FP16: 2**11), so a cast whose
    extremes lie strictly inside the band skips the isfinite scan,
    the back-cast round-trip, and the saturation boundary check —
    two float reductions instead of ~1.6ms of validation per 1M
    elements. A rounded value cannot slip through: an original ABOVE
    the band casts to at least the band edge (2**24 + 1 rounds to
    2**24), failing the strict inequality, so it takes the full
    check and refuses; values beyond the float's range cast to
    infinities, which also fail the band test. Band-edge values
    (2**24 exactly) and exact powers of two beyond the band keep
    packing via the slow-path round-trip."""
    import struct

    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[root.size], data=TensorData(root=root)
        )

    # FP32 band edge (2**24): in-band, band-edge, and just-past-edge
    for val in (2**24 - 1, 2**24, -(2**24), 0):
        raw = _encode_output_bytes(out("FP32", np.array([val], dtype=np.int64)))
        assert raw is not None, val
        assert struct.unpack("<f", raw)[0] == val, val

    # just past the band: 2**24 + 1 rounds to 2**24 in FP32 — refuse
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([2**24 + 1], dtype=np.int64)))
    # a mix of in-band and past-band values refuses on the odd value
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP32", np.array([1, 2**30 + 1], dtype=np.int64)))
    # an exact power of two beyond the band still packs (slow path)
    raw = _encode_output_bytes(out("FP32", np.array([2**30], dtype=np.int64)))
    assert raw is not None
    assert struct.unpack("<f", raw)[0] == 2**30

    # FP16 band (2**11) reached from int32 (4 > 2 bytes, narrowing)
    for val in (2047, 2048, -2048):
        raw = _encode_output_bytes(out("FP16", np.array([val], dtype=np.int32)))
        assert raw is not None, val
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP16", np.array([2049], dtype=np.int32)))
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out("FP16", np.array([2**31 - 1], dtype=np.int32)))

    # a large in-band array packs every element exactly through the
    # fast path (the fast path returns the CAST — verify the bytes)
    big = np.arange(-10_000_000, 10_000_000, dtype=np.int64)
    raw = _encode_output_bytes(out("FP32", big))
    assert raw is not None
    back = np.frombuffer(raw, dtype=np.float32)
    assert bool(np.all(back.astype(np.int64) == big))

    # empty arrays take the guard (data.size > 0) and still pack
    assert _encode_output_bytes(out("FP32", np.array([], dtype=np.int64))) == b""

    # masked arrays: the fast path's reductions skip masked entries
    # (visible-only), preserving the NaN contract
    m = np.ma.masked_array([7, 8], mask=[True, False], dtype=np.int64)
    raw = _encode_output_bytes(out("FP32", m))
    vals = struct.unpack("<2f", raw)
    assert np.isnan(vals[0]) and vals[1] == 8.0


def test_masked_non_numeric_hidden_values_pack_nan():
    """A masked position under a floating binary output packs as the
    NaN chunk even when the HIDDEN value is non-numeric ("missing"):
    the masked contract owns those positions, so they must not
    participate in the dtype cast — the cast-first order rejected the
    whole buffer and the output fell back to inline null, which does
    not match the documented floating-destination contract. A masked
    entry with a numeric hidden value is unchanged (NaN chunk), and a
    VISIBLE non-numeric value still refuses (the never-corrupt
    rule)."""
    import struct

    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(root):
        return ResponseOutput(
            name="o", datatype="FP32", shape=[2], data=TensorData(root=root)
        )

    hidden_non_numeric = np.ma.masked_array(
        [2.5, "missing"], mask=[False, True], dtype=object
    )
    raw = _encode_output_bytes(out(hidden_non_numeric))
    assert raw is not None, "masked non-numeric must pack, not fall back"
    vals = struct.unpack("<2f", raw)
    assert vals[0] == 2.5 and np.isnan(vals[1]), vals

    hidden_numeric = np.ma.masked_array(
        [2.5, 99.0], mask=[False, True], dtype=np.float64
    )
    raw2 = _encode_output_bytes(out(hidden_numeric))
    vals2 = struct.unpack("<2f", raw2)
    assert vals2[0] == 2.5 and np.isnan(vals2[1]), vals2

    visible_non_numeric = np.ma.masked_array(
        [2.5, "missing"], mask=[False, False], dtype=object
    )
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(out(visible_non_numeric))


def test_partial_mask_object_hidden_values_skip_validation():
    """Hidden values in partially-masked object arrays skip the value
    validation: np.asarray strips the mask, so a hidden
    2 under BOOL ([2, 1] with mask [True, False]) would fail the 0/1
    check and raise a 500 where the masked contract requires the
    inline fallback ([null, 1]). Only VISIBLE values are validated —
    the masked entries are owned by the unified masked guard. A
    VISIBLE invalid value still refuses; unmasked arrays are
    unaffected."""
    import numpy as np

    from mlserver.rest.binary import BinaryTensorError, _encode_output_bytes
    from mlserver.types import ResponseOutput, TensorData

    def out(datatype, root):
        return ResponseOutput(
            name="o", datatype=datatype, shape=[2], data=TensorData(root=root)
        )

    # hidden 2 (masked) + visible 1: inline fallback, not a 500
    assert (
        _encode_output_bytes(
            out(
                "BOOL",
                np.ma.masked_array(np.array([2, 1], dtype=object), mask=[True, False]),
            )
        )
        is None
    )
    # visible 2 (unmasked) + hidden 1: the visible value refuses
    with pytest.raises(BinaryTensorError):
        _encode_output_bytes(
            out(
                "BOOL",
                np.ma.masked_array(np.array([2, 1], dtype=object), mask=[False, True]),
            )
        )
    # unmasked object arrays unaffected
    assert _encode_output_bytes(out("BOOL", np.array([1, 0], dtype=object))) == bytes(
        [1, 0]
    )
