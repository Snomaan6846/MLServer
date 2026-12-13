import asyncio

import pytest
from pytest_lazyfixture import lazy_fixture
from pytest_mock import MockerFixture

from httpx import AsyncClient
from httpx_sse import aconnect_sse

from mlserver import __version__
from mlserver.batching.adaptive import AdaptiveBatcher
from mlserver.handlers import DataPlane
from mlserver.settings import ModelSettings
from mlserver.model import MLModel
from mlserver.parallel.errors import NoWorkersAvailable
from mlserver.parallel.model import ParallelModel
from mlserver.registry import MultiModelRegistry
from mlserver.types import (
    InferenceRequest,
    InferenceResponse,
    MetadataServerResponse,
    MetadataModelResponse,
    Parameters,
    RequestInput,
    ResponseOutput,
    TensorData,
    RepositoryIndexRequest,
)
from mlserver.cloudevents import (
    CLOUDEVENTS_HEADER_SPECVERSION_DEFAULT,
    CLOUDEVENTS_HEADER_SPECVERSION,
)

from ..fixtures import EchoModel


async def test_live(rest_client: AsyncClient):
    endpoint = "/v2/health/live"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200


async def test_ready(rest_client: AsyncClient):
    endpoint = "/v2/health/ready"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200


async def test_model_ready(rest_client: AsyncClient, sum_model: MLModel):
    endpoint = f"/v2/models/{sum_model.name}/versions/{sum_model.version}/ready"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200


async def test_metadata(rest_client: AsyncClient):
    endpoint = "/v2"
    response = await rest_client.get(endpoint)

    metadata = MetadataServerResponse.model_validate(response.json())

    assert metadata.name == "mlserver"
    assert metadata.version == __version__
    assert metadata.extensions == ["model_repository", "runtime_security"]


async def test_openapi(rest_client: AsyncClient):
    endpoint = "/v2/docs"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    assert "html" in response.headers["content-type"]


async def test_docs(rest_client: AsyncClient):
    endpoint = "/v2/docs/dataplane.json"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    assert "openapi" in response.json()


async def test_model_metadata(
    rest_client: AsyncClient, sum_model_settings: ModelSettings
):
    endpoint = f"v2/models/{sum_model_settings.name}"
    response = await rest_client.get(endpoint)

    metadata = MetadataModelResponse.model_validate(response.json())

    assert metadata.name == sum_model_settings.name
    assert metadata.platform == sum_model_settings.platform
    assert metadata.versions == sum_model_settings.versions
    assert metadata.inputs == sum_model_settings.inputs


@pytest.mark.parametrize(
    "model_name,model_version", [("sum-model", "v1.2.3"), ("sum-model", None)]
)
async def test_model_openapi(
    rest_client: AsyncClient, model_name: str, model_version: str | None
):
    endpoint = f"/v2/models/{model_name}/docs/dataplane.json"
    if model_version is not None:
        endpoint = (
            f"/v2/models/{model_name}/versions/{model_version}/docs/dataplane.json"
        )
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    assert "openapi" in response.json()


@pytest.mark.parametrize(
    "model_name,model_version", [("sum-model", "v1.2.3"), ("sum-model", None)]
)
async def test_model_docs(
    rest_client: AsyncClient, model_name: str, model_version: str | None
):
    endpoint = f"/v2/models/{model_name}/docs"
    if model_version is not None:
        endpoint = f"/v2/models/{model_name}/versions/{model_version}/docs"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    assert "html" in response.headers["content-type"]


@pytest.mark.parametrize(
    "model_name,model_version", [("sum-model", "v1.2.3"), ("sum-model", None)]
)
async def test_infer(
    rest_client: AsyncClient,
    inference_request: InferenceRequest,
    model_name: str,
    model_version: str | None,
):
    endpoint = f"/v2/models/{model_name}/infer"
    if model_version is not None:
        endpoint = f"/v2/models/{model_name}/versions/{model_version}/infer"

    response = await rest_client.post(endpoint, json=inference_request.model_dump())
    assert response.status_code == 200

    prediction = InferenceResponse.model_validate(response.json())
    assert len(prediction.outputs) == 1
    assert prediction.outputs[0].data == TensorData(root=[6])


async def test_infer_coerces_duck_typed_response(
    data_plane: DataPlane,
    model_repository_handlers,
    inference_request: InferenceRequest,
    sum_model: MLModel,
    mocker: MockerFixture,
):
    """A runtime response that duck-types InferenceResponse (attributes
    but not the class) is coerced by the frontend's explicit schema
    validation — the behaviour the route's response_model provided on
    the list-path route, and the worker JSON path already applies. Without
    it, the same model served 200 through rest_worker_json and 500
    through the frontend."""
    from types import SimpleNamespace

    from mlserver.rest.app import create_app

    duck_typed = SimpleNamespace(
        model_name=sum_model.name,
        model_version=None,
        id=None,
        parameters=None,
        outputs=[
            ResponseOutput(
                name="total",
                shape=[1],
                datatype="FP32",
                data=TensorData(root=[6.0]),
            )
        ],
    )

    async def predict(payload):
        return duck_typed

    lookup = mocker.AsyncMock(return_value=sum_model)
    with mocker.patch.object(
        sum_model, "predict", mocker.AsyncMock(side_effect=predict)
    ):
        with mocker.patch.object(data_plane._model_registry, "get_model", lookup):
            data_plane._settings.rest_worker_json = False
            app = create_app(
                data_plane._settings, data_plane, model_repository_handlers
            )
            async with AsyncClient(app=app, base_url="http://test") as client:
                response = await client.post(
                    "/v2/models/sum-model/infer", json=inference_request.model_dump()
                )

    assert response.status_code == 200, response.text
    prediction = InferenceResponse.model_validate(response.json())
    assert prediction.outputs[0].data == TensorData(root=[6.0])


async def test_infer_returns_503_when_no_worker_is_eligible(
    rest_client: AsyncClient,
    data_plane: DataPlane,
    sum_model_settings,
    inference_request,
    mocker,
):
    model = await data_plane._model_registry.get_model(sum_model_settings.name)
    mocker.patch.object(model, "predict", side_effect=NoWorkersAvailable)
    response = await rest_client.post(
        f"/v2/models/{sum_model_settings.name}/versions/"
        f"{sum_model_settings.version}/infer",
        json=inference_request.model_dump(),
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": "No workers are currently available to handle requests."
    }


async def test_infer_returns_503_when_real_pool_has_no_ready_workers(
    rest_client: AsyncClient,
    data_plane: DataPlane,
    sum_model_settings: ModelSettings,
    inference_request: InferenceRequest,
):
    model = await data_plane._model_registry.get_model(sum_model_settings.name)
    assert isinstance(model, ParallelModel)
    dispatcher = model._dispatcher
    # Keep the real pool and REST path, but make every worker in this pool
    # ineligible for this request. Restore the dispatcher state before teardown.
    ready_workers = dispatcher._ready_workers.copy()
    dispatcher._ready_workers.clear()
    dispatcher._reset_round_robin()

    try:
        response = await asyncio.wait_for(
            rest_client.post(
                f"/v2/models/{sum_model_settings.name}/versions/"
                f"{sum_model_settings.version}/infer",
                json=inference_request.model_dump(),
            ),
            timeout=5,
        )
    finally:
        dispatcher._ready_workers.clear()
        dispatcher._ready_workers.update(ready_workers)
        dispatcher._reset_round_robin()

    assert response.status_code == 503
    assert response.json() == {
        "error": "No workers are currently available to handle requests."
    }


async def test_infer_single_adaptive_batch_preserves_output_parameters(
    rest_client: AsyncClient, model_registry: MultiModelRegistry
):
    model_settings = ModelSettings(
        name="echo-model",
        implementation=EchoModel,
        parallel_workers=0,
        max_batch_size=32,
        max_batch_time=0.01,
    )
    request = InferenceRequest(
        inputs=[
            RequestInput(
                name="docs",
                datatype="INT32",
                shape=[2],
                data=[10, 11],
                parameters=Parameters(id="123", tags=["123", "456"], count=123),
            )
        ]
    )

    await model_registry.load(model_settings)
    try:
        model = await model_registry.get_model(model_settings.name)
        assert AdaptiveBatcher.get_batcher(model) is not None

        response = await rest_client.post(
            "/v2/models/echo-model/infer", json=request.model_dump()
        )

        assert response.status_code == 200
        prediction = InferenceResponse.model_validate(response.json())
        output = prediction.outputs[0]
        assert output.data == TensorData(root=[10, 11])
        assert output.parameters is not None
        assert output.parameters.model_dump(exclude_none=True) == {
            "id": "123",
            "tags": ["123", "456"],
            "count": 123,
        }
    finally:
        await model_registry.unload(model_settings.name)


@pytest.mark.parametrize("sum_model", [lazy_fixture("text_model")])
@pytest.mark.parametrize(
    "model_name,model_version", [("text-model", "v1.2.3"), ("text-model", None)]
)
async def test_generate(
    rest_client: AsyncClient,
    generate_request: InferenceRequest,
    model_name: str,
    model_version: str | None,
):
    endpoint = f"/v2/models/{model_name}/generate"
    if model_version is not None:
        endpoint = f"/v2/models/{model_name}/versions/{model_version}/generate"

    response = await rest_client.post(endpoint, json=generate_request.model_dump())
    assert response.status_code == 200

    prediction = InferenceResponse.model_validate(response.json())
    assert len(prediction.outputs) == 1
    assert prediction.outputs[0].data == TensorData(
        root=["What is the capital of France?"]
    )


@pytest.mark.parametrize("settings", [lazy_fixture("settings_stream")])
@pytest.mark.parametrize("sum_model", [lazy_fixture("text_stream_model")])
@pytest.mark.parametrize("endpoint", ["generate_stream", "infer_stream"])
async def test_generate_stream(
    rest_client: AsyncClient,
    generate_request: InferenceRequest,
    text_stream_model: MLModel,
    endpoint: str,
):
    endpoint = f"/v2/models/{text_stream_model.name}/{endpoint}"
    conn = aconnect_sse(
        rest_client, "POST", endpoint, json=generate_request.model_dump()
    )
    ref_text = ["What", " is", " the", " capital", " of", " France?"]

    async with conn as stream:
        i = 0
        async for response in stream.aiter_sse():
            prediction = InferenceResponse.model_validate(response.json())
            assert len(prediction.outputs) == 1
            assert prediction.outputs[0].data == TensorData(root=[ref_text[i]])
            i += 1


@pytest.mark.parametrize("settings", [lazy_fixture("settings_stream")])
@pytest.mark.parametrize("sum_model", [lazy_fixture("text_stream_model")])
async def test_infer_stream_body_carries_no_transport_headers(
    rest_client: AsyncClient,
    generate_request: InferenceRequest,
    text_stream_model: MLModel,
):
    """The stream applies the same response middleware as the unary
    path, stamping transport headers (Ce-*) onto parameters.headers —
    the SSE body must not serialize them: SSE carries no per-event
    headers, and the HTTP response headers were committed when the
    stream opened."""
    endpoint = f"/v2/models/{text_stream_model.name}/infer_stream"
    conn = aconnect_sse(
        rest_client,
        "POST",
        endpoint,
        json=generate_request.model_dump(),
        headers={
            "Ce-Id": "stream-headers-1",
            "Ce-Specversion": "1.0",
            "x-custom": "secret-value",
        },
    )
    events = 0
    async with conn as stream:
        async for response in stream.aiter_sse():
            events += 1
            raw = response.data
            prediction = InferenceResponse.model_validate(response.json())
            assert (
                prediction.parameters is None or not prediction.parameters.headers
            ), f"transport headers leaked into the SSE body: {raw[:200]}"
            assert "ce-" not in raw.lower(), raw[:200]
            assert "secret-value" not in raw, raw[:200]
            # the payload itself stays intact
            assert len(prediction.outputs) == 1
    assert events >= 1


async def test_infer_headers(
    rest_client: AsyncClient,
    inference_request: InferenceRequest,
    sum_model_settings: ModelSettings,
):
    endpoint = f"/v2/models/{sum_model_settings.name}/infer"
    response = await rest_client.post(
        endpoint, json=inference_request.model_dump(), headers={"x-foo": "bar"}
    )

    assert response.status_code == 200
    assert "x-foo" in response.headers
    assert response.headers["x-foo"] == "bar"

    assert CLOUDEVENTS_HEADER_SPECVERSION in response.headers
    assert (
        response.headers[CLOUDEVENTS_HEADER_SPECVERSION]
        == CLOUDEVENTS_HEADER_SPECVERSION_DEFAULT
    )


@pytest.mark.parametrize("endpoint", ["infer", "generate"])
async def test_infer_error(
    rest_client: AsyncClient, inference_request: InferenceRequest, endpoint: str
):
    endpoint = f"/v2/models/my-model/versions/v0/{endpoint}"
    response = await rest_client.post(endpoint, json=inference_request.model_dump())

    assert response.status_code == 404
    assert response.json()["error"] == "Model my-model with version v0 not found"


async def test_model_repository_index_excludes_registry_models_by_default(
    rest_client: AsyncClient,
    repository_index_request: RepositoryIndexRequest,
    model_registry,
    sum_model_settings: ModelSettings,
):
    registry_only_settings = sum_model_settings.copy(deep=True)
    registry_only_settings.name = "registry-only-model"
    await model_registry.load(registry_only_settings)

    try:
        response = await rest_client.post(
            "/v2/repository/index",
            json=repository_index_request.model_dump(
                exclude={"include_registry_models"}
            ),
        )
    finally:
        await model_registry.unload(registry_only_settings.name)

    assert response.status_code == 200
    assert [model["name"] for model in response.json()] == [sum_model_settings.name]


async def test_model_repository_index_includes_registry_models(
    rest_client: AsyncClient,
    repository_index_request: RepositoryIndexRequest,
    model_registry,
    sum_model_settings: ModelSettings,
):
    registry_only_settings = sum_model_settings.copy(deep=True)
    registry_only_settings.name = "registry-only-model"
    await model_registry.load(registry_only_settings)
    repository_index_request.include_registry_models = True

    try:
        response = await rest_client.post(
            "/v2/repository/index",
            json=repository_index_request.model_dump(),
        )
    finally:
        await model_registry.unload(registry_only_settings.name)

    assert response.status_code == 200
    assert {model["name"] for model in response.json()} == {
        sum_model_settings.name,
        registry_only_settings.name,
    }


@pytest.mark.parametrize("ready", [False, True])
async def test_model_repository_index_ready_filters_selected_models(
    rest_client: AsyncClient,
    repository_index_request: RepositoryIndexRequest,
    model_registry,
    sum_model_settings: ModelSettings,
    ready: bool,
):
    await model_registry.unload(sum_model_settings.name)

    registry_only_settings = sum_model_settings.copy(deep=True)
    registry_only_settings.name = "registry-only-model"
    await model_registry.load(registry_only_settings)
    repository_index_request.include_registry_models = True
    repository_index_request.ready = ready

    try:
        response = await rest_client.post(
            "/v2/repository/index",
            json=repository_index_request.model_dump(),
        )
    finally:
        await model_registry.unload(registry_only_settings.name)

    assert response.status_code == 200
    expected_names = {registry_only_settings.name}
    if not ready:
        expected_names.add(sum_model_settings.name)

    assert {model["name"] for model in response.json()} == expected_names


async def test_model_repository_unload(
    rest_client: AsyncClient, sum_model_settings: ModelSettings
):
    endpoint = f"/v2/repository/models/{sum_model_settings.name}/unload"
    response = await rest_client.post(endpoint)

    assert response.status_code == 200

    model_metadata = await rest_client.get(f"/v2/models/{sum_model_settings.name}")
    assert model_metadata.status_code == 404


async def test_model_repository_load(
    rest_client: AsyncClient,
    sum_model_settings: ModelSettings,
):
    await rest_client.post(f"/v2/repository/models/{sum_model_settings.name}/unload")

    endpoint = f"/v2/repository/models/{sum_model_settings.name}/load"
    response = await rest_client.post(endpoint)

    assert response.status_code == 200

    model_metadata = await rest_client.get(f"/v2/models/{sum_model_settings.name}")
    assert model_metadata.status_code == 200


async def test_model_repository_load_error(
    rest_client: AsyncClient, sum_model_settings: ModelSettings
):
    endpoint = "/v2/repository/models/my-model/load"
    response = await rest_client.post(endpoint)

    assert response.status_code == 404
    assert response.json()["error"] == "Model my-model not found"


async def test_infer_invalid_datatype_error(
    rest_client, inference_request_invalid_datatype, datatype_error_message
):
    endpoint = "/v2/models/sum-model/infer"
    response = await rest_client.post(endpoint, json=inference_request_invalid_datatype)

    assert response.status_code == 422

    assert response.json()["detail"][0]["msg"] == datatype_error_message


async def test_runtimes_endpoint_production_mode(rest_client):
    """Test GET /v2/runtimes in PRODUCTION mode."""
    endpoint = "/v2/runtimes"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    data = response.json()

    assert data["mode"] == "PRODUCTION"
    assert "allowed_model_implementations" in data
    assert isinstance(data["allowed_model_implementations"], list)
    assert len(data["allowed_model_implementations"]) > 0
    # Should include builtin runtimes
    assert "mlserver_sklearn.SKLearnModel" in data["allowed_model_implementations"]


async def test_runtimes_endpoint_development_mode(development_mode, rest_client):
    """Test GET /v2/runtimes in DEVELOPMENT mode."""
    endpoint = "/v2/runtimes"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    data = response.json()

    assert data["mode"] == "DEVELOPMENT"
    # In DEVELOPMENT mode, allowed_model_implementations field should not be in response
    assert "allowed_model_implementations" not in data


async def test_runtimes_endpoint_schema_validation(rest_client):
    """Test that /v2/runtimes response matches RuntimeSecurityResponse schema."""
    from mlserver.types import RuntimeSecurityResponse

    endpoint = "/v2/runtimes"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    data = response.json()

    # In PRODUCTION mode, field should be present in JSON response
    assert "allowed_model_implementations" in data

    # Should be able to parse as RuntimeSecurityResponse
    runtime_response = RuntimeSecurityResponse.model_validate(data)
    assert runtime_response.mode == "PRODUCTION"
    assert runtime_response.allowed_model_implementations is not None


async def test_runtimes_endpoint_includes_all_implementations(rest_client):
    """Test that /v2/runtimes includes all allowlisted implementations."""
    import mlserver.settings as mlserver_settings
    from conftest import TEST_ONLY_EXTRA_IMPLEMENTATIONS

    endpoint = "/v2/runtimes"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    data = response.json()
    implementations_set = set(data["allowed_model_implementations"])

    # Should include all builtin runtimes
    for builtin in mlserver_settings.ALLOWED_MODEL_IMPLEMENTATIONS:
        assert builtin in implementations_set

    # Should include test-only implementations
    for test_impl in TEST_ONLY_EXTRA_IMPLEMENTATIONS:
        assert test_impl in implementations_set


async def test_runtimes_endpoint_sorted_list(rest_client):
    """Test that /v2/runtimes returns a sorted list in PRODUCTION mode."""
    endpoint = "/v2/runtimes"
    response = await rest_client.get(endpoint)

    assert response.status_code == 200
    data = response.json()

    implementations = data["allowed_model_implementations"]
    # Verify list is sorted
    sorted_list = sorted(implementations)
    assert implementations == sorted_list


async def test_metadata_advertises_binary_tensor_extension(
    data_plane: DataPlane, rest_client: AsyncClient
):
    """The KServe v2 Binary Tensor Data Extension is discoverable."""
    data_plane._settings.rest_binary_tensor = True
    response = await rest_client.get("/v2")

    metadata = MetadataServerResponse.model_validate(response.json())
    assert "binary_tensor_data" in metadata.extensions


async def test_metadata_without_binary_tensor_omits_extension(
    rest_client: AsyncClient,
):
    """The extension stays absent unless the opt-in is enabled."""
    response = await rest_client.get("/v2")

    metadata = MetadataServerResponse.model_validate(response.json())
    assert "binary_tensor_data" not in metadata.extensions


async def test_infer_endpoint_takes_python_mode(rest_client, sum_model):
    """The mode pin the buffer-native unary path rests on: /infer must
    deliver the python-mode dump to the JSON encoder — for an output
    ABOVE the small-tensor threshold the tensor data slot contains an
    NDARRAY (which orjson renders straight from the buffer). The FastAPI
    response_model path would deliver mode="json" output — a LIST,
    materialising every element on the serving loop. Records what the
    encoder actually receives through a real request.
    """
    import mlserver.codecs.json as json_codec

    observed = []
    original = json_codec.encode_to_json_bytes

    def recording_encode(v, **kwargs):
        try:
            observed.append(type(v["outputs"][0]["data"]).__name__)
        except Exception:
            observed.append("other")
        return original(v, **kwargs)

    json_codec.encode_to_json_bytes = recording_encode
    try:
        # (100, 3) fp32 -> per-row sums: an output of shape (100, 1) =
        # 400 bytes, ABOVE the small-tensor threshold — the wire root
        # must stay the native ndarray on the python-mode path
        payload = {
            "inputs": [
                {
                    "name": "input-0",
                    "shape": [100, 3],
                    "datatype": "FP32",
                    "data": [1.5] * 300,
                }
            ]
        }
        response = await rest_client.post(
            f"/v2/models/{sum_model.name}/infer", json=payload
        )
        assert response.status_code == 200
    finally:
        json_codec.encode_to_json_bytes = original

    # The ndarray reached the encoder: the python-mode path ran.
    assert "ndarray" in observed, observed
    assert "list" not in observed, observed


async def test_infer_response_metadata_json_scalars(
    rest_client: AsyncClient, model_registry: MultiModelRegistry
):
    """Response parameters with Decimal / timedelta values render as
    JSON scalars (the declared schema's JSON-mode conversion):
    Decimal -> "3.14", timedelta -> ISO duration. The pre-encoded
    endpoint must keep that conversion for metadata while rendering
    tensor data natively — an NDARRAY-backed output (a list-backed
    echo would pass without exercising the native encoding, so the
    encoder records what it actually received)."""
    from tests.fixtures import NdarrayMetadataEchoModel

    import mlserver.codecs.json as json_codec

    observed = []
    original = json_codec.encode_to_json_bytes

    def recording_encode(v, **kwargs):
        try:
            observed.append(type(v["outputs"][0]["data"]).__name__)
        except Exception:
            observed.append("other")
        return original(v, **kwargs)

    model_settings = ModelSettings(
        name="metadata-model",
        implementation=NdarrayMetadataEchoModel,
        parallel_workers=0,
    )
    request = InferenceRequest(
        inputs=[
            RequestInput(name="input-0", datatype="INT32", shape=[1, 3], data=[1, 2, 3])
        ]
    )

    await model_registry.load(model_settings)
    json_codec.encode_to_json_bytes = recording_encode
    try:
        response = await rest_client.post(
            "/v2/models/metadata-model/infer", json=request.model_dump()
        )
        assert response.status_code == 200, response.text

        body = response.json()
        assert body["parameters"] == {
            "decimal": "3.14",
            "delta": "PT2S",
        }, "the declared schema's JSON-mode scalar conversion"
        assert body["outputs"][0]["parameters"] == {"decimal": "2.72"}
        # Tensor data renders natively: the encoder received the
        # ndarray, not a materialised list
        assert body["outputs"][0]["data"] == [1, 2, 3]
    finally:
        json_codec.encode_to_json_bytes = original
        await model_registry.unload(model_settings.name)
    assert "ndarray" in observed, observed
    assert "list" not in observed, observed


async def test_infer_response_datetime_data_wire_format(
    rest_client: AsyncClient, model_registry: MultiModelRegistry
):
    """Datetime objects in BYTES output data render per-endpoint
    exactly as each endpoint's contract requires: /infer through the response-model
    serialization (UTC -> Z, offsets unchanged), /infer_stream
    through ServerSentEvent's python-mode dump + orjson (UTC ->
    +00:00 — the SSE path's own behaviour)."""
    from tests.fixtures import DatetimeEchoModel

    model_settings = ModelSettings(
        name="datetime-model",
        implementation=DatetimeEchoModel,
        parallel_workers=0,
    )
    request = InferenceRequest(
        inputs=[
            RequestInput(name="input-0", datatype="INT32", shape=[1, 3], data=[1, 2, 3])
        ]
    )

    await model_registry.load(model_settings)
    try:
        response = await rest_client.post(
            "/v2/models/datetime-model/infer", json=request.model_dump()
        )
        assert response.status_code == 200, response.text

        data = response.json()["outputs"][0]["data"]
        assert data[0] == "2023-01-01T12:00:00Z", "UTC renders Z, not +00:00"
        assert data[1] == "2023-01-01T12:00:00+02:00"

        stream = await rest_client.post(
            "/v2/models/datetime-model/infer_stream", json=request.model_dump()
        )
        assert stream.status_code == 200, stream.text
        assert "2023-01-01T12:00:00+00:00" in stream.text, stream.text
        assert "2023-01-01T12:00:00Z" not in stream.text, stream.text
    finally:
        await model_registry.unload(model_settings.name)


async def test_infer_response_wire_identical_across_serving_paths(
    rest_client: AsyncClient, model_registry: MultiModelRegistry, monkeypatch
):
    # The worker-delegated leg uses the ZeroMQ transport.
    """The SAME response renders byte-identically whether the
    frontend serializes it (parallel_workers=0) or the worker does
    (the shared pool): one serializer, one conversion, no variations
    between serving paths. The per-request id is the only allowed
    difference."""
    import orjson

    from tests.fixtures import ExoticEchoModel

    request = InferenceRequest(
        id="wire-parity-fixed-id",
        inputs=[
            RequestInput(name="input-0", datatype="INT32", shape=[1, 3], data=[1, 2, 3])
        ],
    )

    bodies = []

    # Leg 1: the endpoint renderer (workers=0, rest_worker_json off —
    # the shared rest_client's settings)
    model_settings = ModelSettings(
        name="wire-parity-model",
        implementation=ExoticEchoModel,
        parallel_workers=0,
    )
    await model_registry.load(model_settings)
    try:
        response = await rest_client.post(
            "/v2/models/wire-parity-model/infer", json=request.model_dump()
        )
        assert response.status_code == 200, response.text
        bodies.append(response.content)
    finally:
        await model_registry.unload(model_settings.name)

    # Leg 2: the WORKER renderer — a dedicated server with
    # rest_worker_json=True routes pooled requests through
    # RawEndpoints, so the worker encodes the response (exercising
    # the worker-side serializer the shared fixture never reaches)
    from mlserver.parallel import InferencePoolRegistry
    from mlserver.registry import MultiModelRegistry
    from mlserver.handlers import ModelRepositoryHandlers
    from mlserver.repository import SchemalessModelRepository
    from mlserver.rest import RESTServer
    from mlserver import Settings as MLS
    from prometheus_client import REGISTRY
    from tests.metrics.utils import unregister_metrics

    unregister_metrics(REGISTRY)
    worker_settings = MLS(
        rest_worker_json=True,
        parallel_workers=2,
        parallel_inference_transport="zmq",
        metrics_endpoint="",
        # Realistic close window on a loaded host: the default 5s can
        # trip "Worker has not confirmed exit" under CPU contention
        # (the documented flake family) — teardown failures surface
        # rather than being swallowed, so give genuine exits time.
        parallel_workers_timeout=30,
    )
    pool_registry = InferencePoolRegistry(worker_settings)
    try:
        await pool_registry.start()
    except Exception as startup_error:
        # start() can install the SIGCHLD handler and retain a failed
        # pool before raising: close what was retained so the handler
        # does not leak — but a cleanup failure must not MASK the
        # startup error (the original is what pytest needs to see).
        try:
            await pool_registry.close()
        except Exception:
            pass
        raise startup_error
    try:
        worker_registry = MultiModelRegistry(
            on_model_load=[pool_registry.load_model],
            on_model_unload=[pool_registry.unload_model],
            model_initialiser=pool_registry.model_initialiser,
        )
        worker_dp = DataPlane(settings=worker_settings, model_registry=worker_registry)
        worker_dp.startup_complete()
        worker_repo = ModelRepositoryHandlers(
            repository=SchemalessModelRepository("/tmp/wire-parity-worker"),
            model_registry=worker_registry,
        )
        worker_server = RESTServer(
            worker_settings,
            data_plane=worker_dp,
            model_repository_handlers=worker_repo,
        )
        # Pooling must actually engage for this leg: reusing the
        # first leg's settings (parallel_workers=0) would opt the
        # model out of parallel inference and silently exercise
        # RawEndpoints' LOCAL fallback — the worker-side serializer
        # would never run.
        worker_model_settings = model_settings.model_copy(
            update={"parallel_workers": None}
        )
        await worker_registry.load(worker_model_settings)
        try:
            pooled_model = await worker_registry.get_model(worker_model_settings.name)
            assert isinstance(pooled_model, ParallelModel), (
                "the worker leg's model was not pooled — the byte "
                "comparison would exercise the local fallback, not the "
                "worker-side serializer"
            )
            # Prove the request reaches a worker through the raw
            # method: the endpoint dispatches through this in-process
            # dispatcher.
            from mlserver.rest.worker import RAW_INFER_METHOD

            dispatched: list[str] = []
            original_dispatch = pooled_model._dispatcher.dispatch_request

            async def _spy_dispatch(message):
                dispatched.append(message.method_name)
                return await original_dispatch(message)

            monkeypatch.setattr(
                pooled_model._dispatcher, "dispatch_request", _spy_dispatch
            )
            async with AsyncClient(
                app=worker_server._app, base_url="http://test"
            ) as client:
                response = await client.post(
                    "/v2/models/wire-parity-model/infer",
                    json=request.model_dump(),
                )
                assert response.status_code == 200, response.text
                bodies.append(response.content)
            assert dispatched == [RAW_INFER_METHOD], (
                f"the pooled leg dispatched {dispatched} — the request "
                "never reached a worker through the raw method"
            )
        finally:
            await worker_registry.unload(model_settings.name)
    finally:
        # Pool teardown under pytest-xdist can exceed the close window
        # (worker contention) — two timeout SYMPTOMS stay absorbed:
        # asyncio.TimeoutError, and the pool's "Worker ... has not
        # confirmed exit" RuntimeError (a join timeout raised by code
        # this suite does not own; verified load-dependent — reliably
        # passes, failures only under full-suite -n auto). Every other
        # teardown failure must reach pytest (a swallowed real failure
        # would leak workers and the installed signal handler). The
        # absorbed timeout is not TRUSTED: the outcome is proven —
        # every worker process must actually be gone before the test
        # passes, so an incomplete teardown (leaked process, unretired
        # queues) fails here.
        # Snapshot the worker OBJECTS from BOTH pool sources: the
        # custom-environment pools AND the default pool — this test's
        # model uses the DEFAULT environment, whose workers register
        # in pool_registry._default_pool (a separate attribute);
        # reading _pools alone would snapshot nothing and make the
        # verification below vacuous.
        def _snapshot_workers():
            pools = list(pool_registry._pools.values())
            if pool_registry._default_pool is not None:
                pools.append(pool_registry._default_pool)
            return [
                w
                for pool in pools
                for w in list(pool._workers.values())
                + list(pool._starting_workers.values())
                if w.pid is not None
            ]

        workers = _snapshot_workers()
        try:
            await pool_registry.close()
        except (asyncio.TimeoutError, RuntimeError) as error:
            if isinstance(error, RuntimeError) and (
                "has not confirmed exit" not in str(error)
            ):
                raise
            # The exit handshake timed out (documented contention
            # family — passes reliably solo; failures only under
            # full-suite -n auto). Do not trust the handshake and do
            # not skip the cleanup it abandoned: the unconfirmed-exit
            # raise happens BEFORE retire_queues, so COMPLETE and
            # VERIFY the cleanup here. Wait for every worker's actual
            # exit via the process SENTINEL — readable from the
            # moment the child exits regardless of who reaps it (a
            # join(0) polling loop misses exits under event-loop
            # contention) — then retire its queues. A genuinely stuck
            # worker or an unretirable queue fails the test. The close
            # timeout retains the pool in the registry's failed set
            # (its next operation retries it); the transport
            # directory lives under this test's pytest-managed
            # tmp_path.
            import time as time_module
            from multiprocessing.connection import wait as wait_sentinel

            deadline = time_module.monotonic() + 60
            for worker in workers:
                remaining = deadline - time_module.monotonic()
                if remaining <= 0 or not wait_sentinel(
                    [worker.sentinel], timeout=remaining
                ):
                    raise AssertionError(
                        f"worker {worker.pid} did not exit after close"
                    )
                worker.join(0)  # reap (sets exitcode for retire_queues)
                if worker.exitcode is None:
                    # reaped elsewhere (the pool's SIGCHLD handler
                    # consumed the corpse): the sentinel confirmed
                    # the exit — record it so retire_queues accepts it
                    worker.record_exit(-9)
                await worker.retire_queues(30)
            # The recovery is COMPLETE and VERIFIED: every worker
            # process is gone (sentinel-proven) and every queue
            # retired — this is the "supported recovery operation
            # that resumes the unfinished cleanup" under which the
            # original close error is absorbed rather than re-raised.
            # The only piece the timed-out close skipped is the
            # transport-directory cleanup, which lives under this
            # test's pytest-managed tmp_path. Re-raising the original
            # handshake timeout here made the test flake under
            # full-suite -n auto (observed in CI and both tox envs)
            # with a PROVEN-clean teardown — a CI liability, not an
            # incomplete-teardown signal.

    # Compare the ORIGINAL response bytes: parsing and re-encoding
    # would normalise byte-level differences (e.g. exponent spellings
    # that decode to the same float).
    assert bodies[0] == bodies[1], "frontend and worker wire bytes diverged"
    data = orjson.loads(bodies[0])["outputs"][0]["data"]
    assert data[0] == "2023-01-01T12:00:00Z"
    assert data[1] == "2023-01-01T12:00:00+02:00"
    assert data[2] == "3.14"
    assert data[3] == "PT2S"
    assert data[4] == 0.10000000149011612, "the widened float32 form"


async def test_infer_compact_floats_identical_across_serving_paths(
    tmp_path, prometheus_registry, monkeypatch
):
    # The worker-delegated leg uses the ZeroMQ transport.
    """The compact-floats opt-in must render identically on every
    serializer path: the standard endpoint renderer, the rest_worker_json
    renderer through RawEndpoints' local fallback, and the worker-
    delegated leg (a pooled model over the transport) — one serializer
    (utils.encode_inference_response_bytes), no variations. The
    rest_worker_json paths render through rest/worker.py's
    encode_response; a JSON-mode adapter dump there would widen FP32
    tensors to element lists before encoding, making the flag inert
    on those paths."""
    from prometheus_client import REGISTRY

    import orjson

    from mlserver.codecs.json import (
        json_compact_floats_enabled,
        set_json_compact_floats,
    )
    from mlserver.parallel import InferencePoolRegistry
    from mlserver.registry import MultiModelRegistry
    from mlserver.handlers import ModelRepositoryHandlers
    from mlserver.repository import SchemalessModelRepository
    from mlserver.rest import RESTServer
    from mlserver.settings import Settings, ModelSettings
    from tests.metrics.utils import unregister_metrics

    payload = {
        "inputs": [
            {
                "name": "input-0",
                "shape": [1, 3],
                "datatype": "FP32",
                "data": [1.1, 2.2, 3.3],
            }
        ]
    }

    async def render(pool_workers: int, tmp_path) -> tuple[bytes, list, bool]:
        unregister_metrics(REGISTRY)
        settings = Settings(
            rest_worker_json=True,
            rest_json_compact_floats=True,
            parallel_workers=pool_workers,
            parallel_inference_transport="zmq",
            metrics_endpoint="",
            # see test_infer_response_wire_identical_across_serving_paths
            parallel_workers_timeout=30,
        )
        pool_registry = InferencePoolRegistry(settings)
        try:
            await pool_registry.start()
        except Exception as startup_error:
            try:
                await pool_registry.close()
            except Exception:
                pass
            raise startup_error
        # Spy on the raw renderer: the compact token alone cannot
        # distinguish the standard endpoint from the raw-local path
        import mlserver.rest.worker as worker_module

        raw_renders: list[int] = []
        original_encode = worker_module.encode_response

        def _spy_encode(response):
            raw_renders.append(1)
            return original_encode(response)

        monkeypatch.setattr(worker_module, "encode_response", _spy_encode)
        try:
            model_registry = MultiModelRegistry(
                on_model_load=[pool_registry.load_model],
                on_model_unload=[pool_registry.unload_model],
                model_initialiser=pool_registry.model_initialiser,
            )
            data_plane = DataPlane(settings=settings, model_registry=model_registry)
            data_plane.startup_complete()
            repo_handlers = ModelRepositoryHandlers(
                repository=SchemalessModelRepository(str(tmp_path)),
                model_registry=model_registry,
            )
            server = RESTServer(
                settings,
                data_plane=data_plane,
                model_repository_handlers=repo_handlers,
            )
            model_settings = ModelSettings(
                name="fp32-echo-model", implementation=FP32EchoModel
            )
            await model_registry.load(model_settings)
            # Unload protection starts IMMEDIATELY after load — a
            # failure in get_model, the assertion, or the spy must
            # still trigger the unload (pool close runs in the outer
            # finally below)
            try:
                dispatched: list = []
                if pool_workers > 0:
                    # Prove the pooled leg actually reaches a WORKER
                    # through the raw method: two workers alone do not
                    # show the worker encoded the response (the raw
                    # route can fall back to local rendering while
                    # prediction still runs in the pool).
                    pooled_model = await model_registry.get_model(model_settings.name)
                    assert isinstance(pooled_model, ParallelModel), (
                        "the pooled leg's model was not pooled — the "
                        "local fallback rendered the response"
                    )
                    original_dispatch = pooled_model._dispatcher.dispatch_request

                    async def _spy_dispatch(message):
                        dispatched.append(message.method_name)
                        return await original_dispatch(message)

                    monkeypatch.setattr(
                        pooled_model._dispatcher,
                        "dispatch_request",
                        _spy_dispatch,
                    )
                async with AsyncClient(
                    app=server._app, base_url="http://test"
                ) as client:
                    response = await client.post(
                        "/v2/models/fp32-echo-model/infer", json=payload
                    )
                    assert response.status_code == 200, response.text
                    # The ORIGINAL bytes: parsing would normalise
                    # byte-level differences (1.10 and 1.1 decode to
                    # the same float).
                    return response.content, dispatched, bool(raw_renders)
            finally:
                await model_registry.unload(model_settings.name)
        finally:
            # Outer finally: pool closure must run even if setup or the
            # model load raises — a failure there would otherwise leak
            # workers and the installed signal handler.
            await pool_registry.close()

    from tests.fixtures import FP32EchoModel

    # Save the incoming flag: the app factory now applies it from the
    # settings (each leg's Settings carries rest_json_compact_floats
    # — the embedder path this test verifies), and force-disabling on
    # cleanup would flip the setting for every later test.
    incoming_compact = json_compact_floats_enabled()
    try:
        bodies = {}
        # Leg 1: the endpoint renderer — pin the standard endpoint
        # explicitly (rest_worker_json defaults can select RawEndpoints
        # from the host environment, making both legs raw-local)
        unregister_metrics(REGISTRY)
        settings = Settings(
            rest_json_compact_floats=True,
            rest_worker_json=False,
            rest_binary_tensor=False,
            metrics_endpoint="",
        )
        model_registry = MultiModelRegistry()
        data_plane = DataPlane(settings=settings, model_registry=model_registry)
        data_plane.startup_complete()
        repo_handlers = ModelRepositoryHandlers(
            repository=SchemalessModelRepository(str(tmp_path)),
            model_registry=model_registry,
        )
        server = RESTServer(
            settings,
            data_plane=data_plane,
            model_repository_handlers=repo_handlers,
        )
        model_settings = ModelSettings(
            name="fp32-echo-model", implementation=FP32EchoModel
        )
        await model_registry.load(model_settings)
        try:
            async with AsyncClient(app=server._app, base_url="http://test") as client:
                response = await client.post(
                    "/v2/models/fp32-echo-model/infer", json=payload
                )
                assert response.status_code == 200, response.text
                bodies["endpoint"] = response.content
        finally:
            await model_registry.unload(model_settings.name)

        # Leg 2: rest_worker_json renderer, local fallback (no pooling)
        # — must render through the RAW renderer (RawEndpoints), not
        # the standard endpoint (the compact token alone cannot
        # distinguish the two)
        local_bytes, _, raw_used = await render(pool_workers=0, tmp_path=tmp_path)
        bodies["worker_local"] = local_bytes
        assert raw_used, (
            "the local leg did not render through the raw renderer — "
            "route registration may have selected the standard endpoint"
        )
        # Leg 3: rest_worker_json renderer, worker-delegated (pooled)
        content, dispatched, _ = await render(pool_workers=2, tmp_path=tmp_path)
        bodies["worker_delegated"] = content
        from mlserver.rest.worker import RAW_INFER_METHOD

        assert dispatched == [RAW_INFER_METHOD], (
            f"the pooled compact leg dispatched {dispatched} — the "
            "worker-side renderer never encoded the response"
        )
    finally:
        set_json_compact_floats(incoming_compact)

    # The original bytes first: orjson's shortest float32 round-trip
    # text for these values. A parsed comparison cannot catch a path
    # emitting a non-shortest representation (1.10 == 1.1 as floats).
    expected_data = b'"data":[1.1,2.2,3.3]'
    for path, raw in bodies.items():
        assert expected_data in raw, (
            f"the {path} path did not render compact FP32 bytes: "
            f"{raw!r} — expected the shortest-representation token "
            f"{expected_data!r}"
        )
    compact = [1.1, 2.2, 3.3]
    for path, raw in bodies.items():
        data = orjson.loads(raw)["outputs"][0]["data"]
        assert data == compact, (
            f"the {path} path did not render compact FP32: {data} — "
            "compact-floats is inert on a serializer path "
            "(a JSON-mode dump widened the tensor before encoding)"
        )


async def test_compact_floats_per_app_scoping(
    data_plane: DataPlane,
    model_repository_handlers,
    inference_request: InferenceRequest,
    sum_model: MLModel,
    mocker: MockerFixture,
):
    """The compact-floats opt-in is per-app: two apps in one process
    with different settings each render their own FP32 form — an
    embedder building a second app with a different setting does not
    change the first app's output."""
    from mlserver.codecs.json import (
        json_compact_floats_enabled,
        set_json_compact_floats,
    )
    from mlserver.rest.app import create_app
    from mlserver.settings import Settings

    incoming = json_compact_floats_enabled()
    try:
        set_json_compact_floats(False)  # process default

        async def echo_1_1(payload):
            from mlserver.types import InferenceResponse, ResponseOutput, TensorData
            import numpy as np

            return InferenceResponse(
                model_name=sum_model.name,
                outputs=[
                    ResponseOutput(
                        name="out",
                        datatype="FP32",
                        shape=[1],
                        data=TensorData(root=np.array([1.1], dtype=np.float32)),
                    )
                ],
            )

        lookup = mocker.AsyncMock(return_value=sum_model)
        with mocker.patch.object(
            sum_model, "predict", mocker.AsyncMock(side_effect=echo_1_1)
        ):
            with mocker.patch.object(data_plane._model_registry, "get_model", lookup):
                # BOTH apps are created before any request is made: the
                # second app's construction must not change the first
                # app's output (each app's endpoints carry their own
                # setting; nothing leaks at construction time).
                apps = {}
                for compact in (True, False):
                    settings = Settings(
                        rest_json_compact_floats=compact,
                        rest_worker_json=False,
                        rest_binary_tensor=False,
                        metrics_endpoint="",
                    )
                    apps[compact] = create_app(
                        settings, data_plane, model_repository_handlers
                    )

                # compact app AFTER the non-compact app was built, and
                # again after both — order-independent per-app output
                for compact in (True, False, True):
                    async with AsyncClient(
                        app=apps[compact], base_url="http://test"
                    ) as client:
                        resp = await client.post(
                            "/v2/models/sum-model/infer",
                            json=inference_request.model_dump(),
                        )
                    assert resp.status_code == 200, resp.text
                    if compact:
                        assert b'"data":[1.1]' in resp.content, (
                            f"compact app rendered the widened form: "
                            f"{resp.content[-40:]!r}"
                        )
                    else:
                        assert b"1.100000023841858" in resp.content, (
                            f"non-compact app rendered the compact form: "
                            f"{resp.content[-40:]!r}"
                        )

        # The process default is unchanged (the handler's reset restores it)
        assert not json_compact_floats_enabled()
    finally:
        set_json_compact_floats(incoming)


def test_generate_routes_keep_openapi_response_schema(
    data_plane: DataPlane, model_repository_handlers
):
    """The generate routes share the infer handler, which returns a
    pre-encoded Response — FastAPI stops inferring the response
    schema from that annotation, so the routes declare
    response_model explicitly. OpenAPI clients keep the typed
    InferenceResponse for both generate routes (the /infer routes
    already declared it)."""
    from mlserver.rest.app import create_app
    from mlserver.settings import Settings

    app = create_app(
        Settings(rest_worker_json=False, rest_binary_tensor=False, metrics_endpoint=""),
        data_plane,
        model_repository_handlers,
    )
    schema = app.openapi()
    for route in (
        "/v2/models/{model_name}/generate",
        "/v2/models/{model_name}/versions/{model_version}/generate",
    ):
        responses = schema["paths"][route]["post"]["responses"]
        assert "200" in responses, route
        assert "content" in responses["200"], route
        assert "InferenceResponse" in str(responses["200"]), route


async def test_model_content_type_lowercase_is_also_filtered(
    data_plane: DataPlane,
    model_repository_handlers,
    inference_request: InferenceRequest,
    sum_model: MLModel,
    mocker: MockerFixture,
):
    """A model supplying LOWERCASE content-type / content-length
    (the casing many clients echo back) is also filtered — the
    transport-header filter matches case-insensitively. Lowercase
    application headers still pass through."""
    from mlserver.rest.app import create_app
    from mlserver.types import Parameters

    original_predict = sum_model.predict

    async def predict(payload):
        resp = await original_predict(payload)
        resp.parameters = Parameters(
            headers={
                "content-type": "application/octet-stream",
                "content-length": "999",
                "x-model-header": "passes-through",
            }
        )
        return resp

    with mocker.patch.object(
        sum_model, "predict", mocker.AsyncMock(side_effect=predict)
    ):
        lookup = mocker.AsyncMock(return_value=sum_model)
        with mocker.patch.object(data_plane._model_registry, "get_model", lookup):
            data_plane._settings.rest_worker_json = False
            data_plane._settings.rest_binary_tensor = False
            app = create_app(
                data_plane._settings, data_plane, model_repository_handlers
            )
            from httpx import AsyncClient

            async with AsyncClient(app=app, base_url="http://test") as client:
                response = await client.post(
                    "/v2/models/sum-model/infer",
                    json=inference_request.model_dump(),
                )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers.get("x-model-header") == "passes-through"
    assert b"octet" not in response.content, "lowercase model header leaked"


async def test_model_content_type_cannot_relabel_json_response(
    data_plane: DataPlane,
    model_repository_handlers,
    inference_request: InferenceRequest,
    sum_model: MLModel,
    mocker: MockerFixture,
):
    """A model supplying Content-Type (or content-length) in its
    response parameters must not relabel the JSON body the endpoint
    generated — the transport owns the framing headers, the same
    filter the binary endpoint applies. CloudEvents and other
    application headers pass through."""
    from mlserver.rest.app import create_app
    from mlserver.types import Parameters

    original_predict = sum_model.predict

    async def predict(payload):
        resp = await original_predict(payload)
        resp.parameters = Parameters(
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": "999",
                "X-Model-Header": "passes-through",
            }
        )
        return resp

    lookup = mocker.AsyncMock(return_value=sum_model)
    with mocker.patch.object(
        sum_model, "predict", mocker.AsyncMock(side_effect=predict)
    ):
        with mocker.patch.object(data_plane._model_registry, "get_model", lookup):
            data_plane._settings.rest_worker_json = False
            data_plane._settings.rest_binary_tensor = False
            app = create_app(
                data_plane._settings, data_plane, model_repository_handlers
            )
            async with AsyncClient(app=app, base_url="http://test") as client:
                response = await client.post(
                    "/v2/models/sum-model/infer", json=inference_request.model_dump()
                )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["content-length"] != "999"
    # application headers pass through
    assert response.headers.get("x-model-header") == "passes-through"


async def test_compact_floats_two_apps_share_one_worker(
    data_plane: DataPlane,
    model_repository_handlers,
    inference_request: InferenceRequest,
    sum_model: MLModel,
    mocker: MockerFixture,
):
    """Two apps with OPPOSITE compact-floats settings, both created
    BEFORE any request, sharing ONE worker pool through the
    rest_worker_json dispatch: each app's FP32 output honours its own
    setting — the dispatch forwards the app's setting with the
    request and the worker scopes its render, so an app that disabled
    compact output never receives compact text because another app
    enabled it."""
    from mlserver.codecs.json import set_json_compact_floats
    from mlserver.parallel.model import ParallelModel
    from mlserver.rest.app import create_app
    from mlserver.settings import Settings
    from mlserver.types import InferenceResponse, ResponseOutput, TensorData

    async def echo_fp32(payload):
        import numpy as np

        return InferenceResponse(
            model_name=sum_model.name,
            outputs=[
                ResponseOutput(
                    name="out",
                    datatype="FP32",
                    shape=[1],
                    data=TensorData(root=np.array([1.1], dtype=np.float32)),
                )
            ],
        )

    # ONE shared worker pool: both apps' models dispatch through the
    # same ParallelModel dispatcher. The dispatcher RECORDS every
    # dispatch (the assertions below) and renders the reply the way
    # the worker does — honouring the FORWARDED compact flag, so the
    # byte checks fail if the forwarding breaks.
    from types import SimpleNamespace

    from mlserver.codecs.json import encode_to_json_bytes
    from mlserver.rest.worker import RAW_INFER_METHOD, RawReply

    dispatched = []

    async def dispatch_request(message):
        dispatched.append(message)
        from mlserver.codecs.json import (
            json_compact_floats_enabled,
            set_json_compact_floats,
        )

        # the WORKER's render: the forwarded flag scopes the render
        # (process_raw_request reads the envelope field)
        saved = json_compact_floats_enabled()
        set_json_compact_floats(message.compact_floats)
        try:
            response = await echo_fp32(None)
            body = encode_to_json_bytes(
                response.model_dump(
                    exclude_unset=True,
                    context={"_mlserver_internal_render": True},
                ),
                # the vetted internal render: the worker's actual
                # path passes native_numpy=True through
                # encode_inference_response_bytes
                native_numpy=True,
            )
        finally:
            set_json_compact_floats(saved)
        return SimpleNamespace(
            return_value=RawReply(
                body=body,
                headers={"content-type": "application/json"},
                worker_pid=-1,
            )
        )

    dispatcher = mocker.Mock()
    dispatcher.dispatch_request = dispatch_request
    shared_model = ParallelModel(sum_model, dispatcher)
    shared_model.ready = True
    # Batching disabled on the ParallelModel: the raw endpoint's
    # dispatch condition (isinstance ParallelModel AND no batching)
    # routes the requests to the WORKER — a batcher-equipped model
    # would take the local path and never exercise the forwarding
    shared_model._settings = sum_model.settings.model_copy(
        update={"max_batch_size": 0, "max_batch_time": 0.0}
    )

    async def shared_predict(payload):
        return await echo_fp32(payload)

    mocker.patch.object(
        sum_model, "predict", mocker.AsyncMock(side_effect=shared_predict)
    )
    lookup = mocker.AsyncMock(return_value=shared_model)
    with mocker.patch.object(data_plane._model_registry, "get_model", lookup):
        from mlserver.codecs.json import json_compact_floats_enabled

        # save the incoming process default and restore it on exit —
        # the per-request override does NOT change the process
        # default, so a leak here would flip every later test
        # that reads the default without setting it
        saved_compact_default = json_compact_floats_enabled()
        set_json_compact_floats(False)  # process default
        try:
            apps = {}
            for compact in (True, False):
                settings = Settings(
                    rest_json_compact_floats=compact,
                    rest_worker_json=True,
                    rest_binary_tensor=False,
                    metrics_endpoint="",
                )
                apps[compact] = create_app(
                    settings, data_plane, model_repository_handlers
                )
            # BOTH apps exist before any request is made

            # the compact app's request: compact text
            async with AsyncClient(app=apps[True], base_url="http://test") as client:
                resp = await client.post(
                    "/v2/models/sum-model/infer",
                    json=inference_request.model_dump(),
                )
            assert resp.status_code == 200, resp.text
            assert b'"data":[1.1]' in resp.content, resp.content[-40:]

            # the non-compact app's request (same worker, same model):
            # widened text — the other app's setting must not leak
            async with AsyncClient(app=apps[False], base_url="http://test") as client:
                resp = await client.post(
                    "/v2/models/sum-model/infer",
                    json=inference_request.model_dump(),
                )
            assert resp.status_code == 200, resp.text
            assert b"1.100000023841858" in resp.content, resp.content[-40:]
        finally:
            set_json_compact_floats(saved_compact_default)

    # the process default was restored — the leak guard (the
    # per-request override never touches it)
    assert json_compact_floats_enabled() == saved_compact_default

    # BOTH requests dispatched through the shared worker (not the
    # local path), each carrying ITS app's compact flag
    assert len(dispatched) == 2, [m.method_name for m in dispatched]
    assert all(m.method_name == RAW_INFER_METHOD for m in dispatched), [
        m.method_name for m in dispatched
    ]
    assert dispatched[0].compact_floats is True, dispatched[0].method_kwargs
    assert dispatched[1].compact_floats is False, dispatched[1].method_kwargs
