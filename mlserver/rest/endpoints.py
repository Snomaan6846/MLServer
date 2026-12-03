from fastapi.requests import Request
from fastapi.responses import Response, HTMLResponse, StreamingResponse
from fastapi.openapi.docs import get_swagger_ui_html

from collections.abc import AsyncIterator

from ..types import (
    MetadataModelResponse,
    MetadataServerResponse,
    InferenceRequest,
    InferenceResponse,
    RepositoryIndexRequest,
    RepositoryIndexResponse,
    RuntimeSecurityResponse,
)
from ..handlers import DataPlane, ModelRepositoryHandlers
from ..utils import insert_headers, extract_headers

from .responses import ServerSentEvent
from .openapi import get_openapi_schema, get_model_schema_uri, get_model_schema
from .utils import (
    _RESPONSE_ADAPTER,
    encode_inference_response_bytes,
    to_status_code,
)


class Endpoints:
    """
    Implementation of REST endpoints.
    These take care of the REST/HTTP-specific things and then delegate the
    business logic to the internal handlers.
    """

    def __init__(self, data_plane: DataPlane):
        self._data_plane = data_plane

    async def live(self) -> Response:
        is_live = await self._data_plane.live()
        return Response(status_code=to_status_code(is_live))

    async def ready(self) -> Response:
        is_ready = await self._data_plane.ready()
        return Response(status_code=to_status_code(is_ready))

    async def openapi(self) -> dict:
        return get_openapi_schema()

    async def docs(self) -> HTMLResponse:
        openapi_url = "/v2/docs/dataplane.json"
        title = "MLServer API Docs"
        return get_swagger_ui_html(openapi_url=openapi_url, title=title)

    async def model_openapi(
        self, model_name: str, model_version: str | None = None
    ) -> dict:
        # NOTE: Right now, we use the `model_metadata` method to check that the
        # model exists.
        # In the future, we will use this metadata to fill in more model
        # details in the schema (e.g. expected inputs, etc.).
        await self._data_plane.model_metadata(model_name, model_version)
        return get_model_schema(model_name, model_version)

    async def model_docs(
        self, model_name: str, model_version: str | None = None
    ) -> HTMLResponse:
        # NOTE: Right now, we use the `model_metadata` method to check that the
        # model exists.
        # In the future, we will use this metadata to fill in more model
        # details in the schema (e.g. expected inputs, etc.).
        await self._data_plane.model_metadata(model_name, model_version)
        openapi_url = get_model_schema_uri(model_name, model_version)

        title = f"MLServer API Docs - {model_name}"
        if model_version:
            title = f"{title} ({model_version})"

        return get_swagger_ui_html(openapi_url=openapi_url, title=title)

    async def model_ready(
        self, model_name: str, model_version: str | None = None
    ) -> Response:
        is_ready = await self._data_plane.model_ready(model_name, model_version)
        return Response(status_code=to_status_code(is_ready))

    async def metadata(self) -> MetadataServerResponse:
        return await self._data_plane.metadata()

    async def runtimes(self) -> RuntimeSecurityResponse:
        return await self._data_plane.runtimes()

    async def model_metadata(
        self, model_name: str, model_version: str | None = None
    ) -> MetadataModelResponse:
        return await self._data_plane.model_metadata(model_name, model_version)

    async def infer(
        self,
        raw_request: Request,
        payload: InferenceRequest,
        model_name: str,
        model_version: str | None = None,
    ) -> Response:
        # Pre-encoded response (the unary fast path): FastAPI skips
        # response_model serialization for pre-built Response returns,
        # so the python-mode model_dump runs — the ndarray root flows
        # to orjson's OPT_SERIALIZE_NUMPY and renders straight from
        # the buffer (no tolist, no object-tree walk).
        # Byte-identical output to the list path is
        # pinned by the wire-identity suite. CloudEvents response
        # headers (extract_headers) move onto the returned Response —
        # the injected raw_response is ignored when a Response is
        # returned, so its headers would be lost otherwise.
        request_headers = dict(raw_request.headers)
        insert_headers(payload, request_headers)

        inference_response = await self._data_plane.infer(
            payload, model_name, model_version
        )

        # The route previously declared response_model=InferenceResponse,
        # so FastAPI validated (and coerced) the model's
        # output before rendering — a duck-typed response became a
        # valid InferenceResponse. Returning a Response object here
        # makes FastAPI skip that validation, so it is applied
        # explicitly — the SAME call the worker JSON path makes (the
        # asymmetry served 200 on one path, 500 on the other). Exact-
        # class instances pass through unvalidated (pydantic's
        # revalidate_instances='never' default): the happy path is
        # O(1). Binary and stream paths stay unvalidated, matching
        # the pre-change behavior (FastAPI skips response_model for handlers
        # returning Response objects, and the stream route never
        # declared one).
        checked = _RESPONSE_ADAPTER.validate_python(
            inference_response, from_attributes=True
        )

        # Extract (and clear) the transport headers BEFORE
        # serialization: extract_headers mutates
        # parameters.headers to None, so serializing first would leak
        # every request header (x-*, Ce-*) into the response body —
        # the ordering the response-model validation path guaranteed
        # implicitly by extracting before returning the model.
        response_headers = extract_headers(checked)

        # The transport owns the framing headers (the same filter the
        # binary endpoint applies): a model-supplied content-type must
        # not relabel the JSON body, and content-length must stay the
        # generated one. CloudEvents and other application headers
        # pass through.
        response_headers = {
            key: value
            for key, value in (response_headers or {}).items()
            if str(key).lower()
            not in ("content-type", "content-length", "inference-header-content-length")
        }

        # One serializer for the frontend and the worker (see
        # utils.encode_inference_response_bytes): native tensor
        # encoding with the metadata's JSON-mode scalar conversion.
        content = encode_inference_response_bytes(checked)
        response = Response(content=content, media_type="application/json")
        if response_headers:
            response.headers.update(response_headers)

        return response

    async def infer_stream(
        self,
        raw_request: Request,
        payload: InferenceRequest,
        model_name: str,
        model_version: str | None = None,
    ) -> StreamingResponse:

        request_headers = dict(raw_request.headers)
        insert_headers(payload, request_headers)

        async def payloads_generator(
            payload: InferenceRequest,
        ) -> AsyncIterator[InferenceRequest]:
            yield payload

        payloads = payloads_generator(payload)
        infer_stream = self._data_plane.infer_stream(
            payloads, model_name, model_version
        )

        sse_stream = _as_sse(infer_stream)
        return StreamingResponse(content=sse_stream, media_type="text/event-stream")


async def _as_sse(
    infer_stream: AsyncIterator[InferenceResponse],
) -> AsyncIterator[bytes]:
    """
    Helper to convert all the responses coming out of a generator to a
    Server-Sent Event object.
    """
    async for inference_response in infer_stream:
        # TODO: How should we send headers back?
        # response_headers = extract_headers(inference_response)
        yield ServerSentEvent(inference_response).encode()


class ModelRepositoryEndpoints:
    def __init__(self, handlers: ModelRepositoryHandlers):
        self._handlers = handlers

    async def index(self, payload: RepositoryIndexRequest) -> RepositoryIndexResponse:
        return await self._handlers.index(payload)

    async def load(self, model_name: str) -> Response:
        loaded = await self._handlers.load(name=model_name)
        return Response(status_code=to_status_code(loaded))

    async def unload(self, model_name: str) -> Response:
        unloaded = await self._handlers.unload(name=model_name)
        return Response(status_code=to_status_code(unloaded))
