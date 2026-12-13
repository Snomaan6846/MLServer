import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing

from fastapi.requests import Request
from fastapi.responses import Response, HTMLResponse, StreamingResponse
from fastapi.openapi.docs import get_swagger_ui_html
from starlette.requests import ClientDisconnect
from starlette.types import Message, Receive, Scope, Send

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
from ..codecs.json import json_compact_floats_scope, set_json_compact_floats_override

from .responses import ServerSentEvent
from .openapi import get_openapi_schema, get_model_schema_uri, get_model_schema
from .utils import (
    response_adapter,
    encode_inference_response_bytes,
    filter_transport_headers,
    to_status_code,
)


class Endpoints:
    """
    Implementation of REST endpoints.
    These take care of the REST/HTTP-specific things and then delegate the
    business logic to the internal handlers.
    """

    def __init__(self, data_plane: DataPlane, compact_floats: bool | None = None):
        self._data_plane = data_plane
        # This app's compact-FP32 rendering opt-in (None: process default).
        self._compact_floats = compact_floats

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
        # Pre-encoded unary response: returning a Response skips
        # FastAPI's response_model serialization, so the python-mode
        # model_dump renders the ndarray root straight from the buffer
        # (no tolist, no object-tree walk; byte-identical output pinned
        # by the wire-identity suite). CloudEvents response headers
        # move onto the returned Response — the injected raw_response
        # is ignored when a Response is returned.
        # (A comment, NOT a docstring: FastAPI promotes endpoint
        # docstrings into the OpenAPI operation description — internal
        # implementation language must not leak to API clients.)
        # Task-scoped: the override cannot leak across requests.
        with json_compact_floats_scope(self._compact_floats):
            request_headers = dict(raw_request.headers)
            insert_headers(payload, request_headers)

            inference_response = await self._data_plane.infer(
                payload, model_name, model_version
            )

            # FastAPI's response_model validation is gone (a Response
            # return skips it): exact InferenceResponse short-circuits;
            # duck-typed responses go through the schema adapter
            # (nested tensors unvalidated — revalidate_instances='never').
            checked = (
                inference_response
                if type(inference_response) is InferenceResponse
                else response_adapter.validate_python(
                    inference_response, from_attributes=True
                )
            )

            # Extract-and-clear transport headers BEFORE serialization:
            # extract_headers mutates parameters.headers — serializing
            # first would leak request headers (x-*, Ce-*) into the body.
            response_headers = extract_headers(checked)
            response_headers = filter_transport_headers(response_headers or {})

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
        # No reset: the stream's chunks render after this method returns,
        # in a child task of this request — asyncio copies the context
        # into it, so the override stays bounded by this request.
        if self._compact_floats is not None:
            set_json_compact_floats_override(self._compact_floats)

        request_headers = dict(raw_request.headers)
        insert_headers(payload, request_headers)

        async def payloads_generator(
            payload: InferenceRequest,
        ) -> AsyncIterator[InferenceRequest]:
            yield payload

        payloads = payloads_generator(payload)
        return _InferenceStreamResponse(
            self._data_plane, payloads, model_name, model_version
        )


class _InferenceStreamResponse(StreamingResponse):
    def __init__(
        self,
        data_plane: DataPlane,
        payloads: AsyncIterator[InferenceRequest],
        name: str,
        version: str | None,
    ) -> None:
        self._data_plane = data_plane
        self._payloads = payloads
        self._name = name
        self._version = version
        super().__init__(iter(()), media_type="text/event-stream")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Select before committing HTTP headers, including when draining
        # rejects the stream before its first prediction.
        async with self._data_plane._infer_contextmanager(
            self._name, self._version
        ) as model:
            stream = self._data_plane._predict_stream(self._payloads, model)
            async with aclosing(stream), aclosing(_as_sse(stream)) as body:
                self.body_iterator = body
                await self._stream_until_disconnect(receive, send)
                if self.background is not None:
                    await self.background()

    async def _stream_until_disconnect(self, receive: Receive, send: Send) -> None:
        # A prediction can wait indefinitely between chunks. Listen for the
        # disconnect even when there is no next HTTP write to detect it.
        async def send_chunk(message: Message) -> None:
            try:
                await send(message)
            except OSError as exc:
                raise ClientDisconnect() from exc

        response = asyncio.create_task(self.stream_response(send_chunk))
        disconnect = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            done, _ = await asyncio.wait(
                (response, disconnect), return_when=asyncio.FIRST_COMPLETED
            )
            if response in done:
                response.result()
            if disconnect in done:
                try:
                    disconnect.result()
                except OSError as exc:
                    raise ClientDisconnect() from exc
        finally:
            for task in (response, disconnect):
                if not task.done():
                    task.cancel()
            await asyncio.gather(response, disconnect, return_exceptions=True)


async def _as_sse(
    infer_stream: AsyncIterator[InferenceResponse],
) -> AsyncGenerator[bytes, None]:
    """
    Helper to convert all the responses coming out of a generator to a
    Server-Sent Event object.
    """
    async for inference_response in infer_stream:
        # The stream applies the same response middleware as the unary
        # path, stamping transport headers (Ce-*) onto
        # parameters.headers — extract them BEFORE encoding, exactly as
        # the unary path does, or they serialize into the body. SSE
        # carries no per-event headers, so there is nothing to forward:
        # the HTTP response headers were committed when the stream
        # opened.
        extract_headers(inference_response)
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
