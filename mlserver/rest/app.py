from collections.abc import Callable
from fastapi import FastAPI
from fastapi.responses import Response as FastAPIResponse
from fastapi.routing import APIRoute as FastAPIRoute
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Receive, Scope, Send

from starlette_exporter import PrometheusMiddleware

from .endpoints import Endpoints, ModelRepositoryEndpoints
from .requests import Request
from .responses import Response
from .errors import _EXCEPTION_HANDLERS

import os

from ..settings import Settings
from ..handlers import DataPlane, ModelRepositoryHandlers
from ..types import InferenceResponse
from ..tracing import get_tracer_provider


class _FrontendIdHeaderMiddleware:
    """Adds the x-mlserver-frontend-id header to every HTTP response."""

    def __init__(self, app: ASGIApp, frontend_id: str) -> None:
        self.app = app
        self._frontend_id = frontend_id

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_frontend_id(message) -> None:
            # Only the response start is modified; body events (including
            # streaming chunks) pass through unchanged, and receive is
            # never wrapped — no task coordination around the request.
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).append(
                    "x-mlserver-frontend-id", self._frontend_id
                )
            await send(message)

        await self.app(scope, receive, send_with_frontend_id)


class APIRoute(FastAPIRoute):
    """
    Custom route to use our own Request handler.
    """

    def __init__(
        self,
        *args,
        response_model_exclude_unset=True,
        response_model_exclude_none=True,
        response_class=Response,
        **kwargs
    ):
        super().__init__(
            *args,
            response_model_exclude_unset=response_model_exclude_unset,
            response_model_exclude_none=response_model_exclude_none,
            response_class=Response,
            **kwargs
        )

    def get_route_handler(self) -> Callable:
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> FastAPIResponse:
            request = Request(request.scope, request.receive)
            return await original_route_handler(request)

        return custom_route_handler


def create_app(
    settings: Settings,
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
) -> FastAPI:
    endpoints = Endpoints(data_plane)
    model_repository_endpoints = ModelRepositoryEndpoints(model_repository_handlers)

    infer_endpoint: Callable = endpoints.infer
    inference_openapi = None
    if settings.rest_binary_tensor:
        from .binary_endpoints import BinaryTensorEndpoints

        # JSON bodies keep the rest_worker_json worker path when both
        # settings are enabled; binary frames always take the binary
        # endpoint, which routes ordinary JSON requests to json_infer.
        json_infer = None
        if settings.rest_worker_json:
            from .worker import RawEndpoints

            json_infer = RawEndpoints(data_plane).infer

        binary_infer = BinaryTensorEndpoints(
            data_plane, json_infer=json_infer, worker_binary=settings.rest_worker_binary
        ).infer

        async def infer_with_binary(
            request: Request,
            model_name: str,
            model_version: str | None = None,
        ) -> FastAPIResponse:
            return await binary_infer(request, model_name, model_version)

        infer_endpoint = infer_with_binary
        inference_openapi = {
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/InferenceRequest"}
                    },
                    "application/octet-stream": {
                        "description": (
                            "Binary tensor data (KServe v2 binary tensor "
                            "extension: JSON header + raw tensor bytes, "
                            "with Inference-Header-Content-Length)"
                        )
                    },
                },
            },
        }
    elif settings.rest_worker_json:
        from .worker import RawEndpoints

        infer_endpoint = RawEndpoints(data_plane).infer
        # A Request argument avoids frontend JSON conversion. Preserve the
        # public body schema even though FastAPI no longer parses it here.
        inference_openapi = {
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/InferenceRequest"}
                    }
                },
            }
        }

    routes = [
        # Model ready
        APIRoute(
            "/v2/models/{model_name}/ready",
            endpoints.model_ready,
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}/ready",
            endpoints.model_ready,
        ),
        # Model infer
        APIRoute(
            "/v2/models/{model_name}/infer",
            infer_endpoint,
            methods=["POST"],
            response_model=InferenceResponse,
            openapi_extra=inference_openapi,
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}/infer",
            infer_endpoint,
            methods=["POST"],
            response_model=InferenceResponse,
            openapi_extra=inference_openapi,
        ),
        # Model generate (same handler as /infer; response_model kept
        # explicit — the handler's -> Response return annotation no
        # longer carries the schema)
        APIRoute(
            "/v2/models/{model_name}/generate",
            endpoints.infer,
            methods=["POST"],
            response_model=InferenceResponse,
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}/generate",
            endpoints.infer,
            methods=["POST"],
            response_model=InferenceResponse,
        ),
        # Model infer_stream
        APIRoute(
            "/v2/models/{model_name}/infer_stream",
            endpoints.infer_stream,
            methods=["POST"],
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}/infer_stream",
            endpoints.infer_stream,
            methods=["POST"],
        ),
        # Model generate_stream
        APIRoute(
            "/v2/models/{model_name}/generate_stream",
            endpoints.infer_stream,
            methods=["POST"],
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}/generate_stream",
            endpoints.infer_stream,
            methods=["POST"],
        ),
        # Model metadata
        APIRoute(
            "/v2/models/{model_name}",
            endpoints.model_metadata,
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}",
            endpoints.model_metadata,
        ),
        # Model docs
        APIRoute(
            "/v2/models/{model_name}/docs/dataplane.json",
            endpoints.model_openapi,
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}/docs/dataplane.json",
            endpoints.model_openapi,
        ),
        APIRoute(
            "/v2/models/{model_name}/docs",
            endpoints.model_docs,
        ),
        APIRoute(
            "/v2/models/{model_name}/versions/{model_version}/docs",
            endpoints.model_docs,
        ),
        # Liveness and readiness
        APIRoute("/v2/health/live", endpoints.live),
        APIRoute("/v2/health/ready", endpoints.ready),
        # Server docs
        APIRoute(
            "/v2/docs/dataplane.json",
            endpoints.openapi,
        ),
        APIRoute(
            "/v2/docs",
            endpoints.docs,
        ),
        # Server metadata
        APIRoute(
            "/v2",
            endpoints.metadata,
        ),
        # Runtime security information
        APIRoute(
            "/v2/runtimes",
            endpoints.runtimes,
        ),
    ]

    routes += [
        # Model Repository API
        APIRoute(
            "/v2/repository/index",
            model_repository_endpoints.index,
            methods=["POST"],
        ),
        APIRoute(
            "/v2/repository/models/{model_name}/load",
            model_repository_endpoints.load,
            methods=["POST"],
        ),
        APIRoute(
            "/v2/repository/models/{model_name}/unload",
            model_repository_endpoints.unload,
            methods=["POST"],
        ),
    ]

    app = FastAPI(
        debug=settings.debug,
        routes=routes,  # type: ignore
        default_response_class=Response,
        exception_handlers=_EXCEPTION_HANDLERS,  # type: ignore
        docs_url=None,
        redoc_url=None,
    )

    if settings.tracing_server:
        tracer_provider = get_tracer_provider(settings)
        excluded_urls = ",".join(
            [
                "/v2/health/live",
                "/v2/health/ready",
            ]
        )

        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=tracer_provider,
            excluded_urls=excluded_urls,
        )

    app.router.route_class = APIRoute

    frontend_id = os.environ.get("MLSERVER_FRONTEND_ID")
    if frontend_id is not None:
        # Makes SO_REUSEPORT distribution observable from clients;
        # only set in multi-frontend mode. A pure ASGI middleware
        # (wrapping send only) rather than @app.middleware("http"):
        # BaseHTTPMiddleware routes every request-body chunk through
        # an anyio task-group race, which profiling showed as extra
        # scheduling work on large request bodies. Added before the
        # gzip/CORS/metrics middleware below, so those still wrap it.
        app.add_middleware(_FrontendIdHeaderMiddleware, frontend_id=frontend_id)

    if settings.gzip_enabled:
        # GZip middleware does not work with streaming
        # see here: https://github.com/encode/starlette/issues/20#issuecomment-704106436
        app.add_middleware(GZipMiddleware)

    if settings.cors_settings is not None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_settings.allow_origins,
            allow_credentials=settings.cors_settings.allow_credentials,
            allow_methods=settings.cors_settings.allow_methods,
            allow_headers=settings.cors_settings.allow_headers,
            max_age=settings.cors_settings.max_age,
        )

    if settings.metrics_endpoint:
        app.add_middleware(
            PrometheusMiddleware,
            app_name="mlserver",
            prefix=settings.metrics_rest_server_prefix,
            # TODO: Should we also exclude model's health endpoints?
            skip_paths=[
                settings.metrics_endpoint,
                "/v2/health/live",
                "/v2/health/ready",
            ],
        )

    return app
