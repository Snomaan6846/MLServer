from collections.abc import Callable
from fastapi import FastAPI
from fastapi.responses import Response as FastAPIResponse
from fastapi.routing import APIRoute as FastAPIRoute
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from starlette_exporter import PrometheusMiddleware
from starlette.types import ASGIApp

from .endpoints import Endpoints, ModelRepositoryEndpoints
from .requests import Request
from .responses import Response
from .errors import _EXCEPTION_HANDLERS

from ..settings import Settings
from ..handlers import DataPlane, ModelRepositoryHandlers
from ..types import InferenceResponse
from ..tracing import get_tracer_provider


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
        **kwargs,
    ):
        super().__init__(
            *args,
            response_model_exclude_unset=response_model_exclude_unset,
            response_model_exclude_none=response_model_exclude_none,
            response_class=Response,
            **kwargs,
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
    *,
    track_inference_response: Callable[[ASGIApp], ASGIApp] | None = None,
) -> FastAPI:
    # The compact-floats opt-in is per-request scoped: an ASGI middleware sets the
    # ContextVar for the duration of every request, so multiple apps in one process each
    # see their own setting. MLServer.__init__ also sets the process-level default
    # (idempotently) for workers and direct serializer calls outside a request context —
    # embedders bypassing MLServer get their default set here.
    from ..codecs.json import set_json_compact_floats

    set_json_compact_floats(settings.rest_json_compact_floats)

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

            json_infer = RawEndpoints(
                data_plane, compact_floats=settings.rest_json_compact_floats
            ).infer

        binary_infer = BinaryTensorEndpoints(
            data_plane,
            json_infer=json_infer,
            worker_binary=settings.rest_worker_binary,
            compact_floats=settings.rest_json_compact_floats,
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

        infer_endpoint = RawEndpoints(
            data_plane, compact_floats=settings.rest_json_compact_floats
        ).infer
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

    def inference_route(*args, **kwargs) -> APIRoute:
        route = APIRoute(*args, **kwargs)
        if track_inference_response is not None:
            route.app = track_inference_response(route.app)
        return route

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
        inference_route(
            "/v2/models/{model_name}/infer",
            infer_endpoint,
            methods=["POST"],
            response_model=InferenceResponse,
            openapi_extra=inference_openapi,
        ),
        inference_route(
            "/v2/models/{model_name}/versions/{model_version}/infer",
            infer_endpoint,
            methods=["POST"],
            response_model=InferenceResponse,
            openapi_extra=inference_openapi,
        ),
        # Model generate
        # response_model keeps the declared response schema in
        # OpenAPI (the handler returns a pre-encoded Response, which
        # FastAPI serves as-is — the model only documents the route).
        inference_route(
            "/v2/models/{model_name}/generate",
            endpoints.infer,
            methods=["POST"],
            response_model=InferenceResponse,
        ),
        inference_route(
            "/v2/models/{model_name}/versions/{model_version}/generate",
            endpoints.infer,
            methods=["POST"],
            response_model=InferenceResponse,
        ),
        # Model infer_stream
        inference_route(
            "/v2/models/{model_name}/infer_stream",
            endpoints.infer_stream,
            methods=["POST"],
        ),
        inference_route(
            "/v2/models/{model_name}/versions/{model_version}/infer_stream",
            endpoints.infer_stream,
            methods=["POST"],
        ),
        # Model generate_stream
        inference_route(
            "/v2/models/{model_name}/generate_stream",
            endpoints.infer_stream,
            methods=["POST"],
        ),
        inference_route(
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

    # Per-request compact-floats scoping: a pure ASGI middleware sets the ContextVar for
    # the duration of every request (multiple apps in one process each see their own
    # rest_json_compact_floats setting). Zero per-request overhead (no task creation,
    # unlike BaseHTTPMiddleware). Registered outermost so the ContextVar is set before
    # any handler or downstream middleware serializes a response.
    from ..codecs.json import _CompactFloatsFlag

    _compact_flag = settings.rest_json_compact_floats

    class _CompactFloatsASGIMiddleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            # Set the per-request override; the middleware's token
            # reset restores the process default on exit.
            token = _CompactFloatsFlag._override.set(_compact_flag)
            try:
                await self.app(scope, receive, send)
            finally:
                _CompactFloatsFlag._override.reset(token)

    app.add_middleware(_CompactFloatsASGIMiddleware)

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
