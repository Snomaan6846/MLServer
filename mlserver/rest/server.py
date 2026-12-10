import asyncio
import signal
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import isasyncgen, iscoroutinefunction
from typing import Any, cast
from weakref import ref

import anyio
import uvicorn
from fastapi import HTTPException
from fastapi.routing import APIRoute
from starlette.concurrency import iterate_in_threadpool
from starlette.responses import StreamingResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..settings import Settings
from ..handlers import DataPlane, ModelRepositoryHandlers, get_custom_handlers
from ..model import MLModel
from ..errors import InferencePayloadTooLarge
from ..inference_capacity import bind_input
from ..inference_lifetime import (
    _StreamLifetime,
    inference_cleanup,
    observe_inference_admission,
    own_inference_task,
)
from ..registry import ModelLoadOwner, model_load_owner

from .app import create_app
from .logging import (
    logger,
    disable_health_access_logs,
    clear_uvicorn_access_log_filters,
)


class _NoSignalServer(uvicorn.Server):
    def install_signal_handlers(self):
        pass


class _CustomStreamReceive:
    """Observe disconnect after input completion without stealing body frames."""

    def __init__(self, receive: Receive, empty_body: bool) -> None:
        self._receive = receive
        self._empty_body = empty_body
        self._body_complete = asyncio.Event()
        self._reading = asyncio.Lock()
        self._prefetched: Message | None = None

    async def __call__(self) -> Message:
        if self._prefetched is not None:
            message, self._prefetched = self._prefetched, None
            return message
        async with self._reading:
            if self._prefetched is not None:
                message, self._prefetched = self._prefetched, None
                return message
            message = await self._receive()
            if message["type"] == "http.request" and not message.get(
                "more_body", False
            ):
                self._body_complete.set()
            return message

    async def disconnect(self) -> Message:
        if self._empty_body:
            async with self._reading:
                if not self._body_complete.is_set():
                    while True:
                        message = await self._receive()
                        if message["type"] == "http.disconnect":
                            self._prefetched = message
                            return message
                        if not message.get("more_body", False):
                            self._body_complete.set()
                        # Empty bodies may arrive in several empty ASGI frames.
                        # Preserve a terminal frame (or unexpected actual data)
                        # for a lazy Request.stream() consumer.
                        if message.get("body") or self._body_complete.is_set():
                            self._prefetched = message
                            break
        await self._body_complete.wait()
        while True:
            message = await self._receive()
            if message["type"] == "http.disconnect":
                return message


class _CustomRequestCancellation:
    """Respect framework thread shields and cancel an async model method once."""

    def __init__(self, disconnect_receive: Receive | None = None) -> None:
        self.scope = anyio.CancelScope()
        self.endpoint: asyncio.Task | None = None
        self.streams: list[AsyncGenerator] = []
        self.disconnect_receive = disconnect_receive

    def cancel(self) -> None:
        if self.endpoint is None:
            self.scope.cancel()
        else:
            self.endpoint.cancel()


_custom_request: ContextVar[_CustomRequestCancellation] = ContextVar("custom_request")


async def _iterate_custom_response(stream: AsyncIterator[Any]) -> AsyncGenerator:
    pull = asyncio.Event()
    replies: asyncio.Queue[Any] = asyncio.Queue()
    ended = object()
    lifetime = _StreamLifetime()

    async def drive() -> None:
        with lifetime.activate():
            try:
                while True:
                    await pull.wait()
                    pull.clear()
                    try:
                        chunk = await anext(stream)
                    except StopAsyncIteration:
                        return
                    replies.put_nowait(chunk)
            finally:
                with inference_cleanup():
                    close = getattr(stream, "aclose", None)
                    if close is not None:
                        await close()

    # Keep all generator advancement and cleanup in one task, outside the
    # response's level-triggered AnyIO cancellation scope.
    driver = asyncio.create_task(drive())
    own_inference_task(driver)
    driver.add_done_callback(lambda _: replies.put_nowait(ended))
    try:
        while not driver.done():
            pull.set()
            chunk = await replies.get()
            if chunk is not ended:
                yield chunk
        await driver
    finally:
        if not driver.done():
            lifetime.cancel(driver)
            try:
                await asyncio.shield(driver)
            except asyncio.CancelledError:
                if not driver.cancelled():
                    raise


def _stream_with_disconnect(
    response: StreamingResponse, receive: Receive
) -> Callable[[Send], Awaitable[None]]:
    original = response.stream_response

    async def stream(send: Send) -> None:
        # ASGI 2.4 responses need not listen for disconnect themselves. Keep a
        # cooperative generator cancellable even while it awaits the next chunk.
        with anyio.CancelScope() as scope:

            async def disconnected() -> None:
                try:
                    await response.listen_for_disconnect(receive)
                finally:
                    scope.cancel()

            listener = asyncio.create_task(disconnected())
            try:
                await original(send)
            finally:
                listener.cancel()
                with anyio.CancelScope(shield=True):
                    outcomes = await asyncio.gather(listener, return_exceptions=True)
                error = outcomes[0]
                if isinstance(error, BaseException) and not isinstance(
                    error, asyncio.CancelledError
                ):
                    raise error

    return stream


def _custom_response(response: Any) -> Any:
    if isinstance(response, StreamingResponse):
        iterator = response.body_iterator
        # Starlette wraps synchronous content in this async generator. Keep
        # its AnyIO-shielded thread work on the original cancellation path.
        if isasyncgen(iterator) and iterator.ag_code is iterate_in_threadpool.__code__:
            return response
        stream = _iterate_custom_response(aiter(iterator))
        request = _custom_request.get()
        request.streams.append(stream)
        response.body_iterator = stream
        if request.disconnect_receive is not None:
            setattr(
                response,
                "stream_response",
                _stream_with_disconnect(response, request.disconnect_receive),
            )
    return response


def _async_custom_endpoint(method: Callable) -> Callable:
    @wraps(method)
    async def invoke(*args, **kwargs):
        request = _custom_request.get()
        request.endpoint = asyncio.current_task()
        try:
            return _custom_response(await method(*args, **kwargs))
        finally:
            request.endpoint = None

    return invoke


def _sync_custom_endpoint(method: Callable) -> Callable:
    @wraps(method)
    def invoke(*args, **kwargs):
        return _custom_response(method(*args, **kwargs))

    return invoke


@dataclass(eq=False)
class _CustomRoutes:
    bound_model: MLModel
    owner: ModelLoadOwner
    routes: list[APIRoute]


class RESTServer:
    def __init__(
        self,
        settings: Settings,
        data_plane: DataPlane,
        model_repository_handlers: ModelRepositoryHandlers,
    ):
        self._settings = settings
        self._data_plane = data_plane
        self._model_repository_handlers = model_repository_handlers
        self._inference_waiters: set[asyncio.Task] = set()
        self._inference_handlers: set[asyncio.Future[None]] = set()
        self._custom_routes: set[_CustomRoutes] = set()
        self._app = create_app(
            self._settings,
            data_plane=self._data_plane,
            model_repository_handlers=self._model_repository_handlers,
            track_inference_response=self._track_inference_response,
        )

    async def add_custom_handlers(self, model: MLModel) -> MLModel:
        handlers = get_custom_handlers(model)
        if not handlers:
            return model
        owner = model_load_owner(model)
        start = len(self._app.routes)
        try:
            for custom_handler, handler_method in handlers:
                self._app.add_api_route(
                    custom_handler.rest_path,
                    handler_method,
                    methods=[custom_handler.rest_method],
                )
                route = cast(APIRoute, self._app.routes[-1])
                if iscoroutinefunction(handler_method):
                    # Preserve the bound endpoint used by route removal and the
                    # signature FastAPI already resolved for dependency injection.
                    route.dependant.call = _async_custom_endpoint(handler_method)
                else:
                    route.dependant.call = _sync_custom_endpoint(handler_method)
                route.app = self._track_inference_response(
                    self._track_custom_request(owner, route.app)
                )
        except Exception:
            # Registration is synchronous. Only this call appended these routes.
            del self._app.routes[start:]
            raise
        registration = _CustomRoutes(
            model, owner, cast(list[APIRoute], self._app.routes[start:])
        )
        self._custom_routes.add(registration)
        registered = ref(registration)

        def retire() -> None:
            installed = registered()
            if installed is not None:
                self._discard_custom_routes(installed)

        owner.retire_routes.append(retire)
        previous = model._on_load_failed

        def discard() -> None:
            # Routes call the instance directly, bypassing registry lookup.
            # Revoke them before waiting for abandoned native preparation;
            # retaining resource ownership must not retain serving eligibility.
            try:
                retire()
            finally:
                previous()

        model._on_load_failed = discard

        return model

    def _track_custom_request(self, owner: ModelLoadOwner, app: ASGIApp) -> ASGIApp:
        async def tracked(scope: Scope, receive: Receive, send: Send) -> None:
            admission = self._data_plane._model_registry._admission
            version = scope.get("asgi", {}).get("spec_version", "2.0")
            disconnect_receive = None
            if tuple(map(int, version.split("."))) >= (2, 4):
                headers = dict(scope.get("headers", ()))
                empty_body = headers.get(b"content-length") == b"0" or (
                    scope.get("http_version", "1.1") in {"1.0", "1.1"}
                    and b"content-length" not in headers
                    and b"transfer-encoding" not in headers
                )
                monitor = _CustomStreamReceive(receive, empty_body)
                receive = monitor
                disconnect_receive = monitor.disconnect
            cancellation = _CustomRequestCancellation(disconnect_receive)
            token = _custom_request.set(cancellation)
            try:
                model = owner.model
                with cancellation.scope, admission.accept(
                    model, model.name, model.version
                ):
                    try:
                        await app(scope, receive, send)
                    finally:
                        # A disconnect can happen while the iterator is suspended
                        # at yield, rather than inside its next-chunk await.
                        with anyio.CancelScope(shield=True):
                            for stream in cancellation.streams:
                                await stream.aclose()
            finally:
                _custom_request.reset(token)

        return tracked

    def _limit_inference_input(self, app: ASGIApp) -> ASGIApp:
        async def limited(scope: Scope, receive: Receive, send: Send) -> None:
            with self._data_plane.reserve_input() as reservation, bind_input(
                reservation
            ):
                if reservation is None:
                    await app(scope, receive, send)
                    return

                async def bounded_receive() -> Message:
                    message = await receive()
                    if message["type"] == "http.request":
                        try:
                            reservation.receive(len(message.get("body", b"")))
                        except InferencePayloadTooLarge as error:
                            # FastAPI's request body parser preserves HTTPException.
                            raise HTTPException(
                                error.status_code, str(error)
                            ) from error
                    return message

                await app(scope, bounded_receive, send)

        return limited

    def _track_inference_response(self, app: ASGIApp) -> ASGIApp:
        if self._settings.inference_input_budget_bytes is not None:
            app = self._limit_inference_input(app)

        async def tracked(scope: Scope, receive: Receive, send: Send) -> None:
            waiter = asyncio.current_task()
            assert waiter is not None
            cancellation: _CustomRequestCancellation | None = None

            def admitted() -> None:
                nonlocal cancellation
                if waiter is not None:
                    cancellation = _custom_request.get(None)
                    self._inference_waiters.add(waiter)

            # Uvicorn waits for the ASGI task. Keep handler cleanup owned
            # separately so an expired inference response can let it exit.
            with observe_inference_admission(admitted):
                handler = asyncio.ensure_future(app(scope, receive, send))
            self._inference_handlers.add(handler)
            handler.add_done_callback(self._inference_handler_done)
            try:
                await asyncio.shield(handler)
            except asyncio.CancelledError:
                if cancellation is not None:
                    cancellation.cancel()
                else:
                    handler.cancel()
                raise
            finally:
                self._inference_waiters.discard(waiter)
                # Copied contexts may outlive this HTTP exchange.
                waiter = None
                cancellation = None

        return tracked

    def _inference_handler_done(self, handler: asyncio.Future[None]) -> None:
        self._inference_handlers.remove(handler)
        if not handler.cancelled():
            handler.exception()

    def cancel_inference_responses(self) -> None:
        # An inference handler can still own stream cleanup after its HTTP
        # waiter ends. Uvicorn can continue waiting for other HTTP routes.
        for waiter in self._inference_waiters:
            waiter.cancel()

    async def delete_custom_handlers(self, model: MLModel) -> MLModel:
        for registration in tuple(self._custom_routes):
            if registration.owner.model is model or registration.bound_model is model:
                self._discard_custom_routes(registration)
        return model

    def _discard_custom_routes(self, registration: _CustomRoutes) -> None:
        self._custom_routes.discard(registration)
        routes = {id(route) for route in registration.routes}
        self._app.routes[:] = [
            route for route in self._app.routes if id(route) not in routes
        ]
        registration.routes.clear()

    async def start(self):
        cfg = self._get_config()
        self._server = _NoSignalServer(cfg)
        if self._settings.access_log and not self._settings.debug:
            disable_health_access_logs()

        logger.info(
            "HTTP server running on "
            f"http://{self._settings.host}:{self._settings.http_port}"
        )

        await self._server.serve()

    def _get_config(self):
        kwargs = {}

        if self._settings._custom_rest_server_settings:
            logger.warning(
                "REST custom configuration is out of support. Use as your own risk"
            )
            kwargs.update(self._settings._custom_rest_server_settings)

        kwargs.update(
            {
                "host": self._settings.host,
                "port": self._settings.http_port,
                "root_path": self._settings.root_path,
                "access_log": self._settings.access_log,
            }
        )

        if self._settings.logging_settings:
            # If not None, use ours. Otherwise, let Uvicorn fall back on its
            # own config.
            kwargs.update({"log_config": self._settings.logging_settings})

        return uvicorn.Config(self._app, **kwargs)

    async def stop(self, sig: int | None = None):
        if sig is None:
            # `sig` is no longer optional for `handle_exit` in
            # latest `uvicorn`
            sig = signal.SIGINT

        if hasattr(self, "_server"):
            self._server.handle_exit(sig=sig, frame=None)
        # handle_exit returns immediately; drain runs in serve().
        clear_uvicorn_access_log_filters()
