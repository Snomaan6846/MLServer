import asyncio

from mlserver import Settings
from mlserver.handlers import DataPlane, ModelRepositoryHandlers
from mlserver.rest.app import _FrontendIdHeaderMiddleware, create_app

_SUM_MODEL_PAYLOAD = {
    "inputs": [
        {
            "name": "input-0",
            "shape": [1, 3],
            "datatype": "INT32",
            "data": [1, 2, 3],
        }
    ]
}


def _json(payload: dict) -> bytes:
    import json

    return json.dumps(payload).encode()


def _make_scope(method: str, path: str, body: bytes) -> dict:
    return {
        "type": "http",
        "asgi": {"version": "2.3", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }


async def _drive(
    app,
    method: str,
    path: str,
    body: bytes,
    chunk_size: int | None = None,
    count_tasks: bool = False,
) -> dict:
    """Drive one request through the app's full ASGI stack."""
    task_counter = {"n": 0}

    def counting_factory(loop, coro, **kwargs):
        task_counter["n"] += 1
        return asyncio.Task(coro, loop=loop, **kwargs)

    loop = asyncio.get_running_loop()
    if count_tasks:
        loop.set_task_factory(counting_factory)

    if chunk_size is None:
        pending_chunks = [body] if body else []
    else:
        pending_chunks = [
            body[i : i + chunk_size] for i in range(0, len(body), chunk_size)
        ]

    async def receive():
        if pending_chunks:
            chunk = pending_chunks.pop(0)
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": bool(pending_chunks),
            }
        return {"type": "http.disconnect"}

    sent = []

    async def send(message):
        sent.append(message)

    try:
        await app(_make_scope(method, path, body), receive, send)
    finally:
        if count_tasks:
            loop.set_task_factory(None)

    start = next(m for m in sent if m["type"] == "http.response.start")
    header_vals = [
        v.decode()
        for k, v in start["headers"]
        if k.decode().lower() == "x-mlserver-frontend-id"
    ]
    return {
        "status": start["status"],
        "tasks": task_counter["n"],
        "header": header_vals[0] if header_vals else None,
        "messages": sent,
    }


def _build_app(
    settings: Settings,
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
) -> object:
    return create_app(
        settings,
        data_plane=data_plane,
        model_repository_handlers=model_repository_handlers,
    )


async def test_frontend_id_header_on_infer_response(
    settings,
    data_plane,
    model_repository_handlers,
    monkeypatch,
):
    """A supervised frontend (MLSERVER_FRONTEND_ID set) stamps its ID on
    ordinary inference responses."""
    monkeypatch.setenv("MLSERVER_FRONTEND_ID", "7")
    app = _build_app(settings, data_plane, model_repository_handlers)

    result = await _drive(
        app, "POST", "/v2/models/sum-model/infer", _json(_SUM_MODEL_PAYLOAD)
    )
    assert result["status"] == 200, result["status"]
    assert result["header"] == "7"


async def test_frontend_id_header_on_error_response(
    settings,
    data_plane,
    model_repository_handlers,
    monkeypatch,
):
    """Error responses (unknown model -> 404) carry the header too: the
    middleware wraps send for every response the app produces."""
    monkeypatch.setenv("MLSERVER_FRONTEND_ID", "7")
    app = _build_app(settings, data_plane, model_repository_handlers)

    result = await _drive(
        app, "POST", "/v2/models/missing-model/infer", _json(_SUM_MODEL_PAYLOAD)
    )
    assert result["status"] == 404, result["status"]
    assert result["header"] == "7"


async def test_direct_mode_omits_frontend_id_header(
    settings,
    data_plane,
    model_repository_handlers,
    monkeypatch,
):
    """Direct mode (no MLSERVER_FRONTEND_ID) must not install the header:
    clients use its absence to tell direct from supervised serving."""
    monkeypatch.delenv("MLSERVER_FRONTEND_ID", raising=False)
    app = _build_app(settings, data_plane, model_repository_handlers)

    result = await _drive(
        app, "POST", "/v2/models/sum-model/infer", _json(_SUM_MODEL_PAYLOAD)
    )
    assert result["status"] == 200, result["status"]
    assert result["header"] is None


async def test_frontend_id_header_no_task_coordination(
    settings,
    data_plane,
    model_repository_handlers,
    monkeypatch,
):
    """The header middleware must not coordinate tasks around the
    request body. BaseHTTPMiddleware (the @app.middleware("http") path)
    races a task group against every receive() call — 2 extra Tasks per
    body chunk — which profiling showed as avoidable scheduling work on
    large request bodies. A pure ASGI send-wrapper creates none: the
    Task count for a chunked request body must be IDENTICAL with and
    without the header middleware (self-calibrating against the
    batcher's own background tasks)."""
    # ~3.3 MB of FP32 data in 64 KB chunks: 51 receive() calls — 103
    # extra Tasks if the middleware regresses to BaseHTTPMiddleware,
    # zero when correct.
    body = _json(
        {
            "inputs": [
                {
                    "name": "input-0",
                    "shape": [1, 174762],
                    "datatype": "FP32",
                    "data": [1 / 3] * 174762,
                }
            ]
        }
    )
    assert len(body) > 1_000_000  # the body must actually be chunked

    monkeypatch.setenv("MLSERVER_FRONTEND_ID", "7")
    app_with_header = _build_app(settings, data_plane, model_repository_handlers)
    with_header = await _drive(
        app_with_header,
        "POST",
        "/v2/models/sum-model/infer",
        body,
        chunk_size=65536,
        count_tasks=True,
    )
    assert with_header["status"] == 200, with_header["status"]
    assert with_header["header"] == "7"

    monkeypatch.delenv("MLSERVER_FRONTEND_ID")
    app_without_header = _build_app(settings, data_plane, model_repository_handlers)
    without_header = await _drive(
        app_without_header,
        "POST",
        "/v2/models/sum-model/infer",
        body,
        chunk_size=65536,
        count_tasks=True,
    )
    assert without_header["status"] == 200, without_header["status"]
    assert without_header["header"] is None

    assert with_header["tasks"] == without_header["tasks"], (
        f"{with_header['tasks'] - without_header['tasks']} extra Tasks "
        "created for a chunked request body when the header middleware "
        "is active — it wraps receive (BaseHTTPMiddleware task "
        "coordination) instead of only send"
    )


async def test_middleware_passes_receive_through_unchanged():
    """The fix's core property, asserted directly: the app below the
    middleware must get the ORIGINAL receive callable — never wrapped."""
    captured = {}

    async def inner_app(scope, receive, send):
        captured["receive"] = receive
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = _FrontendIdHeaderMiddleware(inner_app, frontend_id="7")

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        pass

    await middleware(
        {"type": "http", "method": "GET", "path": "/", "headers": []},
        receive,
        send,
    )
    assert captured["receive"] is receive


async def test_middleware_forwards_streaming_events_unchanged():
    """Every body event (streaming chunks) must be forwarded verbatim —
    only http.response.start gains the header."""
    sent_by_inner = [
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/event-stream")],
        },
        {"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True},
        {"type": "http.response.body", "body": b"data: 2\n\n", "more_body": True},
        {"type": "http.response.body", "body": b"", "more_body": False},
    ]

    async def inner_app(scope, receive, send):
        for message in sent_by_inner:
            await send(message)

    forwarded = []

    async def send(message):
        forwarded.append(message)

    middleware = _FrontendIdHeaderMiddleware(inner_app, frontend_id="3")
    await middleware(
        {"type": "http", "method": "POST", "path": "/", "headers": []},
        lambda: None,
        send,
    )

    # The response start gains exactly the header; everything else is
    # forwarded by identity — no copies, no mutation, no reordering.
    # (MutableHeaders appends the new header at the end, mutating the
    # message's header list in place.)
    assert len(forwarded) == len(sent_by_inner)
    assert forwarded[0]["type"] == "http.response.start"
    assert forwarded[0]["headers"] == [
        (b"content-type", b"text/event-stream"),
        (b"x-mlserver-frontend-id", b"3"),
    ]
    for original, actual in zip(sent_by_inner[1:], forwarded[1:]):
        assert actual is original


async def test_middleware_passes_non_http_scopes_through():
    """Lifespan (and any non-http) scopes must bypass the header logic —
    the server's startup depends on it."""

    async def inner_app(scope, receive, send):
        await send({"type": "lifespan.startup.complete"})

    forwarded = []

    async def send(message):
        forwarded.append(message)

    middleware = _FrontendIdHeaderMiddleware(inner_app, frontend_id="7")
    await middleware({"type": "lifespan"}, lambda: None, send)

    assert forwarded == [{"type": "lifespan.startup.complete"}]
