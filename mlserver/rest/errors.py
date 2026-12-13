from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
from starlette.responses import JSONResponse, Response as StarletteResponse

from .responses import Response
from ..errors import MLServerError


class APIErrorResponse(BaseModel):
    error: str | None = None


async def handle_mlserver_error(request: Request, exc: MLServerError) -> Response:
    err_res = APIErrorResponse(error=str(exc))
    return Response(status_code=exc.status_code, content=err_res.model_dump())


def _generic_validation_detail() -> dict:
    """A location-free degraded body matching the OpenAPI schema
    (detail is an ARRAY of validation records): one fixed entry with
    no echoed context and no framework internals."""
    return {
        "detail": [
            {
                "type": "validation_error",
                "loc": ["body"],
                "msg": "Invalid request",
            }
        ]
    }


async def handle_request_validation_error(
    request: Request, exc: RequestValidationError
) -> StarletteResponse:
    # Render body-validation errors with the same orjson Response as the
    # rest of the engine (FastAPI's default renders via stdlib json).
    try:
        detail = {"detail": jsonable_encoder(exc.errors())}
    except Exception:
        # The encoder itself can raise (a pydantic error context with a type FastAPI has
        # no encoder for): the handler must not fail, or a client-triggerable validation
        # error becomes a 500. The degraded body is a generic record — never str(exc),
        # whose content is framework-version-dependent and could carry server-internal
        # details to the client.
        return JSONResponse(status_code=422, content=_generic_validation_detail())
    # orjson rejects values stdlib json accepts (a validation error echoing an
    # integer above the 64-bit range), and stdlib rejects values orjson accepts
    # (json.dumps(allow_nan=False) raises on a NaN riding next to it): escalate
    # orjson Response → stdlib JSONResponse → the generic record. The handler
    # must never fail for a client-triggerable validation error.
    for render in (
        lambda: Response(status_code=422, content=detail),
        lambda: JSONResponse(status_code=422, content=detail),
    ):
        try:
            return render()
        except Exception:
            continue
    return JSONResponse(status_code=422, content=_generic_validation_detail())


_EXCEPTION_HANDLERS = {
    MLServerError: handle_mlserver_error,
    RequestValidationError: handle_request_validation_error,
}
