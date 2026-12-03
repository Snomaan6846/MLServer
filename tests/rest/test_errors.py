import json
from unittest.mock import Mock

from httpx import AsyncClient


async def test_validation_error_big_int_falls_back_to_stdlib_json():
    """A validation error echoing an integer above orjson's 64-bit
    range must still render as a clean 422: the orjson Response raises
    on such values, and the handler falls back to stdlib JSON instead
    of failing itself (a 500 for a client-triggerable error)."""
    from fastapi.exceptions import RequestValidationError

    from mlserver.rest.errors import handle_request_validation_error

    exc = RequestValidationError(
        [
            {
                "type": "string_type",
                "loc": ("body", "id"),
                "msg": "Input should be a valid string",
                "input": 10**30,
            }
        ]
    )
    response = await handle_request_validation_error(Mock(), exc)

    assert response.status_code == 422
    body = json.loads(response.body)
    assert body["detail"][0]["input"] == 10**30


async def test_validation_error_big_int_and_nan_stays_422():
    """The stdlib fallback itself must be guarded: json.dumps runs
    with allow_nan=False, so a detail echoing BOTH an oversized
    integer (which forced the fallback from orjson) and a NaN makes
    the stdlib render raise too — the handler degrades to the string
    form instead of escaping as an unhandled 500."""
    from fastapi.exceptions import RequestValidationError

    from mlserver.rest.errors import handle_request_validation_error

    exc = RequestValidationError(
        [
            {
                "type": "string_type",
                "loc": ("body", "id"),
                "msg": "Input should be a valid string",
                "input": 10**30,
            },
            {
                "type": "float_type",
                "loc": ("body", "threshold"),
                "msg": "Input should be a valid number",
                "input": float("nan"),
            },
        ]
    )
    response = await handle_request_validation_error(Mock(), exc)

    assert response.status_code == 422
    body = json.loads(response.body)
    # The compound detail cannot render as JSON — the generic record
    # is the last resort: a fixed array entry with no input echo.
    assert isinstance(body["detail"], list) and len(body["detail"]) == 1
    assert body["detail"][0]["type"] == "validation_error"


async def test_validation_error_unencodable_context_stays_422():
    """A pydantic error context carrying an object FastAPI's encoder
    cannot handle must not fail the handler — that would turn a
    client-triggerable validation error into a 500."""
    from fastapi.exceptions import RequestValidationError

    from mlserver.rest.errors import handle_request_validation_error

    class Unencodable:
        # No __dict__: jsonable_encoder's fallbacks (dict(), vars())
        # both fail and it raises ValueError.
        __slots__ = ()

    exc = RequestValidationError(
        [
            {
                "type": "value_error",
                "loc": ("body", "inputs"),
                "msg": "bad value",
                "input": Unencodable(),
            }
        ]
    )
    response = await handle_request_validation_error(Mock(), exc)

    assert response.status_code == 422
    body = json.loads(response.body)
    assert isinstance(body["detail"], list) and len(body["detail"]) == 1
    assert body["detail"][0]["type"] == "validation_error"


async def test_infer_validation_error_renders_orjson(rest_client: AsyncClient):
    # The RequestValidationError handler renders through the engine's orjson
    # Response: the echoed input's scientific-notation floats use orjson's
    # single-digit exponent (1e-7), not stdlib json's (1e-07).
    endpoint = "/v2/models/sum-model/infer"
    response = await rest_client.post(endpoint, json={"inputs": {"bad": 1e-7}})

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/json")
    detail = response.json()["detail"]
    assert detail[0]["type"] == "list_type"
    assert detail[0]["loc"] == ["body", "inputs"]
    assert b"1e-7" in response.content
    assert b"1e-07" not in response.content


async def test_validation_error_fallbacks_never_leak_internals():
    """Both degraded fallback bodies are generic records: no echoed
    input values, no framework source locations — the body content
    is a fixed string, version-independent (defense in depth for
    CWE-209: a future framework change to the exception's string
    form cannot carry server internals to the client)."""
    from fastapi.exceptions import RequestValidationError

    from mlserver.rest.errors import handle_request_validation_error

    exc = RequestValidationError(
        [
            {
                "type": "string_type",
                "loc": ("body", "id"),
                "msg": "Input should be a valid string",
                "input": 10**30,
            },
            {
                "type": "float_type",
                "loc": ("body", "threshold"),
                "msg": "Input should be a valid number",
                "input": float("nan"),
            },
        ]
    )
    response = await handle_request_validation_error(Mock(), exc)
    assert response.status_code == 422
    body = json.loads(response.body)
    # the degraded body: a fixed array entry, no input echo
    assert isinstance(body["detail"], list) and len(body["detail"]) == 1
    assert body["detail"][0]["type"] == "validation_error"
    assert "1000000000000000000000000000000" not in str(body["detail"])
