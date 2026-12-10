from typing import Any
from gzip import GzipFile, decompress as gzip_decompress
from io import BytesIO
from fastapi import HTTPException

from ..inference_capacity import current_input
from fastapi import Request as _Request

try:
    import orjson
except ImportError:
    orjson = None  # type: ignore


class Request(_Request):
    """
    Custom request class which uses `orjson` if present.
    Otherwise, it falls back to the standard FastAPI request.
    """

    async def body(self) -> bytes:
        if not hasattr(self, "_body"):
            body = await super().body()
            if "gzip" in self.headers.getlist("Content-Encoding"):
                reservation = current_input.get()
                if reservation is None:
                    body = gzip_decompress(body)
                else:
                    with GzipFile(fileobj=BytesIO(body)) as compressed:
                        body = compressed.read(reservation.limit + 1)
                    if len(body) > reservation.limit:
                        raise HTTPException(
                            413, f"Inference input exceeds {reservation.limit} bytes"
                        )
            self._body = body
        return self._body

    async def json(self) -> Any:
        if orjson is None:
            return await super().json()

        if not hasattr(self, "_json"):
            body = await self.body()
            self._json = orjson.loads(body)

        return self._json
