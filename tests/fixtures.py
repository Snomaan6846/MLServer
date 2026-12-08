import asyncio
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import random
import string
from pathlib import Path
from typing import List

import numpy as np
from fastapi import Body

try:
    # NOTE: This is used in the EnvModel down below, which tests dynamic
    # loading custom environments.
    # Therefore, it is expected (and alright) that this package is not present
    # some times.
    import sklearn
except ImportError:
    sklearn = None

from collections.abc import AsyncIterator

from mlserver import MLModel
from mlserver.types import (
    Datatype,
    InferenceRequest,
    InferenceResponse,
    ResponseOutput,
    Parameters,
    TensorData,
)
from mlserver.codecs import NumpyCodec, decode_args, StringCodec
from mlserver.handlers.custom import custom_handler
from mlserver.errors import MLServerError


class SumModel(MLModel):
    @custom_handler(rest_path="/my-custom-endpoint")
    async def my_payload(self, payload: list = Body(...)) -> int:
        return sum(payload)

    @custom_handler(rest_path="/custom-endpoint-with-long-response")
    async def long_response_endpoint(self, length: int = Body(...)) -> dict[str, str]:
        alphabet = string.ascii_lowercase
        response = "".join(random.choice(alphabet) for i in range(length))
        return {"foo": response}

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        decoded = self.decode(payload.inputs[0])
        total = decoded.sum(axis=1, keepdims=True)

        output = NumpyCodec.encode_output(name="total", payload=total)
        response = InferenceResponse(
            id=payload.id,
            model_name=self.name,
            model_version=self.version,
            outputs=[output],
        )

        if payload.parameters and payload.parameters.headers:
            # "Echo" headers back prefixed by `x-`
            request_headers = payload.parameters.headers
            response_headers = {}
            for header_name, header_value in request_headers.items():
                if header_name.startswith("x-"):
                    response_headers[header_name] = header_value

            response.parameters = Parameters(headers=response_headers)

        return response


BLOCKED_PREDICTION_VALUE = 987654


class ControlledSumModel(SumModel):
    """Sum runtime with opt-in controls for W3 worker and publication tests."""

    async def load(self) -> bool:
        params = self.settings.parameters
        extra = (params.extra or {}) if params else {}
        barrier = extra.get("runtime_load_barrier")
        if barrier:
            path = Path(barrier)
            (path / "entered").touch()
            while not (path / "release").exists():
                await asyncio.sleep(0.01)
        return await super().load()

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        params = self.settings.parameters
        extra = (params.extra or {}) if params else {}
        barrier = extra.get("runtime_predict_barrier")
        if barrier and BLOCKED_PREDICTION_VALUE in self.decode(payload.inputs[0]):
            path = Path(barrier)
            (path / "entered").touch()
            while not (path / "release").exists():
                await asyncio.sleep(0.01)

        response = await super().predict(payload)
        response.outputs[0].name = extra.get("runtime_output_name", "total")
        if (
            payload.id is not None
            and extra.get("unserializable_response") == payload.id
        ):
            response.parameters = Parameters(unserializable=lambda: None)
        return response


class TextModel(MLModel):
    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        text = StringCodec.decode_input(payload.inputs[0])[0]
        return InferenceResponse(
            model_name=self._settings.name,
            outputs=[
                StringCodec.encode_output(
                    name="output",
                    payload=[text],
                    use_bytes=True,
                ),
            ],
        )


class TextStreamModel(MLModel):
    async def predict_stream(
        self, payloads: AsyncIterator[InferenceRequest]
    ) -> AsyncIterator[InferenceResponse]:
        payload = [_ async for _ in payloads][0]
        text = StringCodec.decode_input(payload.inputs[0])[0]
        words = text.split(" ")

        split_text = []
        for i, word in enumerate(words):
            split_text.append(word if i == 0 else " " + word)

        for word in split_text:
            await asyncio.sleep(0.5)
            yield InferenceResponse(
                model_name=self._settings.name,
                outputs=[
                    StringCodec.encode_output(
                        name="output",
                        payload=[word],
                        use_bytes=True,
                    ),
                ],
            )


class ErrorModel(MLModel):
    error_message = "something really bad happened"

    async def load(self) -> bool:
        if self._settings.parameters:
            barrier = (self._settings.parameters.extra or {}).get(
                "runtime_load_barrier"
            )
            if barrier:
                path = Path(barrier)
                (path / f"runtime-entered-{os.getpid()}").touch()
                while not (path / f"runtime-release-{os.getpid()}").exists():
                    await asyncio.sleep(0.01)

            if getattr(self._settings.parameters, "load_cancelled", False):
                raise asyncio.CancelledError()

            load_error = getattr(self._settings.parameters, "load_error", False)
            if load_error:
                raise MLServerError(self.error_message)

            if getattr(self._settings.parameters, "load_timeout", False):
                raise TimeoutError("runtime artifact read timed out")

            load_returns_false = getattr(
                self._settings.parameters, "load_returns_false", False
            )
            if load_returns_false:
                return False

        return True

    async def unload(self) -> bool:
        if self._settings.parameters:
            unload_error = getattr(self._settings.parameters, "unload_error", False)
            if unload_error:
                raise MLServerError(self.error_message)

            unload_returns_false = getattr(
                self._settings.parameters, "unload_returns_false", False
            )
            if unload_returns_false:
                return False

        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        raise MLServerError(self.error_message)


class SimpleModel(MLModel):
    @decode_args
    async def predict(self, foo: np.ndarray, bar: List[str]) -> np.ndarray:
        return foo.sum(axis=1, keepdims=True)


class SlowModel(MLModel):
    async def load(self) -> bool:
        await asyncio.sleep(10)
        return True

    async def infer(self, payload: InferenceRequest) -> InferenceResponse:
        await asyncio.sleep(10)
        return InferenceResponse(id=payload.id, model_name=self.name, outputs=[])


class EnvModel(MLModel):
    async def load(self):
        self._sklearn_version = sklearn.__version__
        return True

    async def predict(self, inference_request: InferenceRequest) -> InferenceResponse:
        return InferenceResponse(
            model_name=self.name,
            outputs=[
                StringCodec.encode_output("sklearn_version", [self._sklearn_version]),
            ],
        )


class EchoModel(MLModel):
    async def load(self) -> bool:
        print("Echo Model Initialized")
        return await super().load()

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        return InferenceResponse(
            id=payload.id,
            model_name=self.name,
            model_version=self.version,
            outputs=[
                ResponseOutput(
                    name=input.name,
                    shape=input.shape,
                    datatype=input.datatype,
                    data=input.data,
                    parameters=input.parameters,
                )
                for input in payload.inputs
            ],
        )


class DatetimeEchoModel(EchoModel):
    """Echoes the input with datetime objects in the BYTES output
    data: pins the wire_json_scalars conversion of tensor DATA in the
    pre-encoded REST path (a UTC datetime must render with Z on
    /infer, as the base's response-model serialization did — and keep
    orjson's +00:00 on /infer_stream, whose ServerSentEvent encoding
    is unchanged from the base)."""

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        response = await super().predict(payload)
        response.outputs[0].datatype = Datatype.BYTES
        response.outputs[0].data = TensorData(
            root=[
                datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
                datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2))),
            ]
        )
        return response


class ExoticEchoModel(EchoModel):
    """Echoes the input with the full exotic-value mix in the BYTES
    output data (UTC datetime, offset datetime, Decimal, timedelta,
    loose numpy scalar): pins that the frontend and the worker render
    the SAME response byte-identically — one serializer, no
    variations between serving paths."""

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        response = await super().predict(payload)
        response.outputs[0].datatype = Datatype.BYTES
        response.outputs[0].data = TensorData(
            root=[
                datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
                datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2))),
                Decimal("3.14"),
                timedelta(seconds=2),
                np.float32(0.1),
            ]
        )
        return response


class MetadataEchoModel(EchoModel):
    """Echoes the input and attaches exotic-typed response metadata
    (Decimal, timedelta): pins the JSON-mode scalar conversion of the
    response parameters in the pre-encoded REST path."""

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        response = await super().predict(payload)
        # Extra-allow models take non-schema fields directly: they
        # render FLAT in the dumped parameters, matching the base's
        # response-model serialization.
        response.parameters = Parameters(
            decimal=Decimal("3.14"), delta=timedelta(seconds=2)
        )
        response.outputs[0].parameters = Parameters(decimal=Decimal("2.72"))
        return response


class NdarrayMetadataEchoModel(MetadataEchoModel):
    """The metadata echo with an NDARRAY-backed output: pins that the
    native tensor encoding runs even when response parameters are
    present (a list-backed echo would pass without exercising it)."""

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        response = await super().predict(payload)
        response.outputs[0].data = TensorData(
            root=np.array(list(response.outputs[0].data.root), dtype=np.int32)
        )
        return response


class FP32EchoModel(MLModel):
    """Returns a fixed float32 NDARRAY output root: pins the
    compact-floats rendering across every serializer path (the only
    representation the opt-in acts on)."""

    async def load(self) -> bool:
        self.ready = True
        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        arr = np.array([1.1, 2.2, 3.3], dtype=np.float32)
        return InferenceResponse(
            model_name=self.name,
            outputs=[
                ResponseOutput(
                    name="output-0",
                    shape=[1, 3],
                    datatype="FP32",
                    data=arr,
                )
            ],
        )


class DecodeEchoModel(MLModel):
    """Decodes the first input through the model's own decode — codec
    selection included — and echoes the decoded elements: a batched
    singleton decodes exactly as it does unbatched, and a request
    whose standalone decode fails fails its own future. Used by the
    adaptive batching tests to assert per-request outcomes through
    the response futures."""

    async def load(self) -> bool:
        self.ready = True
        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        decoded = self.decode(payload.inputs[0])
        flat = np.asarray(decoded).reshape(-1).tolist()
        return InferenceResponse(
            model_name=self.name,
            outputs=[
                ResponseOutput(
                    name=payload.inputs[0].name,
                    shape=[len(flat), 1],
                    datatype=Datatype.BYTES,
                    data=TensorData(root=flat),
                )
            ],
        )


class BatchAwareModel(MLModel):
    """Returns one row per input row: decodes the merged batch input,
    sums each element, and encodes one output per input. Used by the
    batch merge-isolation test to verify valid response shape and
    content (not just the absence of an exception)."""

    async def load(self) -> bool:
        self.ready = True
        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        import numpy as np
        from mlserver.types import ResponseOutput

        arr = np.asarray(payload.inputs[0].data.root, dtype=np.float32)
        flat = arr.reshape(-1)
        totals = [float(v) for v in flat]
        return InferenceResponse(
            model_name=self.name,
            outputs=[
                ResponseOutput(
                    name="output-0",
                    shape=[len(totals), 1],
                    datatype="FP32",
                    data=TensorData(root=totals),
                )
            ],
        )
