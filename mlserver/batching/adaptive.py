import asyncio
from contextvars import ContextVar
from time import monotonic

from asyncio import Future, Queue, Task
from contextlib import aclosing
from functools import partial, wraps
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import status

from ..errors import MLServerError
from ..inference_lifetime import (
    InferenceUses,
    current_inference_uses,
    own_inference_task,
    retain_inference,
    use_inference,
)
from ..logging import logger
from ..model import MLModel
from ..types import (
    InferenceRequest,
    InferenceResponse,
)
from ..utils import (
    ThrottledWarning,
    generate_uuid,
    schedule_with_callback,
    get_wrapped_method,
)
from .. import metrics

from .requests import BatchedRequests

_AdaptiveBatchingAttr = "__adaptive_batching__"
_AdaptiveBatcherStreamingTask: ContextVar[Task[Any] | None] = ContextVar(
    "adaptive_batcher_streaming_task", default=None
)


class InvalidBatchingMethod(MLServerError):
    def __init__(self, method_name: str, reason: str | None = None):
        msg = f"Method {method_name} can't be used for adaptive batching"
        if reason:
            msg += f": {reason}"

        super().__init__(msg)


# Warning throttle: a flood of malformed batches (or non-convertible tensors) must not
# log per occurrence — one warning per window, with the suppressed count carried into
# the next one. Tests fire the first occurrence, which always logs.
_WARN_WINDOW_SECONDS = 60.0


_merge_warn_throttle = ThrottledWarning(_WARN_WINDOW_SECONDS)


def _warn_batch_merge_failed(err: BaseException, count: int, ids: str) -> None:
    """Log a failed batch merge at most once per window. Type name
    only: the exception message carries the offending payload's value
    (e.g. a failed dtype conversion quotes the input), which must not
    land in logs. The internal IDs are server-generated."""
    _merge_warn_throttle.warn(
        "Batch merge failed (%s); retrying the %d "
        "requests in this batch (%s) individually",
        type(err).__name__,
        count,
        ids,
    )


class AdaptiveBatcher:
    def __init__(self, model: MLModel):
        self._model = model

        self._max_batch_size = model.settings.max_batch_size
        self._max_batch_time = model.settings.max_batch_time

        # Save predict function before it gets decorated
        self._predict_fn = model.predict
        self._predict_stream_fn = model.predict_stream
        self.__requests: Queue[tuple[str, InferenceRequest]] | None = None
        self._async_responses: dict[str, Future[InferenceResponse]] = {}
        self._request_uses: dict[str, InferenceUses] = {}
        self._queued_releases: dict[str, Callable[[], None]] = {}
        # Per-request compact_floats at enqueue time — the batch
        # collector task inherits the starter's context, so co-batched
        # requests' overrides are invisible without this save.
        self._request_compact: dict[str, bool] = {}
        self._batching_task = None
        metrics.register("batch_request_queue", "counter of request queue batch size")

    def _model_metadata(self) -> dict:
        """The model's input metadata index (name -> MetadataTensor).

        The same map MLModel.decode uses for codec selection, read
        through the model's own index so runtime metadata updates are
        tracked: the merge needs the input's effective codec to
        normalize by the boundaries that codec decodes with."""
        return getattr(self._model, "_inputs_index", None) or {}

    @classmethod
    def get_batcher(cls, model: MLModel) -> "AdaptiveBatcher | None":
        return getattr(model, _AdaptiveBatchingAttr, None)

    def setup(self) -> None:
        setattr(self._model, _AdaptiveBatchingAttr, self)

        # Decorate predict methods
        setattr(self._model, "predict", adaptive_batching(self._model.predict))
        setattr(
            self._model,
            "predict_stream",
            not_implemented_warning(self._model.predict_stream),
        )

    async def teardown(self) -> None:
        # Cancel the background batching task
        if self._batching_task and not self._batching_task.done():
            self._batching_task.cancel()
            try:
                await self._batching_task
            except asyncio.CancelledError:
                pass

        # Remove instance overrides so the model's class methods are visible again
        setattr(self._model, "predict", self._predict_fn)
        setattr(self._model, "predict_stream", self._predict_stream_fn)

        # Remove batcher from model to break reference cycle
        delattr(self._model, _AdaptiveBatchingAttr)

    async def predict(self, req: InferenceRequest) -> InferenceResponse:
        internal_id, _ = await self._queue_request(req)
        self._start_batcher_if_needed()
        return await self._wait_response(internal_id)

    @property
    def _requests(self) -> Queue[tuple[str, InferenceRequest]]:
        # NOTE: We need to create Queue within the async request path (and not
        # during __init__!!) to ensure that it shares the same AsyncIO loop.
        if self.__requests is None:
            self.__requests = Queue(maxsize=self._max_batch_size)

        return self.__requests

    async def _queue_request(
        self,
        req: InferenceRequest,
    ) -> tuple[str, Awaitable[InferenceResponse]]:
        internal_id = generate_uuid()
        self._batch_queue_monitor()
        await self._requests.put((internal_id, req))
        # A cancelled waiter can leave a payload in the queue or in the batch
        # being assembled. Keep its capacity until the collector drops it.
        release = retain_inference(capacity_only=True)
        if release is not None:
            self._queued_releases[internal_id] = release

        loop = asyncio.get_running_loop()
        async_response = loop.create_future()
        self._async_responses[internal_id] = async_response
        self._request_uses[internal_id] = current_inference_uses()
        # Save this request's compact_floats at enqueue time — the
        # collector task inherits the starter request's ContextVar, so
        # co-batched overrides are invisible without this snapshot.
        from ..codecs.json import json_compact_floats_enabled

        self._request_compact[internal_id] = json_compact_floats_enabled()

        return internal_id, async_response

    def _batch_queue_monitor(self):
        """Monitorize batch queue size"""
        batch_queue_size = self._requests.qsize()
        metrics.log(batch_request_queue=batch_queue_size)

    async def _wait_response(self, internal_id: str) -> InferenceResponse:
        async_response = self._async_responses[internal_id]

        try:
            response = await async_response
            return response
        finally:
            self._async_responses.pop(internal_id, None)
            self._request_uses.pop(internal_id, None)
            self._request_compact.pop(internal_id, None)

    def _start_batcher_if_needed(self):
        if self._batching_task is not None:
            if not self._batching_task.done():
                # If task hasn't finished yet, let it keep running
                return

        self._batching_task = schedule_with_callback(
            self._batcher(), self._batching_task_callback
        )

    def _batching_task_callback(self, batching_task: Task):
        if batching_task.cancelled():
            self._clear_queue(
                MLServerError(
                    "Batching task cancelled", status.HTTP_503_SERVICE_UNAVAILABLE
                )
            )
            return
        err = batching_task.exception()
        if err:
            # Clear queue
            self._clear_queue(err)

    def _clear_queue(self, err: BaseException):
        # Cancel all pending async responses
        for async_response in self._async_responses.values():
            if not async_response.done():
                async_response.set_exception(err)

        # Empty queue
        for _ in range(self._requests.qsize()):
            internal_id, _ = self._requests.get_nowait()
            self._release_queued(internal_id)

    def _release_queued(self, internal_id: str) -> None:
        release = self._queued_releases.pop(internal_id, None)
        if release is not None:
            release()

    async def _batcher(self):
        async with aclosing(self._batch_requests()) as batches:
            async for batched in batches:
                self._start_prediction(batched)
                # The prediction owns this batch while the collector waits again.
                del batched

    def _start_prediction(self, batched: BatchedRequests) -> None:
        # We run prediction as a Task to ensure it gets scheduled
        # immediately.
        # That way, we can process multiple batches concurrently.
        uses = tuple(
            use
            for internal_id in batched.inference_requests
            for use in self._request_uses.get(internal_id, ())
        )
        # If ANY co-batched request needs compact rendering, preserve
        # the FP32 ndarray root for the whole batch — the compact-mode size gate
        # inside the prediction reads the ContextVar, which inherits
        # from the request that started this collector task. Each
        # response renderer applies its own setting at the wire boundary.
        compact_any = any(
            self._request_compact.get(internal_id, False)
            for internal_id in batched.inference_requests.keys()
        )
        with use_inference(uses):
            if compact_any:
                from ..codecs.json import _CompactFloatsFlag

                async def _predict_with_compact():
                    token = _CompactFloatsFlag._override.set(True)
                    try:
                        return await self._predict_fn(batched.merged_request)
                    finally:
                        _CompactFloatsFlag._override.reset(token)

                predict_coro = _predict_with_compact()
            else:
                predict_coro = self._predict_fn(batched.merged_request)
            task = schedule_with_callback(
                predict_coro,
                partial(self._predict_callback, batched),
            )
            own_inference_task(task)

    def _predict_callback(self, batched: BatchedRequests, predict_task: Task):
        # Prediction and split failures apply to every waiter in this
        # batch — the per-request isolation in the merge retry covers
        # MERGE failures only, not prediction outcomes. A batched model
        # that errors on the merged request is an atomic failure for the
        # whole set (retrying failed predictions per-request would need
        # the model to be callable per-request, which is the batched
        # model's own contract to decide, not the collector's).
        try:
            batched_response = predict_task.result()
            responses = batched.split_response(batched_response)
            for internal_id, response in responses.items():
                future = self._async_responses.get(internal_id)
                if future is not None and not future.done():
                    future.set_result(response)
        except asyncio.CancelledError:
            for internal_id in batched.inference_requests.keys():
                future = self._async_responses.get(internal_id)
                if future is not None and not future.done():
                    future.cancel()
        except Exception as err:
            for internal_id in batched.inference_requests.keys():
                future = self._async_responses.get(internal_id)
                if future is not None and not future.done():
                    future.set_exception(err)

    async def _batch_requests(self) -> AsyncIterator[BatchedRequests]:
        while not self._requests.empty():
            to_batch: dict[str, InferenceRequest] = {}
            pending: dict[str, InferenceRequest] | None = None
            deadline = monotonic() + self._max_batch_time

            try:
                try:
                    while len(to_batch) < self._max_batch_size:
                        timeout = deadline - monotonic()
                        if timeout <= 0 and (to_batch or self._requests.empty()):
                            break

                        internal_id, inference_request = await self._get_request(
                            timeout=timeout
                        )

                        future = self._async_responses.get(internal_id)
                        if future is None or future.done():
                            del inference_request
                            self._release_queued(internal_id)
                            continue

                        to_batch[internal_id] = inference_request
                        del inference_request
                except asyncio.TimeoutError:
                    # NOTE: Hit timeout, continue
                    pass

                # Callers can cancel while a selected item waits for the rest
                # of the batch. Only dispatch entries still owned at this point.
                pending = {
                    internal_id: request
                    for internal_id, request in to_batch.items()
                    if (future := self._async_responses.get(internal_id)) is not None
                    and not future.done()
                }
                if pending:
                    # A merge failure (e.g. a malformed entry mixed with an
                    # ndarray-backed one) must not fail VALID requests
                    # co-batched with the malformed one (a client must not
                    # fail another client's requests — CWE-400), and must not
                    # propagate (that would kill the batching task and
                    # _clear_queue would fail every pending future, including
                    # requests queued after from other clients). Retry each
                    # request as its own batch: only a request whose OWN input
                    # cannot be served then fails.
                    try:
                        batched = BatchedRequests(
                            pending, metadata_inputs=self._model_metadata()
                        )
                    except Exception as err:
                        _warn_batch_merge_failed(
                            err, len(pending), ", ".join(pending.keys())
                        )
                        if len(pending) == 1:
                            # A singleton that cannot even merge alone is
                            # malformed input: fail only this request.
                            self._fail_future(next(iter(pending)), err)
                            continue
                        retry_batches = []
                        for internal_id in list(pending):
                            try:
                                retry_batches.append(
                                    BatchedRequests(
                                        {internal_id: pending[internal_id]},
                                        metadata_inputs=self._model_metadata(),
                                    )
                                )
                            except Exception as singleton_err:
                                self._fail_future(internal_id, singleton_err)
                        for retry_batch in retry_batches:
                            yield retry_batch
                            # Clear the loop variable immediately after
                            # handoff: it holds the last singleton across
                            # generator cycles (frames share local scope).
                            del retry_batch
                        # Clear the container reference: the prediction
                        # owns the retry batches; a retained list held
                        # payload references across generator cycles.
                        del retry_batches
                        continue
                    yield batched
                    # The prediction owns this batch; the collector
                    # drops the reference so payload lifetime follows
                    # the queue ownership released in the finally below.
                    del batched
            finally:
                # Drop the collector's payload references before returning
                # capacity. The prediction already owns any surviving inputs.
                pending = None
                while to_batch:
                    internal_id, payload = to_batch.popitem()
                    del payload
                    self._release_queued(internal_id)

    async def _get_request(self, timeout: float) -> tuple[str, InferenceRequest]:
        if not self._requests.empty():
            return await self._requests.get()

        async with asyncio.timeout(timeout):
            return await self._requests.get()

    def _fail_future(self, internal_id: str, error: Exception) -> None:
        """Fail a request's future, only if it is still pending."""
        future = self._async_responses.get(internal_id)
        if future is not None and not future.done():
            future.set_exception(error)


def adaptive_batching(f: Callable[[InferenceRequest], Awaitable[InferenceResponse]]):
    """
    Decorator for the `predict()` method which will ensure it uses the
    underlying adaptive batcher instance.
    """

    @wraps(f)
    async def _inner(payload: InferenceRequest) -> InferenceResponse:
        if _AdaptiveBatcherStreamingTask.get() is asyncio.current_task():
            return await f(payload)

        batcher = _get_batcher(f)
        return await batcher.predict(payload)

    return _inner


def not_implemented_warning(
    f: Callable[[AsyncIterator[InferenceRequest]], AsyncIterator[InferenceResponse]],
):
    """
    Decorator to lets users know that adaptive batching is not required on
    method `f`.
    """
    model = _get_model(f)
    logger.warning(
        f"Adaptive Batching is enabled for model '{model.name}'"
        " but not supported for inference streaming."
        " Falling back to non-batched inference streaming."
    )

    @wraps(f)
    async def _inner_stream(
        payload: AsyncIterator[InferenceRequest],
    ) -> AsyncIterator[InferenceResponse]:
        stream = aiter(f(payload))
        try:
            while True:
                token = _AdaptiveBatcherStreamingTask.set(asyncio.current_task())
                try:
                    response = await anext(stream)
                except StopAsyncIteration:
                    return
                finally:
                    _AdaptiveBatcherStreamingTask.reset(token)

                yield response
        finally:
            token = _AdaptiveBatcherStreamingTask.set(asyncio.current_task())
            try:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()
            finally:
                _AdaptiveBatcherStreamingTask.reset(token)

    return _inner_stream


def _get_batcher(f: Callable) -> AdaptiveBatcher:
    wrapped_f = get_wrapped_method(f)
    model = _get_model(f)

    if not hasattr(model, _AdaptiveBatchingAttr):
        raise InvalidBatchingMethod(
            wrapped_f.__name__, reason="adaptive batching has not been loaded"
        )

    return getattr(model, _AdaptiveBatchingAttr)


def _get_model(f: Callable) -> MLModel:
    wrapped_f = get_wrapped_method(f)
    if not hasattr(wrapped_f, "__self__"):
        raise InvalidBatchingMethod(wrapped_f.__name__, reason="method is not bound")

    return getattr(wrapped_f, "__self__")
