"""Regression: the parallel dispatch path carries compact rendering
state through the prediction envelope's dedicated field — not through
the model's kwargs, which must flow verbatim.
"""

from types import SimpleNamespace
from typing import cast

from mlserver.codecs.json import _CompactFloatsFlag
from mlserver.parallel.messages import ModelResponseMessage
from mlserver.parallel.dispatcher import Dispatcher
from mlserver.parallel.model import ParallelModel
from mlserver.settings import ModelSettings
from mlserver.types import InferenceRequest, RequestInput


def _make_request() -> InferenceRequest:
    return InferenceRequest(
        inputs=[RequestInput(name="i", datatype="FP32", shape=[1, 2], data=[1.1, 2.2])],
    )


class _CapturingDispatcher:
    def __init__(self) -> None:
        self.messages: list = []

    async def dispatch_request(self, message):
        self.messages.append(message)
        return ModelResponseMessage(id=message.id, return_value=None)


async def test_send_sets_dedicated_field_when_compact_on() -> None:
    """The dispatch path must set the dedicated compact_floats field
    when the request's compact setting is enabled — and must not put
    it in the model's kwargs (a custom method with a parameter of the
    same name would have its value stripped)."""
    _CompactFloatsFlag.set_default(False)

    par = ParallelModel.__new__(ParallelModel)
    par._settings = cast(
        ModelSettings, SimpleNamespace(name="compact-test", version="1")
    )
    dispatcher = _CapturingDispatcher()
    par._dispatcher = cast(Dispatcher, dispatcher)

    # Compact disabled: no field overhead on the default path
    await par._send("predict", _make_request())
    msg_off = dispatcher.messages[-1]
    assert msg_off.compact_floats is False
    assert "_compact_floats" not in msg_off.method_kwargs

    # Compact enabled: travels in the dedicated field
    token = _CompactFloatsFlag._override.set(True)
    await par._send("predict", _make_request())
    _CompactFloatsFlag._override.reset(token)
    msg_on = dispatcher.messages[-1]
    assert msg_on.compact_floats is True, (
        "the dispatched message must carry compact_floats=True "
        "when the request has compact rendering enabled"
    )
    assert (
        "_compact_floats" not in msg_on.method_kwargs
    ), "compact must travel in the dedicated field, not method_kwargs"
