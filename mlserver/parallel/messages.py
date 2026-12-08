import json

from asyncio import CancelledError
from enum import IntEnum
from pydantic import BaseModel, Field, ConfigDict
from typing import Any

from ..utils import generate_uuid
from ..settings import ModelSettings


class ModelUpdateType(IntEnum):
    Load = 1
    Unload = 2


class Message(BaseModel):
    model_config = ConfigDict(
        protected_namespaces=(),
    )

    id: str = Field(default_factory=generate_uuid)


class ModelRequestMessage(Message):
    model_name: str
    model_version: str | None = None
    method_name: str
    method_args: list[Any] = []
    method_kwargs: dict[str, Any] = {}
    # The frontend's compact_floats setting — travels through the
    # envelope so the worker's codec (the compact-mode size gate) reads it. A
    # dedicated field, not a kwarg key: method_kwargs flows verbatim
    # to the model's method, and a custom method declaring an argument
    # with this name would have its value stripped if piggy-backed.
    compact_floats: bool | None = None


class ModelResponseMessage(Message):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    return_value: Any | None = None
    exception: Exception | CancelledError | None = None


class ModelLoadSettlementMessage(Message):
    """Internal load outcome or ordered worker-exit marker for diagnostics."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    exception: Exception | CancelledError | None = None
    interrupted: bool = False
    # The parent uses this to retire a deferred obligation when a worker exits
    # before it can send its final preparation result.
    worker_pid: int | None = None


class ModelUpdateMessage(Message):
    update_type: ModelUpdateType
    serialised_model_settings: str
    rollback: bool = False
    # The normal response ID is rewritten per worker. This private correlation
    # remains the broadcast ID for a deferred worker-load settlement.
    settlement_id: str | None = None

    def __init__(self, *args, **kwargs):
        model_settings = kwargs.pop("model_settings", None)
        if model_settings:
            as_dict = model_settings.model_dump(by_alias=True)
            # Ensure the private `_source` attr also gets serialised
            if model_settings._source:
                as_dict["_source"] = model_settings._source

            kwargs["serialised_model_settings"] = json.dumps(as_dict)

        return super().__init__(*args, **kwargs)

    @property
    def model_settings(self) -> ModelSettings:
        return ModelSettings.parse_raw(self.serialised_model_settings)
