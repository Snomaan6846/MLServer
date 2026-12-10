"""Bound inference work and reserve input capacity before reading payloads."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

from .errors import InferenceOverloaded, InferencePayloadTooLarge


class InputReservation:
    def __init__(self, capacity: "InferenceCapacity", limit: int):
        self._capacity = capacity
        self.limit = limit
        self.received = 0
        self._owners = 1
        self._awaiting_admission = True

    def receive(self, size: int) -> None:
        self.received += size
        if self.received > self.limit:
            raise InferencePayloadTooLarge(self.limit)

    def retain(self) -> bool:
        with self._capacity._lock:
            if not self._owners:
                return False
            self._owners += 1
            if self._awaiting_admission:
                self._awaiting_admission = False
                self._capacity._awaiting_admission -= 1
            return True

    def release(self) -> None:
        with self._capacity._lock:
            self._owners -= 1
            if self._owners == 0:
                self._capacity._reserved_bytes -= self.limit
                if self._awaiting_admission:
                    self._capacity._awaiting_admission -= 1


current_input: ContextVar[InputReservation | None] = ContextVar(
    "inference_input_reservation", default=None
)


@contextmanager
def bind_input(reservation: InputReservation | None) -> Iterator[None]:
    """Make an input reservation available to model admission in this context."""
    token = current_input.set(reservation)
    try:
        yield
    finally:
        current_input.reset(token)


class InferenceCapacity:
    def __init__(
        self, work_limit: int | None, input_budget: int | None, input_limit: int | None
    ) -> None:
        self.work_limit = work_limit
        self.input_budget = input_budget
        self.input_limit = input_limit
        self._reserved_bytes = 0
        self._awaiting_admission = 0
        self._admitted = 0
        self._completed = 0
        self._outstanding: dict[object, int] = {}
        self._lock = Lock()

    @contextmanager
    def input(self) -> Iterator[InputReservation | None]:
        if self.input_limit is None or self.input_budget is None:
            yield None
            return
        with self._lock:
            if self._reserved_bytes + self.input_limit > self.input_budget:
                raise InferenceOverloaded("Inference input capacity exhausted")
            self._reserved_bytes += self.input_limit
            self._awaiting_admission += 1
        reservation = InputReservation(self, self.input_limit)
        try:
            yield reservation
        finally:
            reservation.release()

    def acquire(self, pool: object) -> None:
        with self._lock:
            outstanding = self._outstanding.get(pool, 0)
            if self.work_limit is not None and outstanding >= self.work_limit:
                raise InferenceOverloaded("Inference work capacity exhausted")
            self._outstanding[pool] = outstanding + 1
            self._admitted += 1

    def release(self, pool: object) -> None:
        with self._lock:
            outstanding = self._outstanding[pool] - 1
            self._completed += 1
            if outstanding:
                self._outstanding[pool] = outstanding
            else:
                del self._outstanding[pool]

    def snapshot(self) -> tuple[int, int, int, int]:
        """Report reserved bytes, reservations awaiting admission and work totals."""
        with self._lock:
            return (
                self._reserved_bytes,
                self._awaiting_admission,
                self._admitted,
                self._completed,
            )
