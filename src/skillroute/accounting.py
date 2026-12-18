"""In-memory accounting for one request. No prompt or completion storage."""

from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from decimal import Decimal
from threading import Lock
from time import perf_counter
from uuid import uuid4

from skillroute.llm import Attempt, GenerationError, Result, Usage
from skillroute.settings import Settings


@dataclass(frozen=True)
class ReferenceRates:
    input_usd_per_million: Decimal | None
    output_usd_per_million: Decimal | None
    source: str | None

    @classmethod
    def from_settings(cls, settings: Settings) -> "ReferenceRates":
        inputs = settings.reference_input_usd_per_million
        outputs = settings.reference_output_usd_per_million
        source = settings.reference_rate_source
        if inputs is not None or outputs is not None:
            source = source or "user-supplied"
        return cls(inputs, outputs, source)

    def estimate(self, usage: Usage) -> Decimal | None:
        if (
            usage.input_tokens is None
            or usage.output_tokens is None
            or self.input_usd_per_million is None
            or self.output_usd_per_million is None
        ):
            return None
        return (
            usage.input_tokens * self.input_usd_per_million
            + usage.output_tokens * self.output_usd_per_million
        ) / 1_000_000


@dataclass(frozen=True)
class AttemptRecord:
    request_id: str
    step_id: str
    node: str
    attempt: Attempt
    estimated_usd: Decimal | None


@dataclass(frozen=True)
class Total[T]:
    value: T | None
    known_attempts: int
    partial: bool


def _total[T: (int, Decimal)](values: Iterable[T | None]) -> Total[T]:
    subtotal: T | None = None
    known = 0
    partial = False
    for value in values:
        if value is None:
            partial = True
        else:
            subtotal = value if subtotal is None else subtotal + value
            known += 1
    return Total(subtotal, known, partial)


@dataclass(frozen=True)
class RequestReport:
    request_id: str
    elapsed_ms: float
    records: tuple[AttemptRecord, ...]
    rates: ReferenceRates
    input_tokens: Total[int]
    output_tokens: Total[int]
    total_tokens: Total[int]
    reported_usd: Total[Decimal]
    estimated_usd: Total[Decimal]


class RequestAccounting:
    """Share one instance across parallel steps. Each model call owns a step ID."""

    def __init__(self, settings: Settings, *, request_id: str | None = None) -> None:
        self._start = perf_counter()
        self._request_id = request_id or uuid4().hex
        self._rates = ReferenceRates.from_settings(settings)
        self._records: dict[tuple[str, str, int], AttemptRecord] = {}
        self._lock = Lock()

    def record(self, step_id: str, node: str, attempt: Attempt) -> AttemptRecord:
        key = (self._request_id, step_id, attempt.number)
        row = AttemptRecord(
            self._request_id,
            step_id,
            node,
            attempt,
            self._rates.estimate(attempt.usage),
        )
        with self._lock:
            existing = self._records.setdefault(key, row)
            if existing != row:
                raise ValueError("Conflicting metadata for the same step and attempt")
            return existing

    async def run[T](
        self, step_id: str, node: str, call: Awaitable[Result[T]]
    ) -> Result[T]:
        """Capture the adapter's attempts without retrying the call."""
        try:
            result = await call
        except GenerationError as exc:
            for attempt in exc.attempts:
                self.record(step_id, node, attempt)
            raise
        for attempt in result.attempts:
            self.record(step_id, node, attempt)
        return result

    def snapshot(self) -> RequestReport:
        with self._lock:
            rows = tuple(self._records[key] for key in sorted(self._records))
            elapsed_ms = (perf_counter() - self._start) * 1000
        return RequestReport(
            request_id=self._request_id,
            elapsed_ms=elapsed_ms,
            records=rows,
            rates=self._rates,
            input_tokens=_total(r.attempt.usage.input_tokens for r in rows),
            output_tokens=_total(r.attempt.usage.output_tokens for r in rows),
            total_tokens=_total(r.attempt.usage.total_tokens for r in rows),
            reported_usd=_total(r.attempt.reported_usd for r in rows),
            estimated_usd=_total(r.estimated_usd for r in rows),
        )
