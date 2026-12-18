"""Provider-independent asynchronous generation and attempt accounting."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

type Status = Literal[
    "success",
    "invalid_output",
    "timeout",
    "error",
    "connection_error",
    "server_error",
    "model_not_installed",
    "unsupported_schema",
    "request_rejected",
]


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    # Provider breakdowns already included in the input and output counts.
    cached_input_tokens: int | None = None
    reasoning_output_tokens: int | None = None


@dataclass(frozen=True)
class Attempt:
    number: int
    model: str
    status: Status
    duration_ms: float
    usage: Usage = Usage()
    reported_usd: Decimal | None = None


@dataclass(frozen=True)
class Result[T]:
    value: T = field(repr=False)
    attempts: tuple[Attempt, ...]


class GenerationError(Exception):
    def __init__(self, attempts: tuple[Attempt, ...]) -> None:
        self.attempts = attempts
        super().__init__(f"Generation failed ({attempts[-1].status})")


class LLMClient(Protocol):
    async def text(self, prompt: str, *, system: str | None = None) -> Result[str]: ...

    async def structured[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        validation_context: object = None,
    ) -> Result[T]: ...


async def generate[T](
    send: Callable[[int], Awaitable[tuple[Attempt, str | None]]],
    parse: Callable[[str], T],
    max_retries: int,
    *,
    backoff: float = 0,
) -> Result[T]:
    """Record each transport call once, including rejected completions."""
    attempts: list[Attempt] = []
    for number in range(1, max_retries + 2):
        attempt, content = await send(number)
        if attempt.status == "success":
            if content is not None:
                try:
                    value = parse(content)
                except ValidationError:
                    pass
                else:
                    return Result(value, (*attempts, attempt))
            attempt = replace(attempt, status="invalid_output")
        attempts.append(attempt)
        if attempt.status not in {
            "timeout",
            "connection_error",
            "server_error",
            "invalid_output",
        }:
            break
        if backoff and number <= max_retries:
            await asyncio.sleep(min(backoff * 2 ** (number - 1), 1.0))
    raise GenerationError(tuple(attempts))
