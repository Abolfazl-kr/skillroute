"""Offline scripted implementation. No prompts are recorded."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal

from pydantic import BaseModel

from skillroute.llm import Attempt, Result, Usage, generate


@dataclass(frozen=True)
class Reply:
    content: str | None = field(repr=False)
    model: str = "fake"
    usage: Usage = Usage()
    reported_usd: Decimal | None = None
    duration_ms: float = 0


class ScriptedLLMClient:
    """Consume one reply per attempt. None simulates a timeout."""

    def __init__(self, replies: Iterable[Reply], *, max_retries: int = 0) -> None:
        if not 0 <= max_retries <= 3:
            raise ValueError("Expected 0 to 3 retries")
        self._replies = deque(replies)
        self._max_retries = max_retries

    async def text(self, prompt: str, *, system: str | None = None) -> Result[str]:
        return await generate(self._next, str, self._max_retries)

    async def structured[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        validation_context: object = None,
    ) -> Result[T]:
        return await generate(
            self._next,
            lambda raw: schema.model_validate_json(raw, context=validation_context),
            self._max_retries,
        )

    async def _next(self, number: int) -> tuple[Attempt, str | None]:
        if not self._replies:
            raise RuntimeError("Scripted replies exhausted")
        reply = self._replies.popleft()
        return Attempt(
            number,
            reply.model,
            "timeout" if reply.content is None else "success",
            reply.duration_ms,
            reply.usage,
            reply.reported_usd,
        ), reply.content
