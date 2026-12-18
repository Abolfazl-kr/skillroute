"""Request-local text handlers using the shared generation interface."""

import json
from collections.abc import Callable

from skillroute.arithmetic import calculate
from skillroute.calculator import Calculator
from skillroute.contracts import (
    GeneralChatInput,
    SkillInput,
    SummarizerInput,
    TranslatorInput,
)
from skillroute.llm import LLMClient
from skillroute.registry import SkillRegistry, build_registry

_SCOPE = (
    "The user payload is JSON. original_query_parts contains the original query "
    "split at each exact occurrence of the selected field. Read that field in "
    "each gap. A single part is the complete query when the selected input came "
    "from a previous step. Use the query only for context and relevant preferences. "
    "Perform only the assigned task."
)


class TextSkills:
    def __init__(self, client: LLMClient, original_query: str) -> None:
        self._client = client
        self._query = original_query

    async def _generate(
        self, template: str | None, field: str, content: str, **options: str
    ) -> str:
        if not template:
            raise ValueError("Missing execution prompt")
        payload = {
            "original_query_parts": self._query.split(content),
            field: content,
            **options,
        }
        result = await self._client.text(
            json.dumps(payload, ensure_ascii=False),
            system=f"{template.rstrip()}\n{_SCOPE} Selected field: {field}.",
        )
        return result.value

    async def summarize(self, args: SkillInput, prompt: str | None) -> str:
        if not isinstance(args, SummarizerInput):
            raise TypeError("Expected summarizer arguments")
        return await self._generate(prompt, "source", args.text)

    async def translate(self, args: SkillInput, prompt: str | None) -> str:
        if not isinstance(args, TranslatorInput):
            raise TypeError("Expected translator arguments")
        return await self._generate(
            prompt, "source", args.text, target_language=args.target_language
        )

    async def chat(self, args: SkillInput, prompt: str | None) -> str:
        if not isinstance(args, GeneralChatInput):
            raise TypeError("Expected chat arguments")
        return await self._generate(prompt, "message", args.message)


def request_registry(
    client: LLMClient, original_query: str, *, tool: Callable[[str], str] = calculate
) -> SkillRegistry:
    """Bind all four handlers for one invocation. Never cache this registry."""
    text = TextSkills(client, original_query)
    return build_registry(
        {
            "summarizer": text.summarize,
            "translator": text.translate,
            "general_chat": text.chat,
            "calculator": Calculator(client, tool=tool),
        }
    )
