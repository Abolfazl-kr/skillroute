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


class TextSkills:
    def __init__(self, client: LLMClient, original_query: str) -> None:
        self._client = client
        first = next((c for c in original_query if c.isalpha()), "")
        self._language = "fa" if "\u0600" <= first <= "\u06ff" else "en"

    async def _generate(self, template: str | None, args: SkillInput) -> str:
        if not template:
            raise ValueError("Missing execution prompt")
        payload = args.model_dump(exclude_none=True)
        if "text" in payload:
            payload["source"] = payload.pop("text")
        if isinstance(args, (SummarizerInput, GeneralChatInput)):
            payload.setdefault("target_language", self._language)
        result = await self._client.text(
            json.dumps(payload, ensure_ascii=False), system=template.rstrip()
        )
        return result.value

    async def summarize(self, args: SkillInput, prompt: str | None) -> str:
        if not isinstance(args, SummarizerInput):
            raise TypeError("Expected summarizer arguments")
        return await self._generate(prompt, args)

    async def translate(self, args: SkillInput, prompt: str | None) -> str:
        if not isinstance(args, TranslatorInput):
            raise TypeError("Expected translator arguments")
        return await self._generate(prompt, args)

    async def chat(self, args: SkillInput, prompt: str | None) -> str:
        if not isinstance(args, GeneralChatInput):
            raise TypeError("Expected chat arguments")
        return await self._generate(prompt, args)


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
