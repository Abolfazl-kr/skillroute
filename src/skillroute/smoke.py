"""Opt-in local model check. Never print prompts or generated content."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_settings import SettingsError

from skillroute.factory import create_llm_client
from skillroute.llm import Attempt, GenerationError
from skillroute.ollama import OllamaClient, OllamaError
from skillroute.settings import Settings


class Language(BaseModel):
    model_config = ConfigDict(extra="forbid")
    language: Literal["fa"]


def _report(task: str, attempts: tuple[Attempt, ...]) -> None:
    print(json.dumps({"task": task, "attempts": [asdict(a) for a in attempts]}))


async def smoke(client: OllamaClient) -> int:
    digest = await client.model_digest()
    print(json.dumps({"model": client.model, "digest": digest}))
    task = "text"
    try:
        text = await client.text("در یک جملهٔ کوتاه به فارسی سلام کن.")
        _report(task, text.attempts)
        task = "structured"
        result = await client.structured(
            "کد زبان فارسی را در فیلد language بنویس.", Language
        )
        _report(task, result.attempts)
    except GenerationError as exc:
        _report(task, exc.attempts)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="Contact local Ollama")
    if not parser.parse_args().live:
        parser.print_help()
        return 0
    try:
        client = create_llm_client(Settings())
        if not isinstance(client, OllamaClient):
            raise OllamaError("Smoke check requires local Ollama")
        return asyncio.run(smoke(client))
    except OllamaError as exc:
        print(exc, file=sys.stderr)
    except (ValidationError, SettingsError, ValueError):
        print("Check local Ollama settings and provider selection.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
