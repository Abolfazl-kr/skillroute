"""Opt-in local model check. Display only synthetic test responses."""

import argparse
import asyncio
import re
import sys
from time import perf_counter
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
    for attempt in attempts:
        usage = attempt.usage
        print(
            f"{task} attempt {attempt.number} {attempt.status} "
            f"usage input_tokens={usage.input_tokens} "
            f"output_tokens={usage.output_tokens} "
            f"duration_ms={attempt.duration_ms:.1f}",
            flush=True,
        )


async def smoke(client: OllamaClient, *, show_responses: bool = False) -> int:
    start = perf_counter()
    print(f"Connecting to Ollama and checking {client.model}...", flush=True)
    digest = await client.model_digest()
    print(f"PASS connected model={client.model} digest={digest}", flush=True)
    task = "Persian text"
    try:
        print(f"Running {task}...", flush=True)
        text = await client.text("در یک جملهٔ کوتاه به فارسی سلام کن.")
        _report(task, text.attempts)
        if show_responses:
            # Only display a short Persian greeting, never markup or reasoning.
            greeting = text.value.strip()
            if re.fullmatch(r"[آ-غف-ی‌ ،؛؟!.]{1,200}", greeting):
                print(greeting)
            else:
                print("[Unexpected response format withheld]")
        task = "Structured output"
        print(f"Running {task}...", flush=True)
        result = await client.structured(
            "کد زبان فارسی را در فیلد language بنویس.", Language
        )
        _report(task, result.attempts)
        if show_responses:
            print(result.value.model_dump_json())
    except GenerationError as exc:
        _report(task, exc.attempts)
        print(f"FAIL {task} after {perf_counter() - start:.2f}s", flush=True)
        return 1
    print(f"PASS both generation checks in {perf_counter() - start:.2f}s", flush=True)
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
        return asyncio.run(smoke(client, show_responses=True))
    except OllamaError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
    except (ValidationError, SettingsError, ValueError):
        print(
            "FAIL Check local Ollama settings and provider selection.", file=sys.stderr
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
