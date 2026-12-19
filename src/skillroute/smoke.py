"""Opt-in local model check. Display only synthetic test responses."""

import argparse
import asyncio
import re
import sys
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_settings import SettingsError

from skillroute.accounting import RequestAccounting, RequestReport, Total
from skillroute.factory import create_llm_client
from skillroute.llm import GenerationError
from skillroute.ollama import OllamaClient, OllamaError
from skillroute.settings import Settings


class Language(BaseModel):
    model_config = ConfigDict(extra="forbid")
    language: Literal["fa"]


def _known(value: object) -> str:
    return "N/A" if value is None else str(value)


def _report(task: str, report: RequestReport) -> None:
    for row in report.records:
        if row.node != task:
            continue
        attempt = row.attempt
        usage = attempt.usage
        print(
            f"{task} step={row.step_id} model={attempt.model} "
            f"attempt {attempt.number} {attempt.status} "
            f"usage input_tokens={_known(usage.input_tokens)} "
            f"output_tokens={_known(usage.output_tokens)} "
            f"total_tokens={_known(usage.total_tokens)} "
            f"duration_ms={attempt.duration_ms:.1f} "
            f"reported_usd={_known(attempt.reported_usd)} "
            f"hypothetical_usd={_known(row.estimated_usd)}",
            flush=True,
        )


def _display[T](total: Total[T], count: int) -> str:
    value = _known(total.value)
    if total.partial:
        return f"{value} (partial, {total.known_attempts}/{count} known)"
    return value


def _totals(report: RequestReport) -> None:
    count = len(report.records)
    rates = report.rates
    print(
        f"Attempts={count} elapsed_ms={report.elapsed_ms:.1f} "
        f"input_tokens={_display(report.input_tokens, count)} "
        f"output_tokens={_display(report.output_tokens, count)} "
        f"total_tokens={_display(report.total_tokens, count)}"
    )
    print(f"Provider-reported USD={_display(report.reported_usd, count)}")
    print(f"Hypothetical reference USD={_display(report.estimated_usd, count)}")
    if rates.source:
        print(
            f"Reference USD per million input={_known(rates.input_usd_per_million)} "
            f"output={_known(rates.output_usd_per_million)} source={rates.source!r}"
        )


async def smoke(
    client: OllamaClient,
    *,
    show_responses: bool = False,
    settings: Settings | None = None,
) -> int:
    accounting = RequestAccounting(settings or Settings())
    print(f"Connecting to Ollama and checking {client.model}...", flush=True)
    digest = await client.model_digest()
    print(f"PASS connected model={client.model} digest={digest}", flush=True)
    task = "Persian text"
    try:
        print(f"Running {task}...", flush=True)
        text = await accounting.run(
            "1",
            task,
            client.text(
                "در یک جملهٔ کوتاه به فارسی سلام کن. "
                "فقط متن ساده، بدون شکلک یا جملهٔ اضافی."
            ),
        )
        _report(task, accounting.snapshot())
        greeting = text.value.strip()
        valid = bool(
            re.fullmatch(r"[آ-غف-ی‌ ،؛]{1,199}[؟!.]?", greeting)
            and re.search(r"\b(?:سلام|درود)\b", greeting)
        )
        if not valid:
            print("FAIL Persian greeting format [Unexpected response format withheld]")
        elif show_responses:
            print(greeting)
        task = "Structured output"
        print(f"Running {task}...", flush=True)
        result = await accounting.run(
            "2",
            task,
            client.structured("کد زبان فارسی را در فیلد language بنویس.", Language),
        )
        _report(task, accounting.snapshot())
        if show_responses:
            print(result.value.model_dump_json())
    except GenerationError:
        report = accounting.snapshot()
        _report(task, report)
        _totals(report)
        print(f"FAIL {task}", flush=True)
        return 1
    _totals(accounting.snapshot())
    print("PASS text generation and structured language validation", flush=True)
    if not valid:
        return 1
    print("PASS Persian greeting format", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="Contact local Ollama")
    if not parser.parse_args().live:
        parser.print_help()
        return 0
    try:
        settings = Settings()
        client = create_llm_client(settings)
        if not isinstance(client, OllamaClient):
            raise OllamaError("Smoke check requires local Ollama")
        return asyncio.run(smoke(client, show_responses=True, settings=settings))
    except OllamaError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
    except (ValidationError, SettingsError, ValueError):
        print(
            "FAIL Check local Ollama settings and provider selection.", file=sys.stderr
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
