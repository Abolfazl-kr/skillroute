"""Opt-in local observations for the fixed summary example and agent probes."""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from langsmith import tracing_context

from skillroute.contracts import SummarizerInput
from skillroute.factory import create_llm_client
from skillroute.graph import build_graph
from skillroute.llm import GenerationError
from skillroute.ollama import OllamaClient
from skillroute.retrieval import SemanticIndex
from skillroute.settings import Settings
from skillroute.text_skills import TextSkills
from skillroute.tracing import RequestTrace, TracedClient

TEMPLATES = {
    "initial": Path("docs/prompts/summarizer.v1.txt"),
    "revised": Path("src/skillroute/catalog/summarizer.txt"),
}
PROBES = {
    "arithmetic": "۱۵ درصد از ۲۴۰ را حساب کن",
    "chain": "Summarize this in English, then translate the summary into Persian. "
    "Show both results. «The library closed on Friday for repairs. "
    "It reopened on Monday. No books were damaged.»",
    "parallel": "Calculate 27 * 4 and independently translate "
    "«The window is open.» into Persian.",
}


async def metadata(settings: Settings, client: OllamaClient) -> dict[str, Any]:
    digest = await client.model_digest()
    async with httpx.AsyncClient(
        base_url=str(settings.llm_base_url), trust_env=False
    ) as api:
        version = (await api.get("/api/version")).raise_for_status().json()["version"]
        show = (
            (await api.post("/api/show", json={"model": client.model}))
            .raise_for_status()
            .json()
        )
        loaded = (await api.get("/api/ps")).raise_for_status().json()["models"]
    resident = next((r for r in loaded if r["digest"] == digest), None)
    details = show["details"]
    return {
        "run_type": "live_local_development",
        "submission_eligible": False,
        "started_utc": datetime.now(UTC).isoformat(),
        "provider": settings.llm_provider,
        "ollama_version": version,
        "model": client.model,
        "digest": digest,
        "parameters": show["model_info"].get("general.parameter_count"),
        "details": {
            k: details.get(k)
            for k in ("format", "family", "parameter_size", "quantization_level")
        },
        "resident_before_run": resident is not None,
        "context_length": resident.get("context_length") if resident else None,
        "options": client.inference_options,
        "think": client.think,
        "timeout_seconds": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
    }


async def run(task: str, output: Path) -> None:
    settings = Settings()
    client = create_llm_client(settings)
    if not isinstance(client, OllamaClient) or output.exists():
        raise ValueError("Use local Ollama and a new report file")
    report = await metadata(settings, client)
    results = []
    if task == "summary":
        case = json.loads(Path("examples/summary.json").read_text(encoding="utf-8"))
        source = SummarizerInput(
            text=case["text"],
            target_language="fa",
            length="one sentence",
            focus="name, date, count and outcome",
        )
        query = case["instruction"] + " «" + source.text + "»"
    else:
        graph = build_graph(client, SemanticIndex.local(settings))
        report.update(
            strategy=settings.retrieval_mode,
            top_k=settings.retrieval_top_k,
            metadata_budget=settings.router_skill_token_budget,
        )
    for name in TEMPLATES if task == "summary" else PROBES:
        print(f"Running {name}", flush=True)
        trace = RequestTrace.create(settings)
        decision = None
        try:
            if task == "summary":
                tracked = TracedClient(client, trace, name, "summarizer")
                text = await TextSkills(tracked, query).summarize(
                    source, TEMPLATES[name].read_text(encoding="utf-8")
                )
                status = "success"
            else:
                state = await graph.ainvoke({"query": PROBES[name]}, context=trace)
                decision = state["decision"]
                text, status = state["output"], state["status"]
        except GenerationError as exc:
            text, status = None, exc.attempts[-1].status
        stats = trace.report(decision)
        if any(row["model"] != client.model for row in stats["rows"] if row["attempt"]):
            raise ValueError("Model changed")
        if text and any(
            tag in text.lower() for tag in ("<think", "</think", "<analysis")
        ):
            raise ValueError("Unexpected reasoning markup")
        results.append({"id": name, "status": status, "output": text, "trace": stats})
        print(status, stats["attempts"], stats["elapsed_ms"], flush=True)
    if await client.model_digest() != report["digest"]:
        raise ValueError("Model changed")
    with output.open("x", encoding="utf-8") as file:
        json.dump(
            {**report, "results": results},
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("task", choices=("summary", "smoke"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tracing_context(enabled=False):
        asyncio.run(run(args.task, args.output))
