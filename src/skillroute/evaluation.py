"""One routing-only evaluation run, with explicit fixture or live provenance."""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from skillroute.accounting import RequestAccounting, RequestReport
from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.llm import GenerationError, LLMClient
from skillroute.ollama import OllamaClient
from skillroute.registry import packaged_manifests
from skillroute.retrieval import (
    BaselineDecision,
    RoutingContext,
    SemanticIndex,
    direct_baseline,
)
from skillroute.scoring import mode, score, summarize
from skillroute.settings import Settings

Strategy = Literal["direct", "semantic", "hybrid"]
Split = Literal["all", "development", "holdout"]
DATA = Path("evaluation")
FROZEN = "6cd18051e814d46836b885057d080f014d9960fb04365317bca5c8c34674b0f5"


def load_cases(split: Split) -> list[dict[str, Any]]:
    rows = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    rows.sort(key=lambda row: row["id"])
    canonical = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(canonical).hexdigest() != FROZEN:
        raise ValueError("Unexpected evaluation dataset")
    return [row for row in rows if split == "all" or row["split"] == split]


class FixtureEncoder:
    """Force semantic ties to exercise deterministic retrieval without weights."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]


def _search(
    settings: Settings, strategy: Strategy, live: bool
) -> Callable[[str], RoutingContext]:
    manifests = packaged_manifests()
    if strategy == "direct":
        return lambda prompt: direct_baseline(prompt, manifests)
    index = (
        SemanticIndex.local(settings)
        if live
        else SemanticIndex(manifests, FixtureEncoder(), settings)
    )
    return index.search


def _usage(report: RequestReport) -> dict[str, Any]:
    return {
        "calls": sum(r.attempt.number == 1 for r in report.records),
        "attempts": len(report.records),
        "elapsed_ms": report.elapsed_ms,
        "input_tokens": asdict(report.input_tokens),
        "output_tokens": asdict(report.output_tokens),
        "total_tokens": asdict(report.total_tokens),
        "reported_usd": asdict(report.reported_usd),
        "estimated_usd": asdict(report.estimated_usd),
    }


async def _predict(
    prompt: str,
    search: Callable[[str], RoutingContext],
    client: LLMClient,
    account: RequestAccounting,
) -> tuple[BaselineDecision | None, list[str], str | None]:
    candidates: list[str] = []
    try:
        context = search(prompt)
        candidates = [m.id for m in context.candidates]
        result = await account.run("route", "router", context.route(client))
    except GenerationError as exc:
        return None, candidates, exc.attempts[-1].status
    except TimeoutError:
        return None, candidates, "timeout"
    except Exception:
        return None, candidates, "routing_error" if candidates else "retrieval_error"
    prediction = result.value
    if (
        (prediction.status == "ready") != bool(prediction.skills)
        or (prediction.dependent and len(prediction.skills) != 2)
        or not set(prediction.skills).issubset(candidates)
    ):
        return None, candidates, "invalid_plan"
    return prediction, candidates, None


async def evaluate(
    settings: Settings, strategy: Strategy, split: Split, *, client: LLMClient | None
) -> dict[str, Any]:
    cases = load_cases(split)
    live = client is not None
    if isinstance(client, ScriptedLLMClient):
        raise ValueError("Scripted clients cannot produce live results")
    if strategy != "direct":
        settings = settings.model_copy(
            update={"retrieval_mode": strategy, "retrieval_top_k": 3}
        )
    search = _search(settings, strategy, live)
    fixtures = (
        {} if live else json.loads((DATA / "fixtures.json").read_text(encoding="utf-8"))
    )
    model = settings.llm_model if live else "fake"
    started = datetime.now(UTC).isoformat()
    digest = await client.model_digest() if isinstance(client, OllamaClient) else None
    total = RequestAccounting(settings)
    results = []
    scores = []
    for case in cases:
        key = case["id"]
        selected = client
        if selected is None:
            raw = fixtures[key]
            selected = ScriptedLLMClient(
                [Reply(None if raw is None else json.dumps(raw))]
            )
        account = RequestAccounting(settings)
        prediction, candidates, error = await _predict(
            case["prompt"], search, selected, account
        )
        report = account.snapshot()
        for row in report.records:
            if row.attempt.model != model:
                raise ValueError("Model changed during evaluation")
            total.record(key, "router", row.attempt)
        result = score(case, prediction, None if strategy == "direct" else candidates)
        scores.append(result)
        results.append(
            {
                "id": key,
                "split": case["split"],
                "language": case["language"],
                "prediction": prediction.model_dump() if prediction else None,
                "mode": mode(prediction.skills, prediction.dependent)
                if prediction
                else None,
                "correct": result.correct,
                "mode_correct": result.mode_correct,
                "candidates": candidates,
                "recall_at_3": result.recall_at_3,
                "error": error,
                **_usage(report),
            }
        )
    snapshot = total.snapshot()
    if isinstance(client, OllamaClient) and await client.model_digest() != digest:
        raise ValueError("Model digest changed during evaluation")
    return {
        "run_type": "live_local_development" if live else "synthetic_fixtures",
        "submission_eligible": False,
        "evaluated_at_utc": started,
        "provider": settings.llm_provider if live else "scripted",
        "model": model,
        "digest": digest,
        "strategy": strategy,
        "split": split,
        "dataset_sha256": FROZEN,
        "settings": {
            "think": client.think if isinstance(client, OllamaClient) else None,
            "options": client.inference_options
            if isinstance(client, OllamaClient)
            else None,
            "timeout_seconds": settings.llm_timeout_seconds if live else None,
            "max_retries": settings.llm_max_retries if live else 0,
            "top_k": 3 if strategy != "direct" else None,
            "metadata_budget": settings.router_skill_token_budget
            if strategy != "direct"
            else None,
            "rates": asdict(snapshot.rates),
        },
        "metrics": summarize(scores),
        "failed_requests": [r["id"] for r in results if r["error"]],
        "totals": _usage(snapshot),
        "cases": results,
    }
