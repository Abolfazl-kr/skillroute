"""Local retrieval and routing-context measurements without generation."""

import csv
import hashlib
import json
import os
import platform
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

from skillroute.embeddings import Encoder, LocalE5
from skillroute.evaluation import FROZEN, Strategy, load_cases
from skillroute.registry import (
    Manifest,
    RoutingDescription,
    SearchTerms,
    packaged_manifests,
)
from skillroute.retrieval import RRF_K, RoutingContext, SemanticIndex, direct_baseline
from skillroute.scoring import candidate_recall
from skillroute.settings import Settings

SIZES = (4, 10, 20, 50, 100)
STRATEGIES: tuple[Strategy, ...] = ("direct", "semantic", "hybrid")
PROBE = "SR-11"

# Cross product of 8 operations and 12 document types. No handlers or prompts.
_OPERATIONS = (
    ("Extract dates from", "تاریخ‌ها را از {} استخراج کن"),
    ("Check spelling in", "املای {} را بررسی کن"),
    ("Count words in", "واژه‌های {} را بشمار"),
    ("Find named entities in", "نام‌های خاص {} را پیدا کن"),
    ("Detect the language of", "زبان {} را تشخیص بده"),
    ("Suggest a title for", "برای {} عنوان پیشنهاد بده"),
    ("List keywords from", "کلیدواژه‌های {} را فهرست کن"),
    ("Remove duplicate lines from", "خطوط تکراری {} را حذف کن"),
)
_DOCUMENTS = (
    ("meeting notes", "یادداشت جلسه"),
    ("travel reports", "گزارش سفر"),
    ("news articles", "مقاله خبری"),
    ("invoices", "صورت‌حساب"),
    ("lab reports", "گزارش آزمایشگاه"),
    ("letters", "نامه"),
    ("survey responses", "پاسخ نظرسنجی"),
    ("recipes", "دستور غذا"),
    ("book reviews", "نقد کتاب"),
    ("tickets", "بلیت"),
    ("product descriptions", "توضیحات کالا"),
    ("announcements", "اطلاعیه"),
)


def catalog(seed: int) -> list[Manifest]:
    entries = list(packaged_manifests())
    extras = []
    for i, (action, fa_action) in enumerate(_OPERATIONS):
        for j, (subject, fa_subject) in enumerate(_DOCUMENTS):
            en = f"{action} {subject}."
            fa = fa_action.format(fa_subject) + "."
            extras.append(
                Manifest(
                    routing=RoutingDescription(id=f"fixture_{i}_{j}", en=en, fa=fa),
                    en=SearchTerms(
                        keywords=(action, subject), examples=(f"Please {en.lower()}",)
                    ),
                    fa=SearchTerms(
                        keywords=(fa_action.format("متن"), fa_subject),
                        examples=(f"لطفاً {fa}",),
                    ),
                )
            )
    random.Random(seed).shuffle(extras)
    return entries + extras


@dataclass(frozen=True)
class Measurement:
    catalog_size: int
    strategy: Strategy
    probe_id: str
    seed: int
    candidates: int
    metadata_tokens_estimate: int
    whole_prompt_tokens_estimate: int
    query_tokens_estimate: int
    fixed_tokens_estimate: int
    index_ms: float | None
    retrieval_median_ms: float
    prompt_ready_median_ms: float
    candidate_recall: float
    recall_cases: int
    recall_at_3: float | None


def _context(
    strategy: Strategy, query: str, entries: Sequence[Manifest], index: SemanticIndex
) -> RoutingContext:
    if strategy == "direct":
        return direct_baseline(query, entries)
    return index.search(query, mode=strategy)


def measure(
    encoder: Encoder,
    settings: Settings,
    cases: list[dict[str, Any]],
    *,
    seed: int,
    repeats: int,
) -> list[Measurement]:
    entries = catalog(seed)
    probe = next(case["prompt"] for case in cases if case["id"] == PROBE)
    eligible = [case for case in cases if case["expected"]["steps"]]
    bounded = settings.model_copy(update={"retrieval_top_k": 3})
    rows = []
    for size in SIZES:
        subset = entries[:size]
        start = perf_counter_ns()
        index = SemanticIndex(subset, encoder, bounded)
        index_ms = (perf_counter_ns() - start) / 1e6
        retrieval: dict[Strategy, list[float]] = {s: [] for s in STRATEGIES}
        ready: dict[Strategy, list[float]] = {s: [] for s in STRATEGIES}
        contexts = {}
        # Warm each path once, then rotate the first strategy between trials.
        for trial in range(repeats + 1):
            offset = trial % len(STRATEGIES)
            for strategy in STRATEGIES[offset:] + STRATEGIES[:offset]:
                start = perf_counter_ns()
                context = _context(strategy, probe, subset, index)
                found = perf_counter_ns()
                _ = context.prompt
                done = perf_counter_ns()
                contexts[strategy] = context
                if trial:
                    retrieval[strategy].append((found - start) / 1e6)
                    ready[strategy].append((done - start) / 1e6)
        for strategy in STRATEGIES:
            recalls = []
            for case in eligible:
                result = _context(strategy, case["prompt"], subset, index)
                required = [s["skill"] for s in case["expected"]["steps"]]
                recalls.append(
                    candidate_recall(required, [c.id for c in result.candidates])
                )
            recall = sum(recalls) / len(recalls)
            context = contexts[strategy]
            rows.append(
                Measurement(
                    size,
                    strategy,
                    PROBE,
                    seed,
                    len(context.candidates),
                    context.metadata_tokens_estimate,
                    context.prompt_tokens_estimate,
                    context.query_tokens_estimate,
                    context.fixed_tokens_estimate,
                    None if strategy == "direct" else index_ms,
                    median(retrieval[strategy]),
                    median(ready[strategy]),
                    recall,
                    len(eligible),
                    None if strategy == "direct" else recall,
                )
            )
        del index
    return rows


def _chart(rows: Sequence[Measurement]) -> str:
    peak = max(row.whole_prompt_tokens_estimate for row in rows)
    colors = {"direct": "#315895", "semantic": "#007866", "hybrid": "#a84916"}
    height = 94 + len(rows) * 28
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="840" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#17283c">',
        '<text x="20" y="28" font-size="20">'
        "Estimated tokens in the full routing prompt</text>",
        f'<text x="20" y="53">{PROBE} · UTF-8 bytes / 2, rounded up · '
        "catalog size and strategy</text>",
    ]
    for i, row in enumerate(rows):
        value = row.whole_prompt_tokens_estimate
        width = 575 * value / peak
        y = 88 + 28 * i
        parts.extend(
            [
                f'<text x="20" y="{y}">{row.catalog_size} · {row.strategy}</text>',
                f'<rect x="154" y="{y - 13}" width="{width:.2f}" height="15" '
                f'fill="{colors[row.strategy]}"/>',
                f'<text x="{163 + width:.2f}" y="{y}">{value}</text>',
            ]
        )
    return "\n".join([*parts, "</g></svg>", ""])


def _sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run_benchmark(settings: Settings, output: Path, seed: int, repeats: int) -> None:
    root = settings.embedding_cache_dir.expanduser()
    cases = load_cases("all")
    encoder = LocalE5(root)
    info = {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "packages": {
            name: version(name)
            for name in ("numpy", "onnxruntime", "tokenizers", "skillroute")
        },
        "seed": seed,
        "repeats": repeats,
        "top_k": 3,
        "rrf_k": RRF_K,
        "metadata_budget": settings.router_skill_token_budget,
        "encoder": "Xenova/multilingual-e5-small ONNX INT8, CPUExecutionProvider",
        "model_int8.onnx_sha256": _sha(root / "model_int8.onnx"),
        "embedding_tokenizer": "tokenizers, local tokenizer.json, truncated at 512",
        "tokenizer.json_sha256": _sha(root / "tokenizer.json"),
        "context_token_estimator": "ceil(UTF-8 byte length / 2), not chat tokens",
        "dataset_sha256": FROZEN,
        "probe_id": PROBE,
        "template_with_empty_metadata_sha256": hashlib.sha256(
            RoutingContext("", ()).prompt.encode()
        ).hexdigest(),
        "limitations": [
            "Synthetic distractors. Retrieval only, no LLM accuracy or billing.",
            "One shared semantic and BM25 index per size. Load time excluded.",
            "Warm medians on one fixed input. Timings depend on hardware and load.",
            "Direct uses full catalog coverage, without ranking or recall@3.",
        ],
    }
    rows = measure(encoder, settings, cases, seed=seed, repeats=repeats)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "measurements.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(asdict(rows[0])), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    (output / "context.svg").write_text(_chart(rows), encoding="utf-8")
    (output / "environment.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
