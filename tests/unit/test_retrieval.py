import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from skillroute.embeddings import EncoderUnavailable
from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.registry import Manifest, packaged_manifests
from skillroute.retrieval import SemanticIndex, direct_baseline, estimate_tokens
from skillroute.settings import Settings


class FakeEncoder:
    """Deliberately unequal lengths to distinguish cosine from raw dot products."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(tuple(texts))
        vectors = []
        for text in texts:
            if "ترجمه" in text or "translate" in text.lower():
                vectors.append([1.0, 0.0, 0.0])
            elif "خلاصه" in text or "summarize" in text.lower():
                vectors.append([0.0, 2.0, 0.0])
            else:
                vectors.append([10.0, 10.0, 100.0])
        return vectors


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)


def catalog(size: int) -> list[Manifest]:
    entries = list(packaged_manifests())
    mock = entries[-1].model_dump(mode="json")
    for i in range(size - 4):
        mock["routing"]["id"] = f"mock_{i:03}"
        entries.append(Manifest.model_validate_json(json.dumps(mock)))
    return entries


@pytest.mark.parametrize("size", [4, 100])
def test_bounded_and_direct(size: int) -> None:
    manifests = catalog(size)
    fake = FakeEncoder()
    index = SemanticIndex(manifests, fake, Settings())
    assert fake.calls == [tuple("passage: " + m.search_text() for m in manifests)]
    for query in ("ترجمه کن", "translate"):
        bounded = index.search(query)
        direct = direct_baseline(query, manifests)
        assert len(direct.candidates) == size
        assert len(bounded.candidates) == 3
        assert bounded.candidates[0].id == "translator"
        assert bounded.metadata_tokens_estimate <= 600
        assert direct.metadata_tokens_estimate > bounded.metadata_tokens_estimate
        for context in (direct, bounded):
            assert context.prompt.endswith(query)
            assert all(
                set(row) == {"id", "en", "fa"} for row in json.loads(context.metadata)
            )
            assert context.metadata_tokens_estimate == estimate_tokens(context.metadata)
            assert context.prompt_tokens_estimate == estimate_tokens(context.prompt)
        assert fake.calls[-1] == ("query: " + query,)
    assert len(fake.calls) == 3


def test_ties_and_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_TOP_K", "5")
    entries = catalog(100)
    for order in (entries, entries[::-1]):
        result = SemanticIndex(order, FakeEncoder(), Settings()).search("hello")
        assert [r.id for r in result.candidates] == [
            "calculator",
            "general_chat",
            "mock_000",
            "mock_001",
            "mock_002",
        ]


@pytest.mark.parametrize("tail", [True, False])
def test_long_source_and_original_query(tail: bool) -> None:
    fake = FakeEncoder()
    index = SemanticIndex(catalog(4), fake, Settings(retrieval_top_k=1))
    instruction = "خلاصه کن"
    source = "  من می‌روم ۱۲۳\n" * 5000
    original = source + instruction if tail else instruction + source
    long = index.search(original)
    assert len(fake.calls[-1]) == 2
    assert all(len(t) <= len("query: ") + 160 for t in fake.calls[-1])
    short = index.search(instruction)
    assert long.query == original and long.prompt.endswith(original)
    assert long.candidates[0].id == "summarizer"
    assert long.metadata == short.metadata
    assert long.fixed_tokens_estimate == short.fixed_tokens_estimate
    assert long.query_tokens_estimate > short.query_tokens_estimate
    assert long.metadata_tokens_estimate == short.metadata_tokens_estimate


def test_exact_budget_and_overflow() -> None:
    entries = catalog(4)
    first = SemanticIndex(entries, FakeEncoder(), Settings(retrieval_top_k=1)).search(
        "translate"
    )
    budget = first.metadata_tokens_estimate
    result = SemanticIndex(
        entries, FakeEncoder(), Settings(router_skill_token_budget=budget)
    ).search("translate")
    assert result.candidates == first.candidates
    assert len(result.metadata.encode()) in (budget * 2 - 1, budget * 2)
    tiny = SemanticIndex(entries, FakeEncoder(), Settings(router_skill_token_budget=1))
    with pytest.raises(ValueError, match="ROUTER_SKILL_TOKEN_BUDGET"):
        tiny.search("translate")


@pytest.mark.parametrize("key", ["RETRIEVAL_TOP_K", "ROUTER_SKILL_TOKEN_BUDGET"])
def test_invalid_config(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv(key, "0")
    with pytest.raises(ValidationError):
        Settings()


def test_no_download_or_fallback(tmp_path: Path) -> None:
    with pytest.raises(EncoderUnavailable, match="model_int8.onnx"):
        SemanticIndex.local(Settings(embedding_cache_dir=tmp_path))
    assert not list(tmp_path.iterdir())


def test_no_execution_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbid(*args: object, **kwargs: object) -> str:
        pytest.fail("execution template loaded")

    monkeypatch.setattr(Path, "read_text", forbid)
    entries = catalog(4)
    index = SemanticIndex(entries, FakeEncoder(), Settings())
    client = ScriptedLLMClient(
        [Reply('{"status":"ready","skills":["translator"],"dependent":false}')] * 2
    )
    for context in [direct_baseline("translate", entries), index.search("translate")]:
        result = asyncio.run(context.route(client))
        assert result.value.skills == ["translator"]
        assert "Translate the entire JSON source" not in context.prompt
        assert "How do you say" not in context.prompt


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_bad_vectors(value: float) -> None:
    class Broken:
        def encode(self, texts: Sequence[str]) -> list[list[float]]:
            return [[value] for _ in texts]

    with pytest.raises(ValueError, match="finite nonzero"):
        SemanticIndex(catalog(4), Broken(), Settings())


def test_two_ends_can_select_different_skills() -> None:
    query = "translate " + ("متن " * 5000) + " then summarize"
    result = SemanticIndex(
        catalog(4), FakeEncoder(), Settings(retrieval_top_k=2)
    ).search(query)
    assert {item.id for item in result.candidates} == {"translator", "summarizer"}


def test_hybrid_config_and_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    index = SemanticIndex(catalog(4), FakeEncoder(), Settings(retrieval_top_k=1))
    query = "  چكيده ۱۲۳۴۵۶  "
    hybrid = index.search(query)
    semantic = index.search(query, mode="semantic")
    assert semantic.mode == "semantic"
    assert semantic.candidates[0].id == "calculator"
    assert hybrid.query == query and hybrid.prompt.endswith(query)
    assert hybrid.candidates[0].id == "summarizer"
    assert hybrid.trace == {
        "mode": "hybrid",
        "candidates": [
            {"skill_id": "summarizer", "rank": 1, "semantic_rank": 3, "lexical_rank": 1}
        ],
        "metadata_bytes": len(hybrid.metadata.encode("utf-8")),
        "metadata_tokens_estimate": hybrid.metadata_tokens_estimate,
    }
    assert "۱۲۳۴۵۶" not in json.dumps(hybrid.trace, ensure_ascii=False)
    assert "lexical_rank" not in hybrid.prompt
    assert index.search(query) == hybrid


def test_zero_lexical_hits_preserve_semantic_order() -> None:
    index = SemanticIndex(catalog(100), FakeEncoder(), Settings())
    query = "بازنویسی فشرده می‌خواهم"
    semantic = index.search(query, mode="semantic")
    hybrid = index.search(query, mode="hybrid")
    assert hybrid.candidates == semantic.candidates
    assert hybrid.ranks == semantic.ranks
    assert all(row.lexical_rank is None for row in hybrid.ranks)


@pytest.mark.parametrize("size", [4, 100])
def test_hybrid_two_intents_and_duplicates(size: int) -> None:
    entries = catalog(size)
    for order in (entries, entries[::-1]):
        index = SemanticIndex(order, FakeEncoder(), Settings(retrieval_top_k=2))
        query = "Translate translate " + "متن " * 5000 + " calculate 24+7"
        result = index.search(query, mode="hybrid")
        assert {entry.id for entry in result.candidates} == {"calculator", "translator"}
        assert {r.lexical_rank for r in result.ranks} == {1, 2}
        assert [r.rank for r in result.ranks] == [1, 2]
        assert result.metadata_tokens_estimate <= 600


def test_miss_is_not_repaired_by_classifier() -> None:
    index = SemanticIndex(catalog(4), FakeEncoder(), Settings(retrieval_top_k=1))
    context = index.search("Recap please", mode="hybrid")
    assert "summarizer" not in {entry.id for entry in context.candidates}
    client = ScriptedLLMClient(
        [Reply('{"status":"ready","skills":["summarizer"],"dependent":false}')]
    )
    assert asyncio.run(context.route(client)).value.skills == ["summarizer"]
    assert [r.skill_id for r in context.ranks] == ["calculator"]
    assert "summarizer" not in context.metadata


def test_hybrid_keeps_original_ranks_after_budget_skip() -> None:
    entries = catalog(4)
    position = next(
        i for i, item in enumerate(entries) if item.routing.id == "translator"
    )
    longest = entries[position].model_dump(mode="json")
    longest["routing"].update(en="translate " * 16, fa="ت" * 160)
    entries[position] = Manifest.model_validate_json(json.dumps(longest))
    index = SemanticIndex(
        entries, FakeEncoder(), Settings(router_skill_token_budget=120)
    )
    result = index.search("translate", mode="hybrid")
    assert result.metadata_tokens_estimate <= 120
    assert result.ranks[0].rank == 2
    assert "translator" not in result.metadata
    assert [row.skill_id for row in result.ranks] == [
        item.id for item in result.candidates
    ]


@pytest.mark.parametrize(
    ("query", "expected"),
    [("Give me the gist", "summarizer"), ("معادل انگليسي", "translator")],
)
def test_implicit_hybrid_request(query: str, expected: str) -> None:
    index = SemanticIndex(catalog(4), FakeEncoder(), Settings(retrieval_top_k=1))
    result = index.search(query, mode="hybrid")
    assert result.ranks[0].skill_id == expected
    assert result.ranks[0].lexical_rank == 1
    assert result.query == query


def test_reject_invalid_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_MODE", "unknown")
    with pytest.raises(ValidationError):
        Settings()
