from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from skillroute import cli, evaluation
from skillroute.benchmark import PROBE, SIZES, STRATEGIES, catalog, measure
from skillroute.registry import input_contract, packaged_manifests
from skillroute.retrieval import direct_baseline
from skillroute.settings import Settings


class FakeVectors:
    def __init__(self) -> None:
        self.batches: list[int] = []

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if texts[0].startswith("passage: "):
            self.batches.append(len(texts))
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        evaluation, "DATA", Path(__file__).resolve().parents[2] / "evaluation"
    )
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBEDDING_CACHE_DIR", str(tmp_path))


def test_catalog_is_seeded_and_data_only() -> None:
    entries = catalog(42)
    assert entries == catalog(42)
    assert entries[4:] != catalog(41)[4:]
    assert entries[:4] == list(packaged_manifests())
    assert len({m.routing.id for m in entries}) == 100
    for extra in entries[4:]:
        assert extra.routing.en.isascii() and not extra.routing.fa.isascii()
        with pytest.raises(ValueError, match="Unregistered"):
            input_contract(extra.routing.id)


def test_benchmark_with_fake_vectors() -> None:
    cases = evaluation.load_cases("all")
    probe = next(case for case in cases if case["id"] == PROBE)
    encoder = FakeVectors()
    rows = measure(encoder, Settings(), [probe, cases[-1]], seed=42, repeats=1)
    assert encoder.batches == list(SIZES)
    assert [(r.catalog_size, r.strategy) for r in rows] == [
        (size, strategy) for size in SIZES for strategy in STRATEGIES
    ]
    assert len({r.fixed_tokens_estimate for r in rows}) == 1
    assert len({r.query_tokens_estimate for r in rows}) == 1
    entries = catalog(42)
    for row in rows:
        assert row.recall_cases == 1
        assert row.prompt_ready_median_ms >= row.retrieval_median_ms >= 0
        if row.strategy == "direct":
            full = direct_baseline(probe["prompt"], entries[: row.catalog_size])
            assert row.candidates == row.catalog_size
            assert row.metadata_tokens_estimate == full.metadata_tokens_estimate
            assert row.whole_prompt_tokens_estimate == full.prompt_tokens_estimate
            assert row.candidate_recall == 1 and row.recall_at_3 is None
            assert row.index_ms is None
        else:
            assert row.index_ms is not None
            assert row.candidates == 3
            assert row.metadata_tokens_estimate <= 600
            assert row.whole_prompt_tokens_estimate > row.metadata_tokens_estimate
            if row.strategy == "semantic":
                # Ties retain calculator and omit translator.
                assert row.recall_at_3 == 0.5


def test_missing_encoder_never_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = Mock(side_effect=AssertionError)
    monkeypatch.setattr(cli, "create_llm_client", factory)
    result = CliRunner().invoke(cli.app, ["benchmark"])
    assert result.exit_code == 1 and "Local E5 unavailable" in result.output
    assert not Path("benchmark-results").exists()
    factory.assert_not_called()
