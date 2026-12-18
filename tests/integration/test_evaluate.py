import json
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from skillroute import cli, evaluation
from skillroute.evaluation import load_cases
from skillroute.factory import create_llm_client
from skillroute.fake import ScriptedLLMClient
from skillroute.registry import packaged_manifests
from skillroute.retrieval import BaselineDecision, SemanticIndex, direct_baseline
from skillroute.scoring import score, summarize
from skillroute.settings import Settings

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        evaluation, "DATA", Path(__file__).resolve().parents[2] / "evaluation"
    )
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "create_llm_client", Mock(side_effect=AssertionError))
    monkeypatch.setattr(SemanticIndex, "local", Mock(side_effect=AssertionError))


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--fixtures", "--live"],
        ["--fixtures", "--strategy", "bad"],
        ["--offline", "--split", "bad"],
    ],
)
def test_explicit_run_type(flags: list[str]) -> None:
    assert runner.invoke(cli.app, ["evaluate", *flags]).exit_code == 2


def test_direct_hand_scored_fixture(tmp_path: Path) -> None:
    path = tmp_path / "fixture.json"
    args = ["evaluate", "--fixtures", "--strategy", "direct", "--output", str(path)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert json.loads(path.read_text()) == data
    assert data["run_type"] == "synthetic_fixtures"
    assert data["provider"] == "scripted" and not data["submission_eligible"]
    assert data["failed_requests"] == ["SR-08"]
    assert data["cases"][7]["error"] == "timeout"
    assert data["cases"][8]["correct"] is False
    assert data["cases"][8]["mode_correct"] is True
    assert data["cases"][10]["correct"] is True
    metrics = data["metrics"]
    assert metrics["accuracy"] == {"numerator": 13, "denominator": 15, "percent": 86.67}
    assert metrics["mode_accuracy"] == {
        "numerator": 11,
        "denominator": 12,
        "percent": 91.67,
    }
    assert metrics["persian_accuracy"] == {
        "numerator": 7,
        "denominator": 8,
        "percent": 87.5,
    }
    assert metrics["multi_intent_accuracy"] == {
        "numerator": 3,
        "denominator": 4,
        "percent": 75,
    }
    assert metrics["holdout_accuracy"]["denominator"] == 9
    assert metrics["recall_at_3"]["percent"] is None
    assert data["totals"]["calls"] == 15
    assert runner.invoke(cli.app, args).exit_code == 2
    assert json.loads(path.read_text()) == data


@pytest.mark.parametrize(
    ("split", "count", "eligible"),
    [("all", 15, 12), ("development", 6, 6), ("holdout", 9, 6)],
)
@pytest.mark.parametrize("strategy", ["semantic", "hybrid"])
def test_bounded_fixture(split: str, count: int, eligible: int, strategy: str) -> None:
    result = runner.invoke(
        cli.app, ["evaluate", "--offline", "--strategy", strategy, "--split", split]
    )
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["metrics"]["accuracy"]["denominator"] == count
    assert data["metrics"]["recall_at_3"]["denominator"] == eligible
    assert all(len(r["candidates"]) == 3 for r in data["cases"])
    assert all(r["split"] == split or split == "all" for r in data["cases"])


def test_order_multiplicity_mode_and_macro_recall() -> None:
    cases = load_cases("all")

    def ready(*skills: str, dependent: bool = False) -> BaselineDecision:
        return BaselineDecision(
            status="ready", skills=list(skills), dependent=dependent
        )

    reverse = ready("translator", "summarizer", dependent=True)
    assert not score(cases[8], reverse, None).correct
    assert score(cases[9], reverse, None).correct
    parallel = ready("translator", "calculator")
    first = score(cases[10], parallel, ["calculator", "a", "b", "translator"])
    assert first.correct and first.mode_correct and first.recall_at_3 == 0.5
    wrong_mode = score(
        cases[10], ready("calculator", "translator", dependent=True), None
    )
    assert wrong_mode.correct and not wrong_mode.mode_correct
    repeated = score(cases[11], ready("calculator"), ["calculator"])
    assert not repeated.correct and repeated.recall_at_3 == 1
    fallback = score(
        cases[12],
        BaselineDecision(status="unsupported", skills=[], dependent=False),
        [],
    )
    assert not fallback.correct and fallback.recall_at_3 is None
    missed = score(cases[0], None, [])
    assert summarize([first, repeated, fallback, missed])["recall_at_3"] == {
        "numerator": 1.5,
        "denominator": 3,
        "percent": 50,
    }


@pytest.mark.parametrize("changed", ["digest", "tag", None])
def test_mocked_protocol_isolation_and_totals(
    monkeypatch: pytest.MonkeyPatch, changed: str | None
) -> None:
    monkeypatch.setenv("LLM_MODEL", "fixture-tag")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    monkeypatch.setenv("REFERENCE_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("REFERENCE_OUTPUT_USD_PER_MILLION", "4")
    monkeypatch.setenv("OPENROUTER_API_KEY", "never-in-report")
    prompts = []
    checks: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            digest = ("b" if checks and changed == "digest" else "a") * 64
            checks.append(digest)
            return httpx.Response(
                200, json={"models": [{"name": "fixture-tag", "digest": digest}]}
            )
        body = json.loads(req.content)
        prompts.append(body["messages"][-1]["content"])
        if len(prompts) == 1:
            raise httpx.ReadTimeout("private-error")
        content = json.dumps(
            {"status": "ready", "skills": ["calculator"], "dependent": False}
        )
        return httpx.Response(
            200,
            json={
                "model": "other" if changed == "tag" else "fixture-tag",
                "message": {"content": content, "thinking": "private-detail"},
                "prompt_eval_count": 1000,
                "eval_count": 500,
            },
        )

    client = create_llm_client(Settings(), transport=httpx.MockTransport(handler))
    monkeypatch.setattr(cli, "create_llm_client", lambda settings: client)
    result = runner.invoke(
        cli.app,
        ["evaluate", "--live", "--split", "development", "--output", "result.json"],
    )
    assert result.exit_code == 1
    if changed == "tag":
        assert len(prompts) == 2 and not Path("result.json").exists()
        return
    assert len(checks) == 2
    assert prompts == [
        direct_baseline(row["prompt"], packaged_manifests()).prompt
        for row in load_cases("development")
    ]
    assert "private" not in result.output and "never-in-report" not in result.output
    if changed:
        assert not Path("result.json").exists()
        return
    data = json.loads(result.output)
    assert data["model"] == "fixture-tag" and data["digest"] == "a" * 64
    assert (
        data["run_type"] == "live_local_development" and not data["submission_eligible"]
    )
    assert datetime.fromisoformat(data["evaluated_at_utc"]).tzinfo
    assert data["settings"]["options"] == {"temperature": 0, "seed": 0}
    assert data["failed_requests"] == ["SR-01"]
    assert data["metrics"]["accuracy"]["denominator"] == 6
    assert data["totals"]["total_tokens"] == {
        "value": 7500,
        "known_attempts": 5,
        "partial": True,
    }
    assert data["totals"]["reported_usd"]["value"] is None
    assert data["cases"][1]["estimated_usd"]["value"] == "0.004"
    assert data["totals"]["estimated_usd"]["value"] == "0.020"


def test_reject_scripted_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "create_llm_client", lambda _: ScriptedLLMClient([]))
    assert runner.invoke(cli.app, ["evaluate", "--live"]).exit_code == 1
