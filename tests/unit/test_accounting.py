import asyncio
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from skillroute.accounting import RequestAccounting, Total
from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.llm import Attempt, GenerationError, Usage
from skillroute.settings import Settings


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def priced(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("REFERENCE_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("REFERENCE_OUTPUT_USD_PER_MILLION", "4")
    return Settings()


def test_cloud_zero_and_included_breakdowns(priced: Settings) -> None:
    usage = Usage(1000, 500, 1500, cached_input_tokens=300, reasoning_output_tokens=90)
    client = ScriptedLLMClient([Reply("answer", "cloud", usage, Decimal("0"), 9)])
    account = RequestAccounting(priced, request_id="example")
    result = asyncio.run(account.run("s1", "chat", client.text("test")))
    account.record("s1", "chat", result.attempts[0])
    report = account.snapshot()
    (row,) = report.records
    assert (row.request_id, row.step_id, row.node) == ("example", "s1", "chat")
    assert row.attempt == result.attempts[0]
    assert row.estimated_usd == Decimal("0.004")
    assert report.rates.source == "user-supplied"
    assert report.reported_usd == Total(Decimal("0"), 1, False)
    assert report.estimated_usd == Total(Decimal("0.004"), 1, False)
    assert report.input_tokens.value == 1000
    assert report.output_tokens.value == 500
    assert report.total_tokens.value == 1500
    with pytest.raises(ValueError, match="Conflicting"):
        account.record("s1", "other", row.attempt)


def test_failed_retry_and_partial_totals(priced: Settings) -> None:
    client = ScriptedLLMClient(
        [
            Reply("bad", usage=Usage(100, 10, 110), reported_usd=Decimal("0.01")),
            Reply(None, usage=Usage(200, 20, 220)),
        ],
        max_retries=1,
    )
    account = RequestAccounting(priced)
    with pytest.raises(GenerationError) as error:
        asyncio.run(account.run("plan", "router", client.structured("test", Answer)))
    for attempt in error.value.attempts:
        account.record("plan", "router", attempt)
    report = account.snapshot()
    assert [r.attempt.status for r in report.records] == ["invalid_output", "timeout"]
    assert report.total_tokens == Total(330, 2, False)
    assert report.estimated_usd == Total(Decimal("0.00072"), 2, False)
    assert report.reported_usd == Total(Decimal("0.01"), 1, True)


class Answer(BaseModel):
    answer: str


def test_missing_usage_and_zero(priced: Settings) -> None:
    account = RequestAccounting(priced)
    account.record("a", "chat", Attempt(1, "fake", "timeout", 1))
    account.record("a", "chat", Attempt(2, "fake", "success", 1, Usage(0, 0, 0)))
    report = account.snapshot()
    assert report.input_tokens == Total(0, 1, True)
    assert report.estimated_usd == Total(Decimal(0), 1, True)
    assert report.reported_usd == Total(None, 0, True)


def test_unset_and_incomplete_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    for rate in (None, "0"):
        if rate is not None:
            monkeypatch.setenv("REFERENCE_INPUT_USD_PER_MILLION", rate)
        account = RequestAccounting(Settings())
        account.record("a", "chat", Attempt(1, "fake", "success", 1, Usage(5, 0, 5)))
        assert account.snapshot().estimated_usd == Total(None, 0, True)
    monkeypatch.setenv("REFERENCE_OUTPUT_USD_PER_MILLION", "0")
    monkeypatch.setenv("REFERENCE_RATE_SOURCE", "reference sheet")
    account = RequestAccounting(Settings())
    account.record("a", "chat", Attempt(1, "fake", "success", 1, Usage(5, 0, 5)))
    assert account.snapshot().estimated_usd == Total(Decimal(0), 1, False)
    assert account.snapshot().rates.source == "reference sheet"


@pytest.mark.parametrize("rate", ["-1", "NaN", "Infinity"])
def test_invalid_rates(rate: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFERENCE_INPUT_USD_PER_MILLION", rate)
    with pytest.raises(ValidationError):
        Settings()


def test_success_after_retry(priced: Settings) -> None:
    client = ScriptedLLMClient(
        [
            Reply(None, usage=Usage(100, 10, 110)),
            Reply("ok", usage=Usage(200, 20, 220)),
        ],
        max_retries=1,
    )
    account = RequestAccounting(priced)
    result = asyncio.run(account.run("s1", "chat", client.text("test")))
    assert result.value == "ok"
    report = account.snapshot()
    assert [row.attempt.number for row in report.records] == [1, 2]
    assert report.input_tokens == Total(300, 2, False)
    assert report.output_tokens == Total(30, 2, False)
    assert report.total_tokens == Total(330, 2, False)
