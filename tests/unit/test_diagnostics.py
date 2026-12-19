"""Offline checks for report privacy and decision validation."""

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from skillroute.llm import Attempt, Usage
from skillroute.plans import RoutingDecision
from skillroute.settings import Settings
from tests.live.support import Probe, check_translation


@pytest.fixture
def record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Probe:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)
    return Probe(
        Settings(openrouter_api_key=SecretStr("synthetic-value")), "production_router"
    )


def test_report_omits_raw_messages(record: Probe) -> None:
    attempt = Attempt(1, "synthetic", "invalid_output", 4, Usage(5, 2, 7))
    response = {
        "status": "ready",
        "thinking": "synthetic-value",
        "steps": [
            {
                "id": "s1",
                "skill": "translator",
                "source": {"kind": "literal", "text": "synthetic-value"},
                "arguments": {"private": "synthetic-value"},
            }
        ],
    }
    record.observe(
        {"format": RoutingDecision.model_json_schema()}, attempt, json.dumps(response)
    )
    record.trace.account.record("@router", "router", attempt)
    data = record.report()
    assert data["validation"] is False
    assert "synthetic-value" not in json.dumps(data, default=str)
    assert data["trace"]["totals"]["total_tokens"]["value"] == 7
    assert data["router_response"]["steps"][0]["skill"] == "translator"


def test_translation_format_and_commentary(record: Probe) -> None:
    value = "**سیب قرمز** روی میز است."
    check_translation(value, record)
    with pytest.raises(AssertionError):
        check_translation(value + "\nSib", record)
    assert record.data["translation_diagnostics"]["extra_material"]


def test_summary_compression_uses_resolved_source(record: Probe) -> None:
    from tests.live.cases import CASES, check_answer

    chain = next(case for case in CASES if case.name == "translation-first")
    source = "The park closed Monday. Paths were cleaned. It reopened Friday."
    record.sources = ["متن", source]
    check_answer(record, chain, 1, "The park reopened Friday after closing Monday.")
    with pytest.raises(AssertionError):
        check_answer(record, chain, 1, source)
    with pytest.raises(AssertionError):
        check_answer(record, chain, 1, "Park closed. Paths cleaned. Reopened Friday.")


def test_reopening_and_focused_summary(record: Probe) -> None:
    from tests.live.cases import CASES, NEWS, check_answer

    chain = next(case for case in CASES if case.name == "summary-first")
    check_answer(record, chain, 1, "پارک جمعه دوباره گشایش یافت.")
    with pytest.raises(AssertionError):
        check_answer(record, chain, 1, "پارک جمعه بسته ماند.")
    summary = next(case for case in CASES if case.name == "summary")
    with pytest.raises(AssertionError):
        check_answer(record, summary, 0, NEWS.split(" ", 1)[1])
