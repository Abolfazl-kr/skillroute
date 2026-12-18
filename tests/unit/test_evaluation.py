import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

DATA = Path(__file__).resolve().parents[2] / "evaluation"
type Case = dict[str, Any]


@pytest.fixture
def cases() -> list[Case]:
    schema = json.loads((DATA / "cases.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    records: list[Case] = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(records)
    return records


def test_split_and_identity(cases: list[Case]) -> None:
    assert {row["id"] for row in cases} == {f"SR-{i:02}" for i in range(1, 16)}
    assert len({" ".join(row["prompt"].casefold().split()) for row in cases}) == 15
    for split in ("development", "holdout"):
        assert {r["language"] for r in cases if r["split"] == split} == {"fa", "en"}

    holdout = sorted(
        (row for row in cases if row["split"] == "holdout"), key=lambda r: r["id"]
    )
    assert len(holdout) == 9
    frozen = json.dumps(holdout, sort_keys=True, ensure_ascii=False).encode()
    assert hashlib.sha256(frozen).hexdigest() == (
        "b510ced1aa150d8b4b04862bcec6b1b72146e89159bd7ee9253816279e29d09b"
    )


def test_routing_coverage(cases: list[Case]) -> None:
    singles: Counter[str] = Counter()
    chains = []
    pairs = []
    fallbacks = []
    for row in cases:
        expected = row["expected"]
        steps = expected["steps"]
        skills = tuple(step["skill"] for step in steps)
        if not steps:
            fallbacks.append((expected["status"], expected["reason"]))
        elif len(steps) == 1:
            singles[skills[0]] += 1
        elif steps[1]["depends_on"] == 1:
            chains.append(skills)
        else:
            pairs.append(skills)

    assert singles == {
        "summarizer": 2,
        "translator": 2,
        "calculator": 2,
        "general_chat": 2,
    }
    assert sorted(chains) == [
        ("summarizer", "translator"),
        ("translator", "summarizer"),
    ]
    assert len(pairs) == 2
    assert ("calculator", "calculator") in pairs
    assert sorted(fallbacks) == [
        ("clarification", "missing_target"),
        ("clarification", "over_limit"),
        ("unsupported", "unsupported_action"),
    ]


def test_calculation_labels(cases: list[Case]) -> None:
    results = {
        (row["id"], index): step["numeric_result"]
        for row in cases
        for index, step in enumerate(row["expected"]["steps"], start=1)
        if step["skill"] == "calculator"
    }
    assert results == {
        ("SR-05", 1): (84 - 19) * 3 + 7,
        ("SR-06", 1): 320 * 35 / 100,
        ("SR-11", 1): 96 / 8,
        ("SR-12", 1): 41 * 6,
        ("SR-12", 2): 135 / 5,
    }
    persian = next(row for row in cases if row["id"] == "SR-06")
    assert persian["language"] == "fa"
    assert "۳۲۰" in persian["prompt"] and "۳۵" in persian["prompt"]
