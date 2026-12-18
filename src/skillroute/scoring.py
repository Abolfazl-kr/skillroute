"""Local scoring only. Labels are never part of a routing request."""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from skillroute.retrieval import BaselineDecision


def mode(skills: list[str], dependent: bool) -> str | None:
    if not skills:
        return None
    if len(skills) == 1:
        return "single"
    return "sequential" if dependent else "parallel"


@dataclass(frozen=True)
class Score:
    correct: bool
    mode_correct: bool | None
    recall_at_3: float | None
    persian: bool
    multi_intent: bool
    holdout: bool


def candidate_recall(required: list[str], candidates: list[str]) -> float:
    """Fraction of distinct required skills retained for an eligible case."""
    distinct = set(required)
    return len(distinct.intersection(candidates)) / len(distinct)


def score(
    case: dict[str, Any],
    prediction: BaselineDecision | None,
    ranked: list[str] | None,
) -> Score:
    expected = case["expected"]
    steps = expected["steps"]
    required = [step["skill"] for step in steps]
    chained = len(steps) == 2 and steps[1]["depends_on"] == 1
    correct = (
        prediction is not None
        and prediction.status == expected["status"]
        and Counter(prediction.skills) == Counter(required)
        and (not chained or prediction.skills == required)
    )
    predicted_mode = (
        mode(prediction.skills, prediction.dependent) if prediction else None
    )
    recall = None
    if required and ranked is not None:
        recall = candidate_recall(required, ranked[:3])
    return Score(
        correct,
        predicted_mode == mode(required, chained) if required else None,
        recall,
        case["language"] == "fa",
        len(required) > 1,
        case["split"] == "holdout",
    )


def _metric(values: list[float]) -> dict[str, int | float | None]:
    return {
        "numerator": sum(values),
        "denominator": len(values),
        "percent": round(100 * sum(values) / len(values), 2) if values else None,
    }


def summarize(scores: list[Score]) -> dict[str, object]:
    return {
        "accuracy": _metric([s.correct for s in scores]),
        "mode_accuracy": _metric(
            [s.mode_correct for s in scores if s.mode_correct is not None]
        ),
        "persian_accuracy": _metric([s.correct for s in scores if s.persian]),
        "multi_intent_accuracy": _metric([s.correct for s in scores if s.multi_intent]),
        "holdout_accuracy": _metric([s.correct for s in scores if s.holdout]),
        "recall_at_3": _metric(
            [s.recall_at_3 for s in scores if s.recall_at_3 is not None]
        ),
    }
