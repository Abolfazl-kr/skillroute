import json

import pytest
from pydantic import ValidationError

from skillroute.plans import RoutingDecision, RoutingScope
from tests.plan_helpers import plan, step


@pytest.mark.parametrize(
    "raw",
    [
        plan(),
        plan(*(step(str(i), "calculator", "3+5") for i in range(3))),
        plan(step("one", "unknown", "3+5")),
        plan(step("one", "general_chat", "3+5")),
        plan(step("one", "calculator", "3+5"), step("one", "calculator", "3+5")),
        plan(step("one", "calculator")),
        plan(step("one", "calculator", ref="two"), step("two", "calculator", "3+5")),
        plan(step("one", "calculator", ref="two"), step("two", "calculator")),
        plan(step("one", "calculator", "3+5"), step("two", "calculator", ref="absent")),
        plan(step("one", "calculator", "3+5"), step("two", "calculator", ref="two")),
        plan(step("one", "calculator", "8")),
        plan(step("one", "translator", "3+5") | {"arguments": {}}),
        plan(
            step("one", "calculator", "3+5"),
            step("two", "translator") | {"arguments": {}},
        ),
        plan(
            step("one", "translator", "3+5") | {"arguments": {"target_language": "  "}}
        ),
        plan(
            step("one", "calculator", "3+5") | {"arguments": {"target_language": "en"}}
        ),
        plan(
            step("one", "calculator", "3+5")
            | {"source": {"kind": "literal", "text": "3+5", "step_id": "two"}}
        ),
        json.dumps(
            {
                "status": "unsupported",
                "steps": [step("one", "calculator", "3+5")],
                "message": "x",
            }
        ),
        json.dumps({"status": "clarification", "message": "  "}),
        json.dumps(
            {
                "status": "ready",
                "mode": "parallel",
                "steps": [step("one", "calculator", "3+5")],
            }
        ),
    ],
)
def test_invalid_plan(raw: str) -> None:
    scope = RoutingScope(
        "calculate 3+5", frozenset({"calculator", "translator", "unknown"})
    )
    with pytest.raises(ValidationError):
        RoutingDecision.model_validate_json(raw, context=scope)
