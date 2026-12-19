import asyncio

import pytest

from skillroute.graph import ExecutionState, Outcome, _dispatch, merge_outcomes
from skillroute.plans import RoutingDecision
from tests.plan_helpers import plan as ready_plan
from tests.plan_helpers import step


def test_reducer_rejects_duplicate_step() -> None:
    result = {"a": Outcome("success", "7")}
    with pytest.raises(ValueError, match="Duplicate step"):
        merge_outcomes(result, result)


@pytest.mark.parametrize(("linked", "expected"), [(True, 1), (False, 2)])
def test_initial_dispatch(linked: bool, expected: int) -> None:
    query = "Summarize Rain then translate into Persian"
    plan = RoutingDecision.model_validate_json(
        ready_plan(
            step("one", "summarizer", "Rain"),
            step("two", "translator", None if linked else "Rain"),
        )
    ).root
    state: ExecutionState = {"query": query, "decision": plan, "outcomes": {}}
    sends = asyncio.run(_dispatch(state))
    assert isinstance(sends, list)
    assert len(sends) == expected
    assert [s.node for s in sends] == ["summarizer", "translator"][:expected]
    assert [s.arg.step.id for s in sends] == ["one", "two"][:expected]
    assert all(s.arg.query == query and s.arg.previous is None for s in sends)
