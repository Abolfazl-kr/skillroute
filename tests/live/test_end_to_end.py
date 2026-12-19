"""Observe the same compiled application entry point used by CLI chat."""

import asyncio
from typing import Any

import pytest
from langsmith import tracing_context

from skillroute.graph import ExecutionState, StepInput, build_graph
from skillroute.ollama import OllamaClient
from skillroute.plans import Ready
from skillroute.retrieval import SemanticIndex

from .cases import CASES, Case, RankedSearch, check_answer, check_plan
from .support import Probe

pytestmark = [pytest.mark.live, pytest.mark.e2e]


async def execute(
    case: Case, probe: Probe, client: OllamaClient, index: SemanticIndex
) -> ExecutionState:
    graph = build_graph(client, RankedSearch(index, probe, case))
    rounds: dict[str, int] = {}
    probe.data["dispatch_rounds"] = rounds
    previous: dict[str, str | None] = {}
    state: ExecutionState
    event: Any
    with tracing_context(enabled=False):
        async for stream, event in graph.astream(
            {"query": case.query}, context=probe.trace, stream_mode=["debug", "values"]
        ):
            if stream == "values":
                state = event
                if "decision" in state:
                    probe.decision = state["decision"]
            elif event["type"] == "task":
                task = event["payload"]["input"]
                if isinstance(task, StepInput):
                    assert task.step.id not in rounds
                    rounds[task.step.id] = event["step"]
                    previous[task.step.id] = task.previous
    probe.data["graph_status"] = state["status"]
    probe.data["graph_ms"] = state["elapsed_ms"]
    plan = state["decision"]
    probe.data["outcome_status"] = {
        key: outcome.status for key, outcome in state["outcomes"].items()
    }
    if isinstance(plan, Ready) and plan.mode == "sequential":
        first, second = plan.steps
        value = state["outcomes"][first.id].value
        probe.data["exact_transfer"] = (
            value is not None
            and previous.get(second.id) == value
            and probe.sources[-1:] == [value]
        )
    return state


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_agent(
    case: Case, probe: Probe, discovered: tuple[OllamaClient, str], index: SemanticIndex
) -> None:
    state = asyncio.run(execute(case, probe, discovered[0], index))
    plan = state["decision"]
    check_plan(probe, case, plan)
    report = probe.trace.report(plan)
    rounds = probe.data["dispatch_rounds"]
    outcomes = state["outcomes"]
    probe.phase = "dispatch"
    if not isinstance(plan, Ready):
        assert not rounds and not outcomes
        assert report["math_calls"] == 0 and report["model_calls"] == 1
        assert state["status"] == case.status
        assert state["output"] == plan.message
        return
    assert set(rounds) == set(outcomes) == {s.id for s in plan.steps}
    if case.mode == "parallel":
        # Same LangGraph superstep, including CPU-only arithmetic branches.
        assert len(set(rounds.values())) == 1
    probe.phase = "skill_execution"
    assert state["status"] == "success"
    assert report["math_calls"] == case.skills.count("calculator")
    answers = []
    for step in plan.steps:
        outcome = outcomes[step.id]
        assert outcome.status == "success" and outcome.value is not None
        answers.append(outcome.value)
    if case.mode == "sequential":
        probe.phase = "dependency"
        assert rounds[plan.steps[0].id] < rounds[plan.steps[1].id]
        assert probe.data["exact_transfer"]
    probe.phase = "aggregation"
    assert sum(r.node == "aggregate" for r in probe.trace.stages) == 1
    if case.mode == "parallel":
        lines = [
            f"{i} ({s.skill}): {answer}"
            for i, (s, answer) in enumerate(zip(plan.steps, answers, strict=True), 1)
        ]
        assert all(line in state["output"] for line in lines)
        assert state["output"].index(lines[0]) < state["output"].index(lines[1])
    else:
        assert state["output"] == answers[-1]
    probe.data["aggregation_verified"] = True
    probe.phase = "skill_execution"
    for i, answer in enumerate(answers):
        check_answer(probe, case, i, answer)


@pytest.mark.parametrize(
    ("query", "expected", "model_calls"),
    [
        ("حاصل ۲۳ ضرب در ۱۷ را حساب کن.", "391", 2),
        ("۱۵ درصد از ۲۴۰ چقدر است؟", "36", 1),
        ("١٥ درصد از ٢٤٠ چقدر است؟", "36", 1),
        ("Calculate 15% of 240.", "36", 1),
        ("Calculate the final price after a 15% discount on 48000000.", "40800000", 2),
        ("قیمت نهایی ۴۸ میلیون تومان پس از ۱۵ درصد تخفیف چقدر است؟", "40800000", 2),
        ("Increase 200 by 10%.", "220", 2),
        ("Reduce 200 by 10%.", "180", 2),
        ("Calculate (25 + 15) * 2.", "80", 1),
        ("Calculate 2.5 * 4.", "10", 1),
        ("Calculate -5 + 12.", "7", 1),
        ("Calculate 10 divided by 0.", None, 2),
        (
            "اگر قیمت یک لپ‌تاپ ۴۸ میلیون تومان باشد و ۱۵ درصد تخفیف بخورد، "
            "قیمت نهایی را حساب کن. جداگانه جمله «هوش مصنوعی "
            "آینده فناوری را تغییر می‌دهد» را به انگلیسی ترجمه کن.",
            "40800000",
            3,
        ),
        ("Calculate 2.5 million + 300 thousand.", "2800000", 1),
        ("Calculate 1,250 / 5.", "250", 1),
    ],
    ids=(
        "multiply persian arabic english discount fa-discount increase reduce "
        "precedence decimal negative zero parallel scales grouped"
    ).split(),
)
def test_calculator(
    query: str,
    expected: str | None,
    model_calls: int,
    probe: Probe,
    discovered: tuple[OllamaClient, str],
    index: SemanticIndex,
) -> None:
    parallel = model_calls == 3
    case = (
        Case("calculator", query, ("calculator", "translator"), "parallel", target="en")
        if parallel
        else Case("calculator", query, ("calculator",))
    )
    state = asyncio.run(execute(case, probe, discovered[0], index))
    plan = state["decision"]
    check_plan(probe, case, plan)
    probe.phase = "skill_execution"
    report = probe.trace.report(plan)
    step = plan.steps[0]
    outcome = state["outcomes"][step.id]
    assert report["math_calls"] == 1
    (tool,) = [r for r in probe.trace.stages if r.node == "math"]
    assert tool.step_id == step.id
    assert report["model_calls"] == model_calls
    assert report["attempts"] == len(probe.data["responses"]) + int(parallel)
    if expected is None:
        assert outcome.status == tool.status == state["status"] == "failed"
        assert any(r.error_code == "division_by_zero" for r in probe.trace.stages)
        return
    assert outcome.status == tool.status == state["status"] == "success"
    assert outcome.value == expected
    if parallel:
        translation = state["outcomes"][plan.steps[1].id]
        assert translation.status == "success" and translation.value
        assert translation.value.lower().rstrip(".") in {
            "artificial intelligence is changing the future of technology",
            "artificial intelligence will change the future of technology",
            "artificial intelligence changes the future of technology",
        }
        assert state["output"].index(expected) < state["output"].index(
            translation.value
        )
    else:
        assert state["output"] == expected
