"""Stateless execution of validated single and dependent requests."""

from dataclasses import dataclass
from typing import Literal, NotRequired

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from skillroute.llm import LLMClient
from skillroute.plans import PreviousResult, Ready
from skillroute.registry import packaged_manifests
from skillroute.routing import (
    AsyncNode,
    Retriever,
    RoutingInput,
    RoutingState,
    routing_node,
)
from skillroute.text_skills import request_registry


@dataclass(frozen=True)
class Outcome:
    status: Literal["success", "failed", "skipped"]
    value: str | None = None


class ExecutionState(RoutingState):
    outcomes: NotRequired[dict[str, Outcome]]
    status: NotRequired[
        Literal["success", "failed", "clarification", "unsupported", "rejected"]
    ]
    output: NotRequired[str]


def _persian(query: str) -> bool:
    first = next((char for char in query if char.isalpha()), "")
    return "\u0600" <= first <= "\u06ff"


async def _dispatch(state: ExecutionState) -> str:
    plan = state["decision"]
    if not isinstance(plan, Ready) or plan.mode == "parallel":
        return "fallback"
    outcomes = state.get("outcomes", {})
    for step in plan.steps:
        if step.id not in outcomes:
            return step.skill
        if outcomes[step.id].status == "failed":
            break
    return "aggregate"


async def _fallback(state: ExecutionState) -> dict[str, object]:
    decision = state["decision"]
    if isinstance(decision, Ready):
        message = (
            "اجرای دو کار مستقل هنوز پشتیبانی نمی‌شود."
            if _persian(state["query"])
            else "Two independent tasks are not supported yet."
        )
        return {"status": "rejected", "output": message, "outcomes": {}}
    return {"status": decision.status, "output": decision.message, "outcomes": {}}


def _execution_node(client: LLMClient, skill_id: str) -> AsyncNode[ExecutionState]:
    async def execute(state: ExecutionState) -> dict[str, object]:
        plan = state["decision"]
        assert isinstance(plan, Ready)
        outcomes = state.get("outcomes", {})
        step = plan.steps[len(outcomes)]
        assert step.skill == skill_id
        previous = (
            outcomes[step.source.step_id].value
            if isinstance(step.source, PreviousResult)
            else None
        )
        skill = request_registry(client, state["query"])[skill_id]
        try:
            arguments = step.resolve(previous)
            result = await skill.execute(arguments.model_dump())
            outcome = Outcome("success", result)
        except Exception:
            # Handler errors can contain private payloads. Cancellation propagates.
            outcome = Outcome("failed")
        return {"outcomes": {**outcomes, step.id: outcome}}

    return execute


async def _aggregate(state: ExecutionState) -> dict[str, object]:
    plan = state["decision"]
    assert isinstance(plan, Ready)
    outcomes = dict(state["outcomes"])
    fa = _persian(state["query"])
    lines = []
    failed = False
    for number, step in enumerate(plan.steps, 1):
        outcome = outcomes.setdefault(step.id, Outcome("skipped"))
        if outcome.status == "skipped":
            value = (
                "به دلیل خطای کار قبلی اجرا نشد."
                if fa
                else "Skipped because the prerequisite failed."
            )
        elif outcome.status == "failed":
            failed = True
            value = "اجرا ناموفق بود." if fa else "Execution failed."
        else:
            assert outcome.value is not None
            value = outcome.value
        label = "کار" if fa else "Task"
        lines.append(f"{label} {number} ({step.skill}): {value}")

    show_labels = failed or (plan.return_both and len(plan.steps) > 1)
    return {
        "status": "failed" if failed else "success",
        "output": "\n".join(lines)
        if show_labels
        else outcomes[plan.steps[-1].id].value,
        "outcomes": outcomes,
    }


def build_graph(
    client: LLMClient, retriever: Retriever
) -> CompiledStateGraph[ExecutionState, None, RoutingInput, ExecutionState]:
    graph = StateGraph(ExecutionState, input_schema=RoutingInput)
    graph.add_node("router", routing_node(client, retriever))
    graph.add_edge(START, "router")
    graph.add_node("fallback", _fallback)
    graph.add_node("aggregate", _aggregate)
    skills = [manifest.routing.id for manifest in packaged_manifests()]
    graph.add_conditional_edges("router", _dispatch, [*skills, "fallback"])
    for skill_id in skills:
        graph.add_node(skill_id, _execution_node(client, skill_id))
        graph.add_conditional_edges(skill_id, _dispatch, [*skills, "aggregate"])
    graph.add_edge("fallback", END)
    graph.add_edge("aggregate", END)
    return graph.compile()
