"""Stateless execution of validated single, dependent and independent requests."""

from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter_ns
from typing import Annotated, Literal, NotRequired, Protocol

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send

from skillroute.arithmetic import CalculationError
from skillroute.llm import GenerationError, LLMClient
from skillroute.plans import PreviousResult, Ready, Step
from skillroute.registry import packaged_manifests
from skillroute.routing import (
    Retriever,
    RoutingInput,
    RoutingState,
    routing_node,
)
from skillroute.text_skills import request_registry
from skillroute.tracing import RequestTrace, Row, TracedClient, TracedRetriever


@dataclass(frozen=True)
class StepInput:
    query: str
    step: Step
    previous: str | None = None


@dataclass(frozen=True)
class Timing:
    start_ns: int
    end_ns: int

    @property
    def elapsed_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1_000_000


@dataclass(frozen=True)
class Outcome:
    status: Literal["success", "failed", "skipped"]
    value: str | None = None
    timing: Timing | None = field(default=None, compare=False)
    timed_out: bool = False


def merge_outcomes(
    existing: dict[str, Outcome], updates: dict[str, Outcome]
) -> dict[str, Outcome]:
    if existing.keys() & updates.keys():
        raise ValueError("Duplicate step outcome")
    return existing | updates


class ExecutionState(RoutingState):
    outcomes: Annotated[dict[str, Outcome], merge_outcomes]
    status: NotRequired[Literal["success", "failed", "clarification", "unsupported"]]
    output: NotRequired[str]
    started_ns: NotRequired[int]
    elapsed_ms: NotRequired[float]


def _elapsed(state: ExecutionState) -> float:
    return Timing(state["started_ns"], perf_counter_ns()).elapsed_ms


def _persian(query: str) -> bool:
    first = next((char for char in query if char.isalpha()), "")
    return "\u0600" <= first <= "\u06ff"


async def _dispatch(state: ExecutionState) -> str | list[Send]:
    plan = state["decision"]
    if not isinstance(plan, Ready):
        return "fallback"
    steps = plan.steps if plan.mode == "parallel" else plan.steps[:1]
    return [Send(step.skill, StepInput(state["query"], step)) for step in steps]


async def _fallback(state: ExecutionState) -> dict[str, object]:
    decision = state["decision"]
    assert not isinstance(decision, Ready)
    return {
        "status": decision.status,
        "output": decision.message,
        "elapsed_ms": _elapsed(state),
    }


class RuntimeNode[S, R](Protocol):
    async def __call__(self, state: S, *, runtime: Runtime[RequestTrace]) -> R: ...


def _measured[R](
    node: str, action: Callable[[ExecutionState], Awaitable[R]]
) -> RuntimeNode[ExecutionState, R]:
    async def run(state: ExecutionState, *, runtime: Runtime[RequestTrace]) -> R:
        trace = runtime.context
        with trace.stage(node) if trace else nullcontext():
            return await action(state)

    return run


def _execution_node(
    client: LLMClient, skill_id: str
) -> RuntimeNode[StepInput, dict[str, object]]:
    async def execute(
        state: StepInput, *, runtime: Runtime[RequestTrace]
    ) -> dict[str, object]:
        step = state.step
        assert step.skill == skill_id
        started = perf_counter_ns()
        result = None
        timed_out = False
        error_code = None
        try:
            if trace := runtime.context:
                tracked = TracedClient(client, trace, step.id, skill_id)
                registry = request_registry(
                    tracked, state.query, tool=partial(trace.math, step.id)
                )
            else:
                registry = request_registry(client, state.query)
            skill = registry[skill_id]
            arguments = step.resolve(state.previous)
            result = await skill.execute(arguments.model_dump())
        except CalculationError as exc:
            error_code = exc.code
        except GenerationError as exc:
            error_code = (
                "structured_validation_failed"
                if exc.attempts[-1].status == "invalid_output"
                else "provider_failure"
            )
            timed_out = exc.attempts[-1].status == "timeout"
        except TimeoutError:
            timed_out = True
            error_code = "provider_failure"
        except Exception:
            # Handler errors can contain private payloads. Cancellation propagates.
            pass
        timing = Timing(started, perf_counter_ns())
        outcome = Outcome(
            "success" if result is not None else "failed", result, timing, timed_out
        )
        if runtime.context:
            runtime.context.stages.append(
                Row(
                    skill_id,
                    step.id,
                    "timeout" if timed_out else outcome.status,
                    timing.elapsed_ms,
                    error_code=error_code,
                )
            )
        return {"outcomes": {step.id: outcome}}

    return execute


async def _join(state: ExecutionState) -> Command[str]:
    """Run once after all Send tasks in this superstep have finished."""
    plan = state["decision"]
    assert isinstance(plan, Ready)
    outcomes = state["outcomes"]
    if plan.mode == "sequential" and plan.steps[1].id not in outcomes:
        second = plan.steps[1]
        assert isinstance(second.source, PreviousResult)
        first = outcomes[second.source.step_id]
        if first.status == "success":
            task = StepInput(state["query"], second, first.value)
            return Command(goto=Send(second.skill, task))
        return Command(
            update={"outcomes": {second.id: Outcome("skipped")}}, goto="aggregate"
        )
    return Command(goto="aggregate")


async def _aggregate(state: ExecutionState) -> dict[str, object]:
    plan = state["decision"]
    assert isinstance(plan, Ready)
    outcomes = state["outcomes"]
    fa = _persian(state["query"])
    lines = []
    failed = False
    for number, step in enumerate(plan.steps, 1):
        outcome = outcomes[step.id]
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

    both = plan.return_both or (plan.mode == "parallel" and not plan.return_last)
    show_labels = failed or (both and len(plan.steps) > 1)
    return {
        "status": "failed" if failed else "success",
        "output": "\n".join(lines)
        if show_labels
        else outcomes[plan.steps[-1].id].value,
        "elapsed_ms": _elapsed(state),
    }


def build_graph(
    client: LLMClient, retriever: Retriever
) -> CompiledStateGraph[ExecutionState, RequestTrace, RoutingInput, ExecutionState]:
    async def timed_route(
        state: RoutingState, *, runtime: Runtime[RequestTrace]
    ) -> dict[str, object]:
        started = perf_counter_ns()
        trace = runtime.context
        with trace.stage("router") if trace else nullcontext():
            # The reserved prefix cannot collide with validated step IDs.
            route = routing_node(
                TracedClient(client, trace, "@router", "router") if trace else client,
                TracedRetriever(retriever, trace) if trace else retriever,
            )
            return {**await route(state), "started_ns": started}

    graph = StateGraph(
        ExecutionState, input_schema=RoutingInput, context_schema=RequestTrace
    )
    graph.add_node("router", timed_route)
    graph.add_edge(START, "router")
    graph.add_node("fallback", _measured("fallback", _fallback))
    graph.add_node("aggregate", _measured("aggregate", _aggregate))
    skills = [manifest.routing.id for manifest in packaged_manifests()]
    graph.add_node(
        "join", _measured("join", _join), destinations=(*skills, "aggregate")
    )
    graph.add_conditional_edges("router", _dispatch, [*skills, "fallback"])
    for skill_id in skills:
        graph.add_node(skill_id, _execution_node(client, skill_id))
        graph.add_edge(skill_id, "join")
    graph.add_edge("fallback", END)
    graph.add_edge("aggregate", END)
    return graph.compile()
