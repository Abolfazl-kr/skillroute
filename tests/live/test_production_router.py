import asyncio

import pytest
from langsmith import tracing_context

from skillroute.ollama import OllamaClient
from skillroute.plans import Ready
from skillroute.retrieval import SemanticIndex
from skillroute.routing import build_routing_graph
from skillroute.text_skills import request_registry
from skillroute.tracing import TracedClient, TracedRetriever

from .cases import CASES, Case, RankedSearch, check_plan
from .support import Probe

pytestmark = pytest.mark.live


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_route(
    case: Case, probe: Probe, discovered: tuple[OllamaClient, str], index: SemanticIndex
) -> None:
    client = TracedClient(discovered[0], probe.trace, "@router", "router")
    registry = request_registry(client, case.query)
    search = RankedSearch(index, probe, case)
    probe.data["expected"].update(return_both=False, return_last=False)
    graph = build_routing_graph(client, TracedRetriever(search, probe.trace))
    with tracing_context(enabled=False), probe.trace.stage("router"):
        state = asyncio.run(graph.ainvoke({"query": case.query}))
    assert state["query"] == case.query
    assert probe.data["scores"].keys() <= registry.keys()
    check_plan(probe, case, state["decision"])
    plan = state["decision"]
    if isinstance(plan, Ready):
        # The routing contract reserves flags for explicit display preferences.
        probe.phase = "routing_display_flags"
        assert not plan.return_both and not plan.return_last
    assert state["mode"] == case.mode
    assert probe.trace.report(probe.decision)["math_calls"] == 0
