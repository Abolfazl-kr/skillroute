import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.graph import Outcome, build_graph
from skillroute.llm import GenerationError
from skillroute.registry import Skill, packaged_manifests
from skillroute.retrieval import RoutingContext


class Catalog:
    def search(self, query: str) -> RoutingContext:
        return RoutingContext(query, tuple(m.routing for m in packaged_manifests()))


def step(key: str, skill: str, literal: str | None = None) -> dict[str, object]:
    return {
        "id": key,
        "skill": skill,
        "arguments": {"target_language": "fa"} if skill == "translator" else {},
        "source": {"kind": "literal", "text": literal}
        if literal is not None
        else {"kind": "step", "step_id": "start"},
    }


def ready(*steps: dict[str, object], both: bool = False) -> Reply:
    return Reply(json.dumps({"status": "ready", "steps": steps, "return_both": both}))


@pytest.mark.parametrize(
    ("first", "second", "query", "intermediate", "final"),
    [
        (
            "summarizer",
            "translator",
            "Summarize 'Wind slowed trains.' then translate the summary into Persian.",
            "  Wind delayed trains.\n",
            "باد قطارها را کند کرد.",
        ),
        (
            "translator",
            "summarizer",
            "Translate 'Wind slowed trains.' to Persian then summarize it.",
            " باد  قطارها را کند می‌کند.\n",
            "باد حرکت قطارها را کند کرد.",
        ),
    ],
)
@pytest.mark.parametrize("both", [False, True])
def test_chain(
    first: str,
    second: str,
    query: str,
    intermediate: str,
    final: str,
    both: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if both:
        query += " Show both results."
    plan = ready(
        step("start", first, "Wind slowed trains."), step("end", second), both=both
    )
    client = ScriptedLLMClient([plan, Reply(intermediate), Reply(final)])
    send = AsyncMock(wraps=client.text)
    monkeypatch.setattr(client, "text", send)
    graph = build_graph(client, Catalog())
    state = asyncio.run(graph.ainvoke({"query": query}))
    assert state["query"] == query
    assert state["status"] == "success"
    assert send.await_count == 2
    inputs = [json.loads(call.args[0]) for call in send.await_args_list]
    assert [item["source"] for item in inputs] == ["Wind slowed trains.", intermediate]
    assert inputs[1]["original_query_parts"] == [query]
    assert inputs[int(second == "translator")]["target_language"] == "fa"
    assert state["outcomes"] == {
        "start": Outcome("success", intermediate),
        "end": Outcome("success", final),
    }
    expected = f"Task 1 ({first}): {intermediate}\nTask 2 ({second}): {final}"
    assert state["output"] == (expected if both else final)


def test_graph_reuse_and_repeated_skill() -> None:
    chain = ready(
        step("start", "summarizer", "The light dimmed."), step("end", "summarizer")
    )
    calc = ready(step("start", "calculator", "۳×۷"))
    chat = ready(step("hello", "general_chat", "سلام"))
    client = ScriptedLLMClient(
        [chain, Reply("Dim light."), Reply("Dim."), calc, chat, Reply("درود")]
    )
    graph = build_graph(client, Catalog())
    assert set(graph.get_graph().nodes) == {
        "__start__",
        "router",
        "fallback",
        "aggregate",
        "__end__",
        "summarizer",
        "translator",
        "calculator",
        "general_chat",
    }
    assert not graph.checkpointer
    first = asyncio.run(graph.ainvoke({"query": "Summarize twice: The light dimmed."}))
    assert first["output"] == "Dim."
    second = asyncio.run(graph.ainvoke({"query": "۳×۷"}))
    assert second["output"] == "21"
    assert second["outcomes"] == {"start": Outcome("success", "21")}
    third = asyncio.run(graph.ainvoke({"query": "سلام"}))
    assert third["output"] == "درود"
    assert third["outcomes"] == {"hello": Outcome("success", "درود")}


def test_failed_prerequisite(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = ready(step("start", "calculator", "1/0"), step("end", "general_chat"))
    client = ScriptedLLMClient([plan])
    send = AsyncMock()
    monkeypatch.setattr(client, "text", send)
    graph = build_graph(client, Catalog())
    state = asyncio.run(
        graph.ainvoke({"query": "Calculate 1/0 and explain the result"})
    )
    assert state["status"] == "failed"
    assert state["outcomes"] == {"start": Outcome("failed"), "end": Outcome("skipped")}
    assert "calculator" in state["output"]
    assert "Skipped" in state["output"]
    send.assert_not_called()


def test_second_failure_shows_first_result() -> None:
    plan = ready(step("start", "calculator", "7/2"), step("end", "general_chat"))
    graph = build_graph(ScriptedLLMClient([plan, Reply(None)]), Catalog())
    state = asyncio.run(graph.ainvoke({"query": "حاصل 7/2 را حساب کن و توضیح بده"}))
    assert state["status"] == "failed"
    assert (
        state["output"]
        == "کار 1 (calculator): 3.5\nکار 2 (general_chat): اجرا ناموفق بود."
    )


@pytest.mark.parametrize("status", ["clarification", "unsupported", "rejected"])
def test_fallback(status: str, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = AsyncMock()
    monkeypatch.setattr(Skill, "execute", spy)
    if status == "rejected":
        reply = ready(
            step("start", "calculator", "2+3"), step("end", "calculator", "4+5")
        )
        query, message = (
            "Calculate 2+3 and 4+5",
            "Two independent tasks are not supported yet.",
        )
    else:
        query, message = (
            ("Translate 'tea'", "Which language?")
            if status == "clarification"
            else ("Send mail", "Cannot send mail.")
        )
        reply = Reply(json.dumps({"status": status, "message": message}))
    graph = build_graph(ScriptedLLMClient([reply]), Catalog())
    state = asyncio.run(graph.ainvoke({"query": query}))
    assert state["status"] == status
    assert state["output"] == message
    assert state["outcomes"] == {}
    spy.assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    [
        step("end", "unknown"),
        step("start", "summarizer"),
        {**step("end", "translator"), "arguments": {}},
        {**step("end", "general_chat"), "source": {"kind": "step", "step_id": "end"}},
    ],
)
def test_invalid_second_step_blocks_first(
    invalid: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = AsyncMock()
    monkeypatch.setattr(Skill, "execute", spy)
    plan = ready(step("start", "calculator", "1+2"), invalid)
    graph = build_graph(ScriptedLLMClient([plan]), Catalog())
    with pytest.raises(GenerationError):
        asyncio.run(graph.ainvoke({"query": "Calculate 1+2 then explain it"}))
    spy.assert_not_called()
