import asyncio
import json
from collections.abc import Mapping
from unittest.mock import AsyncMock

import pytest

from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.graph import Outcome, build_graph, merge_outcomes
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


def ready(*steps: dict[str, object], both: bool = False, last: bool = False) -> Reply:
    return Reply(
        json.dumps(
            {
                "status": "ready",
                "steps": steps,
                "return_both": both,
                "return_last": last,
            }
        )
    )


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
        "join",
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


@pytest.mark.parametrize("status", ["clarification", "unsupported"])
def test_fallback(status: str, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = AsyncMock()
    monkeypatch.setattr(Skill, "execute", spy)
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


@pytest.mark.parametrize("repeat", [False, True])
def test_parallel_overlap_and_one_join(
    monkeypatch: pytest.MonkeyPatch, repeat: bool
) -> None:
    second = "calculator" if repeat else "translator"
    source = "2+3" if repeat else "hello"
    expected = "5" if repeat else "سلام"
    plan = ready(step("z", "calculator", "7×6"), step("a", second, source))
    client = ScriptedLLMClient([plan] if repeat else [plan, Reply(expected)])
    query = (
        "Calculate 7×6 and 2+3"
        if repeat
        else "Calculate 7×6 and translate hello to Persian"
    )
    entered: list[str] = []
    finished: list[str] = []
    barrier = asyncio.Barrier(2)
    second_done = asyncio.Event()
    execute = Skill.execute

    async def gated(skill: Skill, args: Mapping[str, object]) -> str:
        value = str(args.get("expression", args.get("text")))
        entered.append(value)
        await barrier.wait()
        if value == "7×6":
            await second_done.wait()
        result = await execute(skill, args)
        finished.append(value)
        second_done.set()
        return result

    monkeypatch.setattr(Skill, "execute", gated)
    # Script monotonic readings for request start, two starts, two ends and finish.
    ticks = iter([0, 1, 2, 8, 9, 10])
    monkeypatch.setattr(
        "skillroute.graph.perf_counter_ns", lambda: next(ticks) * 1_000_000
    )
    graph = build_graph(client, Catalog())

    async def run() -> None:
        async with asyncio.timeout(5):
            updates = [
                update
                async for update in graph.astream(
                    {"query": query}, stream_mode="updates"
                )
            ]
        assert sorted(entered) == sorted(["7×6", source])
        assert finished == [source, "7×6"]
        assert sum("join" in update for update in updates) == 1
        aggregates = [
            update["aggregate"] for update in updates if "aggregate" in update
        ]
        assert len(aggregates) == 1
        assert aggregates[0]["output"] == (
            f"Task 1 (calculator): 42\nTask 2 ({second}): {expected}"
        )
        assert aggregates[0]["status"] == "success"
        assert aggregates[0]["elapsed_ms"] == 10
        timings = [
            outcome.timing
            for update in updates
            for node, change in update.items()
            if node in {"calculator", "translator"}
            for outcome in change["outcomes"].values()
        ]
        assert len(timings) == 2
        assert sum(t.elapsed_ms for t in timings) == 14
        assert max(t.start_ns for t in timings) < min(t.end_ns for t in timings)

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [True, False])
def test_parallel_partial_failure(timeout: bool) -> None:
    expression = "3+4" if timeout else "1/0"
    plan = ready(
        step("x", "calculator", expression), step("y", "translator", "hello"), last=True
    )
    client = ScriptedLLMClient([plan, Reply(None if timeout else "سلام")])
    graph = build_graph(client, Catalog())
    query = (
        f"Calculate {expression} and translate hello to Persian. Only show the latter."
    )
    state = asyncio.run(graph.ainvoke({"query": query}))
    assert state["status"] == "failed"
    failed, successful = ("y", "x") if timeout else ("x", "y")
    assert state["outcomes"][failed].status == "failed"
    assert state["outcomes"][failed].timed_out is timeout
    assert state["outcomes"][failed].timing is not None
    assert state["outcomes"][successful] == Outcome(
        "success", "7" if timeout else "سلام"
    )
    assert state["output"] == (
        "Task 1 (calculator): 7\nTask 2 (translator): Execution failed."
        if timeout
        else "Task 1 (calculator): Execution failed.\nTask 2 (translator): سلام"
    )


def test_parallel_last_only() -> None:
    plan = ready(
        step("x", "calculator", "4+5"), step("y", "calculator", "2+3"), last=True
    )
    graph = build_graph(ScriptedLLMClient([plan]), Catalog())
    state = asyncio.run(
        graph.ainvoke({"query": "Compute 4+5 and 2+3. Only show the last."})
    )
    assert state["output"] == "5"
    assert state["outcomes"] == {
        "x": Outcome("success", "9"),
        "y": Outcome("success", "5"),
    }


def test_reducer_rejects_duplicate_step() -> None:
    result = {"a": Outcome("success", "7")}
    with pytest.raises(ValueError, match="Duplicate step"):
        merge_outcomes(result, result)


def test_timeout_does_not_cancel_pending_sibling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ready(step("x", "calculator", "1+2"), step("y", "calculator", "4+5"))
    graph = build_graph(ScriptedLLMClient([plan]), Catalog())
    pending = asyncio.Event()
    expired = asyncio.Event()
    execute = Skill.execute

    async def gated(skill: Skill, args: Mapping[str, object]) -> str:
        if args["expression"] == "1+2":
            await pending.wait()
            expired.set()
            raise TimeoutError("private timeout detail")
        pending.set()
        await expired.wait()
        return await execute(skill, args)

    monkeypatch.setattr(Skill, "execute", gated)

    async def run() -> None:
        async with asyncio.timeout(5):
            state = await graph.ainvoke({"query": "Compute 1+2 and 4+5"})
        assert state["outcomes"]["x"].timed_out
        assert state["outcomes"]["y"] == Outcome("success", "9")
        assert "private" not in state["output"]
        assert "Task 2 (calculator): 9" in state["output"]

    asyncio.run(run())
