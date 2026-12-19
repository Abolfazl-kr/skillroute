import asyncio
import json
from collections.abc import Mapping
from unittest.mock import AsyncMock

import pytest

from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.graph import Outcome, build_graph
from skillroute.llm import GenerationError
from skillroute.registry import Skill, packaged_manifests
from skillroute.retrieval import RoutingContext
from skillroute.settings import Settings
from skillroute.tracing import RequestTrace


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
    assert inputs[int(first == "translator")] == {
        "source": intermediate if first == "translator" else "Wind slowed trains.",
        "target_language": "en",
    }
    assert set(inputs[int(second == "translator")]) == {"source", "target_language"}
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
        {**step("end", "general_chat"), "arguments": {"focus": "weather"}},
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


def test_parallel_summary_constraints_are_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = (
        "Summarize 'A' in one English sentence on costs and 'B' in Persian on risks."
    )
    left = {"target_language": "English", "length": "one sentence", "focus": "costs"}
    right = {"target_language": "Persian", "focus": "risks"}
    plan = ready(
        step("a", "summarizer", "A") | {"arguments": left},
        step("b", "summarizer", "B") | {"arguments": right},
    )
    client = ScriptedLLMClient([plan, Reply("a"), Reply("b")])
    send = AsyncMock(wraps=client.text)
    monkeypatch.setattr(client, "text", send)
    state = asyncio.run(build_graph(client, Catalog()).ainvoke({"query": query}))
    assert state["status"] == "success"
    payloads = [json.loads(c.args[0]) for c in send.await_args_list]
    assert sorted(payloads, key=lambda x: x["source"]) == [
        {"source": "A", **left},
        {"source": "B", **right},
    ]


@pytest.mark.parametrize(
    ("source", "reply", "code", "calls"),
    [
        ("abs(4)", None, "invalid_input", 0),
        ("3 plus 5", Reply('{"expression":null}'), "extraction_failed", 0),
        ("3 plus 5", Reply('{"expression":8}'), "structured_validation_failed", 0),
        ("3 plus 5", Reply(None), "provider_failure", 0),
        ("2//3", None, "unsupported_expression", 1),
        ("0^0", None, "evaluation_failed", 1),
        ("1/0", None, "division_by_zero", 1),
        ("2^40", None, "safety_limit", 1),
    ],
)
def test_calculator_trace(
    source: str, reply: Reply | None, code: str, calls: int
) -> None:
    plan = ready(step("s", "calculator", source))
    client = ScriptedLLMClient([plan, reply] if reply else [plan])
    trace = RequestTrace.create(Settings())
    state = asyncio.run(
        build_graph(client, Catalog()).ainvoke({"query": source}, context=trace)
    )
    assert state["status"] == "failed"
    report = trace.report(state["decision"])
    assert report["math_calls"] == calls
    assert report["model_calls"] == 1 + int(reply is not None)
    assert [r.error_code for r in trace.stages if r.error_code] == [code]
    assert code not in state["output"]


@pytest.mark.parametrize("base", ["8000000", "9000000"])
def test_parallel_discount_isolation(
    base: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = "Apply a 12% discount to 8 million dollars."
    plan = ready(step("a", "calculator", source), step("b", "translator", "Hello"))
    client = ScriptedLLMClient(
        [
            plan,
            Reply(json.dumps({"expression": f"8000000 - 12% of {base}"})),
            Reply("سلام"),
        ]
    )
    send = AsyncMock(wraps=client.structured)
    monkeypatch.setattr(client, "structured", send)
    trace = RequestTrace.create(Settings())
    query = source + " Translate Hello to Persian."
    state = asyncio.run(
        build_graph(client, Catalog()).ainvoke({"query": query}, context=trace)
    )
    assert "Hello" not in send.await_args_list[-1].args[0]
    assert state["outcomes"]["b"].value == "سلام"
    success = base == "8000000"
    assert state["outcomes"]["a"].value == ("7040000" if success else None)
    assert trace.report(state["decision"])["math_calls"] == int(success)
    assert state["status"] == ("success" if success else "failed")
