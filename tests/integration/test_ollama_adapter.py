import asyncio
import json
import sys
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, HttpUrl

from skillroute.accounting import RequestAccounting, Total
from skillroute.factory import create_llm_client
from skillroute.llm import GenerationError, Usage
from skillroute.ollama import OllamaClient, OllamaError
from skillroute.settings import Settings
from skillroute.smoke import main, smoke


class Answer(BaseModel):
    value: int


@pytest.fixture(autouse=True)
def local_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-cloud-key")


def local(
    handler: Callable[[httpx.Request], httpx.Response], retries: int = 0
) -> OllamaClient:
    client = create_llm_client(
        Settings(llm_max_retries=retries), transport=httpx.MockTransport(handler)
    )
    assert isinstance(client, OllamaClient)
    return client


def test_native_requests_and_usage() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert req.method == "POST"
        assert str(req.url) == "http://127.0.0.1:11434/api/chat"
        assert "authorization" not in req.headers
        assert b"synthetic-cloud-key" not in req.content
        body = json.loads(req.content)
        assert body["stream"] is False
        assert body["model"] == "qwen4:latest"
        assert body["options"]["temperature"] == 0
        assert body["messages"][-1] == {"role": "user", "content": "  می‌روم  "}
        if calls == 1:
            assert "format" not in body
            assert len(body["messages"]) == 1
            return httpx.Response(
                200,
                json={
                    "message": {"content": "hi", "thinking": "private"},
                    "eval_count": 0,
                },
            )
        assert body["format"] == Answer.model_json_schema()
        assert "JSON" in body["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "message": {"content": '{"value":7}'},
                "prompt_eval_count": 0,
                "eval_count": 0,
            },
        )

    client = local(handler)
    result = asyncio.run(client.text("  می‌روم  "))
    assert result.value == "hi"
    assert result.attempts[0].usage == Usage(None, 0, None)
    assert result.attempts[0].reported_usd is None
    assert result.attempts[0].duration_ms > 0
    typed = asyncio.run(client.structured("  می‌روم  ", Answer))
    assert typed.value == Answer(value=7)
    assert typed.attempts[0].usage == Usage(0, 0, 0)
    assert calls == 2


@pytest.mark.parametrize("content", [None, "", " ", "not-json", '{"value":"wrong"}'])
def test_bad_completion_keeps_counts(content: str | None) -> None:
    client = local(
        lambda req: httpx.Response(
            200,
            json={
                "message": {"content": content, "thinking": "private"},
                "prompt_eval_count": 3,
                "eval_count": 1,
            },
        )
    )
    with pytest.raises(GenerationError) as error:
        asyncio.run(client.structured("private", Answer))
    (attempt,) = error.value.attempts
    assert attempt.status == "invalid_output"
    assert attempt.usage == Usage(3, 1, 4)
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    ("code", "message", "status"),
    [
        (404, "model not found", "model_not_installed"),
        (400, "unsupported schema", "unsupported_schema"),
        (401, "bad credentials", "request_rejected"),
    ],
)
def test_permanent_error(
    code: int, message: str, status: str, caplog: pytest.LogCaptureFixture
) -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(code, json={"error": message + " private"})

    with pytest.raises(GenerationError) as error:
        asyncio.run(local(handler, 3).structured("private", Answer))
    (attempt,) = error.value.attempts
    assert calls == 1 and attempt.status == status
    assert "private" not in str(error.value) + caplog.text + repr(attempt)


def test_transient_failures_are_counted_once() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("private")
        if calls == 2:
            raise httpx.ReadTimeout("private")
        if calls == 3:
            return httpx.Response(503)
        return httpx.Response(200, content=b"broken")

    with pytest.raises(GenerationError) as error:
        asyncio.run(local(handler, 3).text("private"))
    assert calls == 4
    assert [(a.number, a.status) for a in error.value.attempts] == [
        (1, "connection_error"),
        (2, "timeout"),
        (3, "server_error"),
        (4, "invalid_output"),
    ]
    assert "private" not in str(error.value)


def test_cancel_propagates() -> None:
    def cancel(req: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(local(cancel, 3).text("test"))


def test_smoke_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["smoke"])
    monkeypatch.setattr(
        "skillroute.smoke.create_llm_client", lambda _: pytest.fail("live")
    )
    assert main() == 0


def test_exact_tag_required() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET" and req.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "qwen4:other"}]})

    with pytest.raises(OllamaError, match="Exact model tag"):
        asyncio.run(smoke(local(handler)))


def test_smoke_report(capsys: pytest.CaptureFixture[str]) -> None:
    digest = "a" * 64
    paths = []

    def handler(req: httpx.Request) -> httpx.Response:
        paths.append(req.url.path)
        assert "authorization" not in req.headers
        if req.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen4:latest", "digest": digest}]}
            )
        content = (
            '{"language":"fa"}' if "format" in json.loads(req.content) else "private"
        )
        return httpx.Response(200, json={"message": {"content": content}})

    assert asyncio.run(smoke(local(handler))) == 1
    assert paths == ["/api/tags", "/api/chat", "/api/chat"]
    report = capsys.readouterr().out
    assert digest in report and "private" not in report
    assert "FAIL Persian greeting" in report
    assert "usage" in report and "duration_ms" in report


def test_local_only() -> None:
    with pytest.raises(ValueError, match="loopback"):
        create_llm_client(Settings(llm_base_url=HttpUrl("https://example.test")))


def test_request_deadline() -> None:
    async def slow(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        pytest.fail("deadline was not enforced")

    client = create_llm_client(
        Settings(llm_timeout_seconds=0.02, llm_max_retries=0),
        transport=httpx.MockTransport(slow),
    )
    with pytest.raises(GenerationError) as error:
        asyncio.run(client.text("test"))
    (attempt,) = error.value.attempts
    assert attempt.status == "timeout"


def test_invalid_then_valid_preserves_both_attempts() -> None:
    replies = iter(["{}", '{"value":1}'])

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"message": {"content": next(replies)}, "eval_count": 2}
        )

    result = asyncio.run(local(handler, 1).structured("test", Answer))
    assert result.value.value == 1
    assert [a.status for a in result.attempts] == ["invalid_output", "success"]
    assert [a.usage.output_tokens for a in result.attempts] == [2, 2]


def test_unrepresentable_schema_never_sent() -> None:
    class InvalidSchema(BaseModel):
        callback: Callable[[], int]

    client = local(lambda req: pytest.fail("unexpected request"))
    with pytest.raises(OllamaError, match="Unsupported output schema"):
        asyncio.run(client.structured("test", InvalidSchema))


@pytest.mark.parametrize(
    "reply", ["سلام!", "<think>hidden</think>سلام!", "سلام! چطوری؟", "!!!"]
)
def test_console_smoke(
    reply: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def respond(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen4:latest", "digest": "f" * 64}]}
            )
        answer = '{"language":"fa"}' if "format" in json.loads(req.content) else reply
        return httpx.Response(
            200,
            json={
                "message": {"content": answer, "thinking": "hidden"},
                "prompt_eval_count": 10,
                "eval_count": 3,
            },
        )

    monkeypatch.setattr(sys, "argv", ["smoke", "--live"])
    monkeypatch.setattr("skillroute.smoke.create_llm_client", lambda _: local(respond))
    assert main() == (0 if reply == "سلام!" else 1)
    report = capsys.readouterr().out
    assert "hidden" not in report and "synthetic-cloud-key" not in report
    if reply == "سلام!":
        assert reply in report
    assert '{"language":"fa"}' in report
    assert "input_tokens=10 output_tokens=3" in report
    assert "Provider-reported USD=N/A (partial, 0/2 known)" in report
    assert "Hypothetical reference USD=N/A" in report
    assert "PASS text generation" in report
    assert ("PASS Persian greeting" in report) == (reply == "سلام!")
    assert ("FAIL Persian greeting" in report) == (reply != "سلام!")


def test_smoke_failure(capsys: pytest.CaptureFixture[str]) -> None:
    def respond(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen4:latest", "digest": "f" * 64}]}
            )
        return httpx.Response(503, json={"error": "hidden"})

    assert asyncio.run(smoke(local(respond))) == 1
    report = capsys.readouterr().out
    assert "FAIL Persian text" in report and "hidden" not in report


def test_local_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = {
        "model": "qwen4:latest",
        "created_at": "2026-03-01T10:00:00Z",
        "message": {"role": "assistant", "content": "سلام", "thinking": "hidden"},
        "done": True,
        "done_reason": "stop",
        "total_duration": 910000000,
        "prompt_eval_count": 1000,
        "prompt_eval_duration": 250000000,
        "eval_count": 500,
        "eval_duration": 640000000,
    }
    client = local(lambda req: httpx.Response(200, json=fixture))
    monkeypatch.setenv("REFERENCE_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("REFERENCE_OUTPUT_USD_PER_MILLION", "4")
    account = RequestAccounting(Settings())
    asyncio.run(account.run("1", "chat", client.text("synthetic")))
    report = account.snapshot()
    (row,) = report.records
    assert row.attempt.usage == Usage(1000, 500, 1500)
    assert row.attempt.reported_usd is None
    assert report.reported_usd == Total(None, 0, True)
    assert report.estimated_usd == Total(Decimal("0.004"), 1, False)
    assert "hidden" not in repr(report) and "synthetic" not in repr(report)


def test_concurrent_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    barrier = asyncio.Barrier(4)

    async def respond(req: httpx.Request) -> httpx.Response:
        tokens = int(json.loads(req.content)["messages"][-1]["content"])
        await barrier.wait()
        return httpx.Response(
            200,
            json={
                "message": {"content": "ok"},
                "prompt_eval_count": tokens,
                "eval_count": 1,
            },
        )

    settings = Settings()
    client = create_llm_client(settings, transport=httpx.MockTransport(respond))
    clock = iter([1.0, 1.0, 1.125, 1.125])
    monkeypatch.setattr("skillroute.accounting.perf_counter", lambda: next(clock))
    first, second = RequestAccounting(settings), RequestAccounting(settings)

    async def parallel() -> None:
        await asyncio.gather(
            first.run("a", "chat", client.text("10")),
            second.run("a", "chat", client.text("100")),
            first.run("b", "chat", client.text("20")),
            second.run("b", "chat", client.text("200")),
        )

    asyncio.run(parallel())
    left, right = first.snapshot(), second.snapshot()
    assert left.request_id != right.request_id
    assert left.total_tokens == Total(32, 2, False)
    assert right.total_tokens == Total(302, 2, False)
    for report in (left, right):
        assert report.elapsed_ms == 125
        assert [row.step_id for row in report.records] == ["a", "b"]
        assert all(row.request_id == report.request_id for row in report.records)


def test_docker_desktop_host_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().llm_base_url.host == "127.0.0.1"
    monkeypatch.setenv("LLM_BASE_URL", "http://host.docker.internal:11434")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://host.docker.internal:11434/api/chat"
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"message": {"content": "ok"}})

    assert asyncio.run(local(handler).text("hello")).value == "ok"
    monkeypatch.setenv("LLM_BASE_URL", "http://host.docker.internal.example:11434")
    with pytest.raises(ValueError, match="loopback"):
        Settings()


@pytest.mark.parametrize("think", [None, False, True])
def test_local_thinking_option_is_explicit(
    think: bool | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if think is not None:
        monkeypatch.setenv("OLLAMA_THINK", str(think).lower())
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        content = '{"value":1}' if "format" in body else "ok"
        return httpx.Response(200, json={"message": {"content": content}})

    client = local(respond)
    asyncio.run(client.text("hello"))
    asyncio.run(client.structured("one", Answer))
    assert len(requests) == 2
    for body in requests:
        assert body["options"] == {"temperature": 0, "seed": 0}
        if think is None:
            assert "think" not in body
        else:
            assert body["think"] is think
