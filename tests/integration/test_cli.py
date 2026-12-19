import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from typer.testing import CliRunner

from skillroute import cli
from skillroute.factory import create_llm_client
from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.llm import Usage
from skillroute.registry import packaged_manifests
from skillroute.retrieval import CandidateRank, RoutingContext, SemanticIndex
from skillroute.settings import Settings

runner = CliRunner()


class Index:
    def search(self, query: str) -> RoutingContext:
        entries = tuple(m.routing for m in packaged_manifests())
        ranks = tuple(CandidateRank(m.id, i, i, None) for i, m in enumerate(entries, 1))
        return RoutingContext(query, entries, "semantic", ranks)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(SemanticIndex, "local", lambda settings: Index())
    monkeypatch.setattr(
        cli, "create_llm_client", lambda settings: ScriptedLLMClient([])
    )


def script(monkeypatch: pytest.MonkeyPatch, *replies: Reply) -> ScriptedLLMClient:
    client = ScriptedLLMClient(replies, max_retries=1)
    monkeypatch.setattr(cli, "create_llm_client", lambda settings: client)
    return client


def plan(skill: str, text: str, follow: str | None = None) -> str:
    steps = [
        {
            "id": "router",
            "skill": skill,
            "arguments": {},
            "source": {"kind": "literal", "text": text},
        }
    ]
    if follow:
        steps.append(
            {
                "id": "next",
                "skill": follow,
                "arguments": {},
                "source": {"kind": "step", "step_id": "router"},
            }
        )
    return json.dumps({"status": "ready", "steps": steps})


@pytest.mark.parametrize("stdin", [True, False])
def test_answer_only(monkeypatch: pytest.MonkeyPatch, stdin: bool) -> None:
    query = "سلام  دنیا\nچطوری؟"
    client = script(
        monkeypatch, Reply(plan("general_chat", query)), Reply("خوبم [blue]")
    )
    send = AsyncMock(wraps=client.structured)
    monkeypatch.setattr(client, "structured", send)
    args = ["chat"] if stdin else ["chat", query]
    result = runner.invoke(cli.app, args, input=query if stdin else None)
    assert result.exit_code == 0
    assert result.output == "خوبم [blue]\n"
    assert send.await_args is not None
    assert send.await_args.args[0] == query


def test_json_trace_retries_and_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFERENCE_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("REFERENCE_OUTPUT_USD_PER_MILLION", "4")
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-sentinel")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_MODEL", "mock-cloud")
    script(
        monkeypatch,
        Reply("private reasoning", duration_ms=3),
        Reply(
            plan("calculator", "۶×۷", "general_chat"),
            usage=Usage(1000, 500, 1500),
            reported_usd=Decimal("0"),
        ),
        Reply("چهل و دو", usage=Usage(0, 0, 0)),
    )
    result = runner.invoke(
        cli.app, ["chat", "--json", "--trace", "حاصل ۶×۷ را توضیح بده"]
    )
    assert result.exit_code == 0
    for private in ("secret-sentinel", "private reasoning", "۶×۷", "حاصل"):
        assert private not in result.output
    data = json.loads(result.output)
    assert data["output"] == "چهل و دو"
    trace = data["trace"]
    assert trace["provider"] == "openrouter" and trace["model"] == "mock-cloud"
    assert trace["mode"] == "sequential"
    assert trace["steps"][1]["depends_on"] == "router"
    assert trace["retrieval"]["candidates"][0]["rank"] == 1
    assert trace["elapsed_ms"] >= 0
    assert trace["math_calls"] == 1
    assert trace["model_calls"] == 2 and trace["attempts"] == 3
    rows = [r for r in trace["rows"] if r["attempt"]]
    assert [r["attempt"] for r in rows] == [1, 2, 1]
    assert rows[0]["status"] == "invalid_output" and rows[0]["duration_ms"] == 3
    assert rows[0]["reported_usd"] is None
    assert rows[1]["reported_usd"] == "0" and rows[1]["estimated_usd"] == "0.004"
    assert rows[2]["node"] == "general_chat"
    assert trace["totals"]["total_tokens"] == {
        "partial": True,
        "known_attempts": 2,
        "value": 1500,
    }
    assert trace["totals"]["reported_usd"] == {
        "partial": True,
        "known_attempts": 1,
        "value": "0",
    }
    assert trace["rates"]["source"] == "user-supplied"
    assert {"router", "retrieval", "math", "join", "aggregate"} <= {
        r["node"] for r in trace["rows"] if r["attempt"] is None
    }


@pytest.mark.parametrize("width", [42, 80, 150])
def test_rich_trace(monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    monkeypatch.setenv("REFERENCE_INPUT_USD_PER_MILLION", "0.001")
    monkeypatch.setenv("REFERENCE_OUTPUT_USD_PER_MILLION", "0")
    script(monkeypatch, Reply(plan("calculator", "۳+۴"), usage=Usage(1, 0, 1)))
    result = runner.invoke(
        cli.app,
        ["chat", "۳+۴", "--trace"],
        env={"COLUMNS": str(width), "NO_COLOR": "1"},
        color=True,
    )
    assert result.exit_code == 0
    assert result.output.startswith("7\n")
    assert "\x1b" not in result.output and "۳+۴" not in result.output
    assert max(map(len, result.output.splitlines())) <= width
    text = " ".join(result.output.split())
    for item in (
        "ollama",
        "single",
        "math",
        "partial 0/1",
        "reported USD N/A",
        "0.000000001",
        "Wall",
    ):
        assert item in text


@pytest.mark.parametrize(
    ("status", "exit_code"),
    [("clarification", 0), ("unsupported", 0), ("failed", 1), ("error", 1)],
)
def test_json_exit_codes(
    monkeypatch: pytest.MonkeyPatch, status: str, exit_code: int
) -> None:
    if status == "failed":
        script(monkeypatch, Reply(plan("calculator", "1/0")))
    elif status == "error":
        script(monkeypatch, Reply(None), Reply(None))
    else:
        script(
            monkeypatch,
            Reply(json.dumps({"status": status, "message": "درخواست را بررسی کنید."})),
        )
    result = runner.invoke(cli.app, ["chat", "--json", "1/0"])
    assert result.exit_code == exit_code
    data = json.loads(result.output)
    assert data["status"] == status
    assert set(data) == {"status", "output"}


def test_empty_input() -> None:
    result = runner.invoke(cli.app, ["chat", "--json"], input="  ")
    assert result.exit_code == 2
    assert json.loads(result.output)["status"] == "error"


def test_failed_routing_preserves_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    script(monkeypatch, Reply("private text"), Reply(None))
    result = runner.invoke(cli.app, ["chat", "--json", "--trace", "secret request"])
    assert result.exit_code == 1
    assert "secret request" not in result.output and "private text" not in result.output
    trace = json.loads(result.output)["trace"]
    assert trace["attempts"] == 2
    assert trace["math_calls"] == 0
    assert trace["rows"][1]["status"] == "timeout"


def test_mocked_ollama_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        content = plan("general_chat", "سلام") if "format" in body else "درود"
        return httpx.Response(
            200,
            json={
                "message": {"content": content, "thinking": "hidden-sentinel"},
                "prompt_eval_count": 17,
                "eval_count": 3,
            },
        )

    client = create_llm_client(Settings(), transport=httpx.MockTransport(respond))
    monkeypatch.setattr(cli, "create_llm_client", lambda settings: client)
    result = runner.invoke(cli.app, ["chat", "سلام", "--trace", "--json"])
    assert result.exit_code == 0
    assert "hidden-sentinel" not in result.output and "سلام" not in result.output
    data = json.loads(result.output)
    assert data["output"] == "درود"
    trace = data["trace"]
    assert trace["provider"] == "ollama"
    assert trace["totals"]["total_tokens"]["value"] == 40
    assert trace["totals"]["reported_usd"]["value"] is None
    assert trace["totals"]["estimated_usd"]["value"] is None


def test_parallel_trace_and_failed_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = json.loads(plan("calculator", "1/0"))
    raw["steps"].append(
        {
            "id": "b",
            "skill": "calculator",
            "arguments": {},
            "source": {"kind": "literal", "text": "4*8"},
        }
    )
    script(monkeypatch, Reply(json.dumps(raw)))
    result = runner.invoke(
        cli.app, ["chat", "Calculate 1/0 and 4*8", "--json", "--trace"]
    )
    assert result.exit_code == 1
    data = json.loads(result.output)
    assert "32" in data["output"]
    trace = data["trace"]
    assert trace["mode"] == "parallel" and trace["math_calls"] == 2
    assert {
        row["step_id"]: row["status"] for row in trace["rows"] if row["node"] == "math"
    } == {"router": "failed", "b": "success"}


def test_skip_on_failed_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    script(
        monkeypatch,
        Reply(plan("calculator", "six plus five", "general_chat")),
        Reply(None),
        Reply(None),
    )
    result = runner.invoke(
        cli.app, ["chat", "six plus five then explain", "--trace", "--json"]
    )
    assert result.exit_code == 1
    trace = json.loads(result.output)["trace"]
    assert trace["math_calls"] == 0 and trace["attempts"] == 3
    assert any(
        r["node"] == "general_chat" and r["status"] == "skipped" for r in trace["rows"]
    )


def test_calculator_trace_error_code(monkeypatch: pytest.MonkeyPatch) -> None:
    script(monkeypatch, Reply(plan("calculator", "7/0")))
    result = runner.invoke(cli.app, ["chat", "7/0", "--trace"], env={"COLUMNS": "100"})
    assert result.exit_code == 1
    assert "division_by_zero" in result.output
    assert "Math calls 1" in result.output
    assert "7/0" not in result.output
