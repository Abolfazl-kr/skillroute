import asyncio
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel

from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.llm import GenerationError, LLMClient, Usage
from skillroute.settings import Settings


class Answer(BaseModel):
    count: int


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)


def test_offline_without_credentials() -> None:
    settings = Settings()
    assert settings.llm_provider == "ollama"
    assert settings.openrouter_api_key is None
    client: LLMClient = ScriptedLLMClient([Reply("سلام"), Reply('{"count":3}')])
    assert asyncio.run(client.text("hello")).value == "سلام"
    result = asyncio.run(client.structured("count", Answer))
    assert result.value == Answer(count=3)
    assert result.attempts[0].number == 1


def test_retry_preserves_attempts() -> None:
    client = ScriptedLLMClient(
        [
            Reply(None),
            Reply('{"count":"bad"}', usage=Usage(10, 2, 12), reported_usd=Decimal("0")),
            Reply('{"count":5}', model="test/model", reported_usd=Decimal("0.001")),
        ],
        max_retries=2,
    )
    result = asyncio.run(client.structured("count", Answer))
    assert result.value.count == 5
    assert [(a.number, a.status) for a in result.attempts] == [
        (1, "timeout"),
        (2, "invalid_output"),
        (3, "success"),
    ]
    first, second, third = result.attempts
    assert first.reported_usd is None
    assert second.usage == Usage(10, 2, 12)
    assert second.reported_usd == Decimal("0")
    assert third.model == "test/model"
    assert third.reported_usd == Decimal("0.001")


def test_invalid_output_stops_at_limit() -> None:
    client = ScriptedLLMClient(
        [Reply("bad-json"), Reply("{}"), Reply("next")], max_retries=1
    )
    with pytest.raises(GenerationError) as error:
        asyncio.run(client.structured("count", Answer))
    assert len(error.value.attempts) == 2
    assert "bad-json" not in str(error.value)
    assert asyncio.run(client.text("next")).value == "next"
