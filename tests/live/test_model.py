"""Opt-in probes for the configured model using synthetic inputs."""

import asyncio
import re
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import SettingsError

from skillroute.factory import create_llm_client
from skillroute.llm import LLMClient, Result
from skillroute.ollama import OllamaClient, OllamaError
from skillroute.settings import Settings

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def discovered() -> tuple[OllamaClient, str]:
    try:
        settings = Settings()
        client = create_llm_client(settings)
    except (ValueError, SettingsError):
        pytest.fail(
            "Check LLM_PROVIDER, LLM_MODEL and local Ollama settings.", pytrace=False
        )
    assert isinstance(client, OllamaClient)
    assert client.model == settings.llm_model
    try:
        digest = asyncio.run(client.model_digest())
    except OllamaError as exc:
        pytest.fail(
            f"{exc}. Check LLM_BASE_URL and installed tag {client.model}.",
            pytrace=False,
        )
    return client, digest


@pytest.fixture(scope="module")
def client(discovered: tuple[OllamaClient, str]) -> LLMClient:
    return discovered[0]


def test_connection_and_exact_tag(discovered: tuple[OllamaClient, str]) -> None:
    model, digest = discovered
    assert re.fullmatch(r"(sha256:)?[0-9a-fA-F]{64}", digest)
    print(f"Connected to Ollama: {model.model} {digest}")


@pytest.fixture(scope="module")
def greeting(client: LLMClient) -> Result[str]:
    return asyncio.run(client.text("در یک جمله به فارسی به مهمانان خوشامد بگو."))


def assert_persian(text: str) -> None:
    letters = [c for c in text if c.isalpha()]
    assert len(letters) >= 3
    assert sum("\u0600" <= c <= "\u06ff" for c in letters) > len(letters) / 2


def test_persian_text(greeting: Result[str]) -> None:
    assert_persian(greeting.value)


def test_token_usage(greeting: Result[str]) -> None:
    usage = greeting.attempts[-1].usage
    assert usage.input_tokens is not None and usage.input_tokens > 0
    assert usage.output_tokens is not None and usage.output_tokens > 0
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens


def test_attempts(greeting: Result[str]) -> None:
    for number, attempt in enumerate(greeting.attempts, start=1):
        assert attempt.number == number
        assert attempt.duration_ms > 0
    assert greeting.attempts[-1].status == "success"


def test_persian_summary(client: LLMClient) -> None:
    source = (
        "موزهٔ شهر از شنبه برای بازسازی سالن اصلی تعطیل شد. "
        "کارگران روز یکشنبه رنگ‌آمیزی را تمام کردند. "
        "مدیر موزه اعلام کرد که موزه روز سه‌شنبه دوباره باز می‌شود."
    )
    text = asyncio.run(
        client.text("زمان بازگشایی را در یک جملهٔ کوتاه فارسی خلاصه کن: " + source)
    ).value
    assert_persian(text)
    assert len(text.split()) < len(source.split())
    assert re.search(r"سه[‌ -]*شنبه", text)


def test_translation_into_persian(client: LLMClient) -> None:
    text = asyncio.run(
        client.text("Translate into Persian: The red apple is on the table.")
    ).value
    assert_persian(text)
    assert "سیب" in text and "میز" in text
    assert "قرمز" in text or "سرخ" in text


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["ready", "clarification"]
    skills: list[Literal["calculator", "translator", "summarizer", "general_chat"]] = (
        Field(max_length=2)
    )
    dependent: bool


def classify(client: LLMClient, request: str) -> Decision:
    instructions = (
        "Classify only. Never execute or compute. Return status ready and skills "
        "in request order. Set dependent true only if the second operation uses "
        "the first result. If a translation target is missing, use clarification "
        "with an empty skills list. Request: "
    )
    return asyncio.run(client.structured(instructions + request, Decision)).value


@pytest.fixture(scope="module")
def arithmetic(client: LLMClient) -> Decision:
    return classify(client, "حاصل ۲۳ ضرب در ۱۷ را حساب کن.")


def test_structured_schema(arithmetic: Decision) -> None:
    assert isinstance(arithmetic, Decision)


def test_persian_arithmetic_intent(arithmetic: Decision) -> None:
    assert arithmetic.status == "ready"
    assert arithmetic.skills == ["calculator"]
    assert not arithmetic.dependent


@pytest.mark.parametrize(
    ("request_text", "skills"),
    [
        (
            "Translate 'green tea' into Persian and separately calculate 16 + 9.",
            ["translator", "calculator"],
        ),
        (
            "این خبر را خلاصه کن: «باران بند آمد و بازی شروع شد.» "
            "جداگانه توضیح بده رنگین‌کمان چیست.",
            ["summarizer", "general_chat"],
        ),
    ],
    ids=["translation-math", "summary-chat"],
)
def test_independent_intents(
    client: LLMClient, request_text: str, skills: list[str]
) -> None:
    result = classify(client, request_text)
    assert result.status == "ready"
    assert sorted(result.skills) == sorted(skills)
    assert not result.dependent


@pytest.mark.parametrize(
    ("request_text", "skills"),
    [
        (
            "Summarize 'The pier closed for repairs. Boats moved east.' "
            "then translate the summary into Persian.",
            ["summarizer", "translator"],
        ),
        (
            "«باغ باز شد و مردم وارد شدند» را به انگلیسی ترجمه کن "
            "و سپس ترجمه را خلاصه کن.",
            ["translator", "summarizer"],
        ),
    ],
    ids=["summary-first", "translation-first"],
)
def test_dependent_intents(
    client: LLMClient, request_text: str, skills: list[str]
) -> None:
    result = classify(client, request_text)
    assert result.status == "ready"
    assert result.skills == skills
    assert result.dependent


def test_missing_translation_target(client: LLMClient) -> None:
    result = classify(client, "Translate this sentence: 'The parade starts at noon.'")
    assert result.status == "clarification"
    assert result.skills == []
    assert not result.dependent
