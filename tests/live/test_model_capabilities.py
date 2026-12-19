"""Opt-in probes for the configured model using synthetic inputs."""

import asyncio
import re
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from skillroute.llm import LLMClient, Result
from skillroute.ollama import OllamaClient

from .support import Probe, assert_persian, check_translation

pytestmark = [pytest.mark.live, pytest.mark.model]


@pytest.fixture
def client(discovered: tuple[OllamaClient, str], probe: Probe) -> LLMClient:
    return probe.tracked(discovered[0], "model")


def test_connection_and_exact_tag(discovered: tuple[OllamaClient, str]) -> None:
    model, digest = discovered
    assert re.fullmatch(r"(sha256:)?[0-9a-fA-F]{64}", digest)
    print(f"Connected to Ollama: {model.model} {digest}")


@pytest.fixture
def greeting(client: LLMClient) -> Result[str]:
    return asyncio.run(client.text("در یک جمله به فارسی به مهمانان خوشامد بگو."))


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


def test_translation_into_persian(client: LLMClient, probe: Probe) -> None:
    text = asyncio.run(
        client.text("Translate into Persian: The red apple is on the table.")
    ).value
    check_translation(text, probe)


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


@pytest.fixture
def arithmetic(client: LLMClient, probe: Probe) -> Decision:
    probe.expect(["calculator"])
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
    client: LLMClient, probe: Probe, request_text: str, skills: list[str]
) -> None:
    probe.expect(skills)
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
    client: LLMClient, probe: Probe, request_text: str, skills: list[str]
) -> None:
    probe.expect(skills, dependent=True)
    result = classify(client, request_text)
    assert result.status == "ready"
    assert result.skills == skills
    assert result.dependent


def test_missing_translation_target(client: LLMClient, probe: Probe) -> None:
    probe.expect([])
    result = classify(client, "Translate this sentence: 'The parade starts at noon.'")
    assert result.status == "clarification"
    assert result.skills == []
    assert not result.dependent


def test_translation_to_english(client: LLMClient) -> None:
    answer = asyncio.run(
        client.text("Translate into English: سارا ۲۷ کتاب را نفروخت.")
    ).value.lower()
    assert "sara" in answer and "27" in answer and "book" in answer
    assert re.search(r"(?:not|n['’]t|never)\s+(?:sell|sold)", answer)


def test_persian_instruction(client: LLMClient) -> None:
    answer = asyncio.run(
        client.text(
            "فقط نام و عدد را با یک فاصله بنویس، بدون توضیح. نام سارا و عدد ۲۷ است."
        )
    ).value
    assert answer.strip() == "سارا ۲۷"


def test_preserve_facts(client: LLMClient) -> None:
    answer = asyncio.run(
        client.text(
            "در یک جملهٔ فارسی خلاصه کن و نام، عدد و نتیجه را نگه دار. "
            "لیلا ۱۲ چراغ را روز جمعه در انبار بررسی کرد. هیچ چراغی خراب نبود."
        )
    ).value
    assert_persian(answer)
    assert "لیلا" in answer and re.search("۱۲|12", answer)
    assert "چراغ" in answer and re.search("نبود|نشد|نداشت|سالم", answer)


@pytest.mark.parametrize(
    ("query", "skill"),
    [
        ("به انگلیسی ترجمه کن: «صبح سرد است.»", "translator"),
        ("چرا برگ درختان سبز است؟", "general_chat"),
    ],
    ids=["translation", "knowledge"],
)
def test_single_classification(
    client: LLMClient, probe: Probe, query: str, skill: str
) -> None:
    probe.expect([skill])
    result = classify(client, query)
    assert result.status == "ready"
    assert result.skills == [skill]
    assert not result.dependent
