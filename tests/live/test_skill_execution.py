"""Direct execution via packaged handlers with real model and Python tool."""

import asyncio

import pytest

from skillroute.ollama import OllamaClient
from skillroute.text_skills import request_registry

from .cases import APPLE, CASES, NEWS, QUESTION, Case, check_answer
from .support import Probe

pytestmark = pytest.mark.live


@pytest.mark.parametrize("case", CASES[:4], ids=lambda c: c.name)
def test_skill(case: Case, probe: Probe, discovered: tuple[OllamaClient, str]) -> None:
    skill = case.skills[0]
    client = probe.tracked(discovered[0], skill)
    source = "۹۶ را بر ۸ تقسیم کن"
    query = source if skill == "calculator" else case.query
    args = {
        "calculator": {"expression": source},
        "summarizer": {
            "text": NEWS,
            "focus": "زمان بازگشایی",
            "length": "یک جملهٔ کوتاه",
            "target_language": "فارسی",
        },
        "translator": {"text": APPLE, "target_language": "فارسی"},
        "general_chat": {"message": QUESTION},
    }
    values: list[str] = []

    def tool(expression: str) -> str:
        result = probe.trace.math("s1", expression)
        values.append(result)
        return result

    handler = request_registry(client, query, tool=tool)[skill]
    probe.data.update(selected_skills=[skill], mode="single")
    with probe.trace.stage(skill, "s1"):
        answer = asyncio.run(handler.execute(args[skill]))
    report = probe.trace.report(None)
    assert report["model_calls"] == 1
    assert report["math_calls"] == int(skill == "calculator")
    if skill == "calculator":
        assert values == ["12"]
        assert answer == values[0]
    else:
        assert handler.execution_prompt
        check_answer(probe, case, 0, answer)
