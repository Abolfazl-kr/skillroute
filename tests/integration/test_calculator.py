import asyncio
import json
from unittest.mock import Mock

import pytest

from skillroute.arithmetic import CalculationError, calculate
from skillroute.calculator import Calculator
from skillroute.contracts import SkillInput
from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.llm import GenerationError
from skillroute.registry import Skill, build_registry


def registered(client: ScriptedLLMClient, tool: Mock) -> Skill:
    async def unused(arguments: SkillInput, prompt: str | None) -> str:
        pytest.fail("Unexpected skill")

    return build_registry(
        {
            "calculator": Calculator(client, tool=tool),
            "translator": unused,
            "summarizer": unused,
            "general_chat": unused,
        }
    )["calculator"]


@pytest.mark.parametrize("source", ["۱۵ درصد از ۲۴۰", "۱۵ درصد از ۲۴۰ چقدر است؟"])
def test_direct_tool(source: str) -> None:
    spy = Mock(wraps=calculate)
    skill = registered(ScriptedLLMClient([]), spy)
    args = {"expression": source}
    assert asyncio.run(skill.execute(args)) == "36"
    spy.assert_called_once()
    assert args["expression"] == source


def test_structured_extraction_preserves_tool_string() -> None:
    spy = Mock(return_value="12.0000")
    client = ScriptedLLMClient([Reply('{"expression":"96/8"}')])
    skill = registered(client, spy)
    assert (
        asyncio.run(skill.execute({"expression": "۹۶ را بر ۸ تقسیم کن"})) == "12.0000"
    )
    spy.assert_called_once_with("96/8")


def test_natural_percent() -> None:
    spy = Mock(wraps=calculate)
    client = ScriptedLLMClient([Reply('{"expression":"25% of 80"}')])
    skill = registered(client, spy)
    source = "از ۸۰ کتاب، ۲۵ درصد فارسی است. چند کتاب فارسی داریم؟"
    assert asyncio.run(skill.execute({"expression": source})) == "20"
    spy.assert_called_once()


@pytest.mark.parametrize(
    "source", ["1/0", "abs(-1)", "2^999999", "x+4", "foo+3", "2%3", "a" * 513]
)
def test_no_model_fallback(source: str) -> None:
    skill = registered(ScriptedLLMClient([]), Mock(wraps=calculate))
    with pytest.raises(CalculationError):
        asyncio.run(skill.execute({"expression": source}))


@pytest.mark.parametrize("expression", ["12", "12+0", "abs(96)/8", "96/8;bad", None])
def test_reject_unsafe_or_solved_extraction(expression: str | None) -> None:
    client = ScriptedLLMClient([Reply(json.dumps({"expression": expression}))])
    skill = registered(client, Mock(wraps=calculate))
    with pytest.raises(CalculationError):
        asyncio.run(skill.execute({"expression": "Divide 96 by 8"}))


def test_reject_answer_field() -> None:
    spy = Mock(wraps=calculate)
    client = ScriptedLLMClient([Reply('{"expression":"3+4","answer":7}')])
    with pytest.raises(GenerationError):
        asyncio.run(registered(client, spy).execute({"expression": "Add 3 and 4"}))
    spy.assert_not_called()


@pytest.mark.parametrize(
    "expression", ["12 - 500% of 12", "500 - 12% of -500", "440", "500 * 0.88"]
)
def test_discount_rejects_changed_operands(expression: str) -> None:
    client = ScriptedLLMClient([Reply(json.dumps({"expression": expression}))])
    spy = Mock(wraps=calculate)
    with pytest.raises(CalculationError):
        asyncio.run(
            registered(client, spy).execute(
                {"expression": "Apply a 12% discount to $500"}
            )
        )
    spy.assert_not_called()
