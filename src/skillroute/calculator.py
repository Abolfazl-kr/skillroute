"""Registry handler for direct arithmetic and structured expression extraction."""

import re
from collections import Counter
from collections.abc import Callable
from decimal import Decimal

from pydantic import Field

from skillroute.arithmetic import (
    MAX_LENGTH,
    NUMBER,
    CalculationError,
    calculate,
    normalize_math,
)
from skillroute.contracts import CalculatorInput, SkillInput
from skillroute.llm import LLMClient

_INSTRUCTIONS = (
    "Extract only the unevaluated arithmetic expression from the request. "
    "Never solve it or include an answer. Preserve the operands. "
    "Use decimal numbers, parentheses and + - * / ^. "
    "Represent a percentage of a quantity as 'rate% of base'. "
    "Return null for expression if ambiguous or unsupported. Request:\n"
)


class Extraction(SkillInput):
    expression: str | None = Field(max_length=MAX_LENGTH, strict=True)


def _math_part(source: str) -> str:
    if len(source) > MAX_LENGTH:
        raise CalculationError("Expression is too long")
    text = re.sub(r"^(?:what is|calculate|حاصل)\s+", "", source.strip(), flags=re.I)
    text = text.removesuffix("؟").removesuffix("?").rstrip()
    text = re.sub(r"\s+(?:چقدر است|چند است|را حساب کن)$", "", text)
    return normalize_math(text)


def _operands(text: str) -> Counter[Decimal]:
    return Counter(Decimal(n.replace(",", "")) for n in re.findall(NUMBER, text))


def _check_language(text: str) -> None:
    words = re.findall(r"[a-zA-Zآ-غف-ی]{2,}", text)
    if not re.fullmatch(r"[a-zA-Zآ-غف-ی0-9‌\s.,?؟]+", text) or not words:
        raise CalculationError("Unsupported arithmetic syntax")
    if len(words) == 1 and not re.fullmatch(
        r"plus|minus|times|over|منهای|بعلاوه|ضرب|تقسیم|در", words[0], re.I
    ):
        raise CalculationError("Unknown name or incomplete request")
    for number in re.findall(NUMBER, text):
        if len(number.replace(",", "").replace(".", "")) > 32:
            raise CalculationError("Too many digits")


def _validate_extraction(source: str, expression: str | None) -> str:
    if not expression:
        raise CalculationError("No unambiguous expression")
    normalized = normalize_math(expression)
    numbers = _operands(source)
    extracted = _operands(normalized)
    if extracted.total() < 2:
        raise CalculationError("Expected an unevaluated expression")
    if re.search(r"درصد|percent", source, re.I):
        if not re.search(r"درصد|percent|%", expression, re.I):
            raise CalculationError("Expected explicit percent-of syntax")
        numbers[Decimal(100)] += 1
    if numbers and numbers != extracted:
        raise CalculationError("Extracted operands do not match the request")
    return normalized


class Calculator:
    def __init__(
        self, client: LLMClient, *, tool: Callable[[str], str] = calculate
    ) -> None:
        self._client = client
        self._tool = tool

    async def __call__(self, arguments: SkillInput, prompt: str | None) -> str:
        if not isinstance(arguments, CalculatorInput):
            raise TypeError("Expected calculator arguments")
        source = arguments.expression
        expression = _math_part(source)
        if re.search(r"[a-zA-Zآ-ی]", expression):
            _check_language(expression)
            result = await self._client.structured(_INSTRUCTIONS + source, Extraction)
            expression = _validate_extraction(expression, result.value.expression)
        return self._tool(expression)
