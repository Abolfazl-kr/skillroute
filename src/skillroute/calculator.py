"""Registry handler for direct arithmetic and structured expression extraction."""

import re
from collections import Counter
from collections.abc import Callable
from decimal import Decimal, localcontext

from pydantic import Field

from skillroute.arithmetic import (
    MAX_LENGTH,
    NUMBER,
    PERCENT_OF,
    CalculationError,
    calculate,
    normalize_math,
    normalize_symbols,
)
from skillroute.contracts import CalculatorInput, SkillInput
from skillroute.llm import LLMClient

_INSTRUCTIONS = (
    "Extract only the unevaluated arithmetic expression from the request. "
    "Never solve it or include an answer. Preserve the operands. "
    "Use decimal numbers, parentheses and + - * / ^. "
    "Represent a percentage of a quantity as 'rate% of base'. "
    "For a final price after a discount or decrease use 'base - rate% of base'. "
    "For an increase use 'base + rate% of base'. Repeat the same numeric base. "
    "Omit currency units. "
    "Return null for expression if ambiguous or unsupported. Request:\n"
)


_SCALES = {
    "thousand": 3,
    "هزار": 3,
    "million": 6,
    "میلیون": 6,
    "billion": 9,
    "میلیارد": 9,
}
_MAGNITUDE = re.compile(rf"({NUMBER})\s*({'|'.join(_SCALES)})\b", re.I)
_CHANGE = re.compile(
    rf"([+-]?{NUMBER})\s*([+-])\s*({NUMBER})\s*%\s*of\s*([+-]?{NUMBER})", re.I
)


def _expand(match: re.Match[str]) -> str:
    number, unit = match.groups()
    digits = number.replace(",", "")
    if len(digits.replace(".", "")) > 32:
        raise CalculationError("Too many digits", "safety_limit")
    with localcontext() as ctx:
        ctx.prec = 32
        return format(Decimal(digits).scaleb(_SCALES[unit.lower()]), "f")


class Extraction(SkillInput):
    expression: str | None = Field(max_length=MAX_LENGTH, strict=True)


def _math_part(source: str) -> str:
    if len(source) > MAX_LENGTH:
        raise CalculationError("Expression is too long", "safety_limit")
    text = re.sub(r"^(?:what is|calculate|حاصل)\s+", "", source.strip(), flags=re.I)
    text = text.removesuffix("؟").removesuffix("?").removesuffix(".").rstrip()
    text = re.sub(r"\s+(?:چقدر است|چند است|را حساب کن)$", "", text)
    text = _MAGNITUDE.sub(_expand, normalize_symbols(text))
    if change := _CHANGE.fullmatch(text):
        return _change_expression(change)
    return normalize_math(text)


def _change_expression(change: re.Match[str]) -> str:
    base, sign, rate, repeated = change.groups()
    if Decimal(base.replace(",", "")) != Decimal(repeated.replace(",", "")):
        raise CalculationError("Inconsistent base", "extraction_failed")
    return f"{base}{sign}({rate}/100)*{base}"


def _operands(text: str) -> Counter[Decimal]:
    return Counter(Decimal(n.replace(",", "")) for n in re.findall(NUMBER, text))


def _check_language(text: str) -> None:
    words = re.findall(r"[a-zA-Zآ-غف-ی]{2,}", text)
    if not re.fullmatch(r"[a-zA-Zآ-غف-ی0-9‌\s.,?؟%$€£+\-]+", text) or not words:
        raise CalculationError("Unsupported arithmetic syntax", "invalid_input")
    if len(words) == 1 and not re.fullmatch(
        r"plus|minus|times|over|discount|increase|reduce|decrease|تخفیف|افزایش|کاهش|منهای|بعلاوه|ضرب|تقسیم|در",
        words[0],
        re.I,
    ):
        raise CalculationError("Unknown name or incomplete request", "invalid_input")
    for number in re.findall(NUMBER, text):
        if len(number.replace(",", "").replace(".", "")) > 32:
            raise CalculationError("Too many digits", "safety_limit")


def _validate_extraction(source: str, expression: str | None) -> str:
    if not expression:
        raise CalculationError("No unambiguous expression", "extraction_failed")
    normalized = normalize_symbols(expression)
    numbers = _operands(source)
    extracted = _operands(normalized)
    if extracted.total() < 2:
        raise CalculationError(
            "Expected an unevaluated expression", "extraction_failed"
        )
    if re.search(r"درصد|percent|%", source, re.I):
        if change := _CHANGE.fullmatch(normalized):
            normalized = _change_expression(change)
            extracted = _operands(change[1]) + _operands(change[3])
            rate = change[3]
        elif percent := PERCENT_OF.fullmatch(normalized):
            rate = percent[1]
            normalized = normalize_math(normalized)
        else:
            raise CalculationError("Expected percent syntax", "extraction_failed")
        stated = re.search(rf"({NUMBER})\s*(?:درصد|percent|%)", source, re.I)
        if stated and _operands(stated[1]) != _operands(rate):
            raise CalculationError("Inconsistent rate", "extraction_failed")
    if numbers and numbers != extracted:
        raise CalculationError(
            "Extracted operands do not match the request", "extraction_failed"
        )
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
            result = await self._client.structured(
                _INSTRUCTIONS + expression, Extraction
            )
            expression = _validate_extraction(expression, result.value.expression)
        return self._tool(expression)
