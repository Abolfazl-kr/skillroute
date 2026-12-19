import asyncio
from decimal import localcontext

import pytest

from skillroute.arithmetic import CalculationError, calculate
from skillroute.calculator import Calculator
from skillroute.contracts import CalculatorInput
from skillroute.fake import ScriptedLLMClient


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("۱۵ درصد از ۲۴۰", "36"),
        ("١٢٫٥٪ از ٨٠", "10"),
        ("15% of 240", "36"),
        ("-5 percent of 1,200", "-60"),
        ("۱٬۲۳۴٫۵ × ۲", "2469"),
        ("٢،٠٠٠ ÷ ٤", "500"),
        ("−۲٫۵ + ۰٫۵", "-2"),
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("-2^2", "-4"),
        ("(-2)**2", "4"),
        ("2^3^2", "512"),
        ("2^-3", "0.125"),
        ("10 - 2 - 3", "5"),
        ("12 / 3 / 2", "2"),
        ("1 - -2", "3"),
        ("-0.00", "0"),
        ("0.1 + 0.2", "0.3"),
        (".5 + .25", "0.75"),
        ("1.20 x 10", "12"),
        ("۲x۳", "6"),
        ("10^30", "1" + "0" * 30),
        ("(" * 16 + "7" + ")" * 16, "7"),
        ("1+" * 64 + "1", "65"),
    ],
)
def test_arithmetic(expression: str, expected: str) -> None:
    with localcontext() as context:
        context.prec = 2
        assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "",
        " ",
        "name",
        "abs(-3)",
        "sum(1,2)",
        "__import__('os')",
        "1;2",
        "1=1",
        "[1]",
        "1//2",
        "1+",
        "()",
        "2(3)",
        "2 3",
        "1.2.3",
        "1,23",
        "۱٬۲",
        "1e10",
        "NaN",
        "Infinity",
        "0x10",
        "2***3",
        "2)",
        "(3",
        "1/0",
        "1/(2-2)",
        "0^-1",
        "0^0",
        "2^0.5",
        "2^999999999",
        "2^2^32",
        "10^31",
        "10^-31",
        "1" * 33,
        " " * 512 + "1",
        "(" * 17 + "1" + ")" * 17,
        "1+" * 65 + "1",
        "-" * 65 + "1",
        "50%",
        "20%3",
        "100 + 10%",
        "10 percent 40",
    ],
)
def test_rejected(expression: str) -> None:
    with pytest.raises(CalculationError):
        calculate(expression)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("500 - 12% of 500", "440"),
        ("Calculate -2.5 * 4.", "-10"),
        ("١٥٪ از ٢٤٠؟", "36"),
        ("Calculate 15% of 240.", "36"),
        ("۲٫۵ میلیارد - ۳ میلیون + ۷ هزار", "2497007000"),
        ("1 billion - 2 million + 3 thousand", "998003000"),
        ("Calculate (1,200 + 50) / 5.", "250"),
    ],
)
def test_direct_calculator_without_generation(source: str, expected: str) -> None:
    handler = Calculator(ScriptedLLMClient([]))
    assert asyncio.run(handler(CalculatorInput(expression=source), None)) == expected
