"""Bounded Decimal calculator. Only the arithmetic grammar below is accepted."""

import re
from decimal import Context, Decimal, DecimalException, localcontext

MAX_LENGTH = 512
MAX_DEPTH = 16
MAX_OPERATIONS = 64
MAX_POWER = 32
MAX_VALUE = Decimal("1e30")
MIN_VALUE = Decimal("1e-30")

_SYMBOLS = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬،٪−–×✕÷＋－＊／",
    "01234567890123456789.,,%--**/+-*/",
)
NUMBER = r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
PERCENT_OF = re.compile(
    rf"([+-]?{NUMBER})\s*(?:%|percent|درصد)\s*(?:of|از)\s*([+-]?{NUMBER})",
    re.IGNORECASE,
)
_TOKEN = re.compile(rf"{NUMBER}|\*\*|[()+*/^-]|\s+")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4, "**": 4}


class CalculationError(ValueError):
    """Invalid or out-of-range arithmetic."""

    def __init__(self, message: str, code: str = "unsupported_expression") -> None:
        super().__init__(message)
        self.code = code


def normalize_symbols(source: str) -> str:
    if len(source) > MAX_LENGTH:
        raise CalculationError("Expression is too long", "safety_limit")
    text = source.translate(_SYMBOLS).strip()
    if re.search(r"\b0[xX]", text):
        raise CalculationError("Hexadecimal literals are unsupported")
    return re.sub(r"(?<=[0-9)])\s*[xX]\s*(?=[0-9(])", "*", text)


def normalize_math(source: str) -> str:
    text = normalize_symbols(source)
    percent = PERCENT_OF.fullmatch(text)
    if percent:
        rate, base = percent.groups()
        return f"({rate}/100)*{base}"
    return text


def _tokens(text: str) -> list[str]:
    tokens = []
    position = operations = depth = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match:
            raise CalculationError("Unsupported arithmetic syntax")
        position = match.end()
        token = match.group()
        if token.isspace():
            continue
        if token in _PRECEDENCE:
            operations += 1
        elif token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif len(token.replace(",", "").replace(".", "")) > 32:
            raise CalculationError("Too many digits", "safety_limit")
        if not 0 <= depth <= MAX_DEPTH or operations > MAX_OPERATIONS:
            raise CalculationError(
                "Invalid nesting or operation limit exceeded", "safety_limit"
            )
        tokens.append(token)
    if depth or not tokens:
        raise CalculationError("Incomplete expression")
    return tokens


def _bounded(value: Decimal) -> Decimal:
    if value and not MIN_VALUE <= abs(value) <= MAX_VALUE:
        raise CalculationError("Magnitude limit exceeded", "safety_limit")
    return value


def _apply(left: Decimal, operator: str, right: Decimal) -> Decimal:
    match operator:
        case "+":
            return left + right
        case "-":
            return left - right
        case "*":
            return left * right
        case "/":
            if not right:
                raise CalculationError("Division by zero", "division_by_zero")
            return left / right
        case "^" | "**":
            if abs(right) > MAX_POWER or right != right.to_integral_value():
                raise CalculationError(
                    "Expected a bounded integer exponent", "safety_limit"
                )
            if not left and right <= 0:
                raise CalculationError("Undefined power of zero", "evaluation_failed")
            return left ** int(right)
        case _:
            raise CalculationError("Unknown operator")


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> str:
        return self.tokens[self.position] if self.position < len(self.tokens) else ""

    def expression(self, minimum: int = 1) -> Decimal:
        token = self.peek()
        self.position += 1
        if token == "(":
            left = self.expression()
            if self.peek() != ")":
                raise CalculationError("Expected closing parenthesis")
            self.position += 1
        elif token in ("+", "-"):
            left = self.expression(3)
            if token == "-":
                left = -left
        elif token and token[0] in "0123456789.":
            left = _bounded(Decimal(token.replace(",", "")))
        else:
            raise CalculationError("Expected a number")

        while (priority := _PRECEDENCE.get(self.peek(), 0)) >= minimum:
            operator = self.peek()
            self.position += 1
            # Exponentiation associates right and binds tighter than unary signs.
            right = self.expression(
                priority if operator in ("^", "**") else priority + 1
            )
            left = _bounded(_apply(left, operator, right))
        return left


def calculate(expression: str) -> str:
    """Return a plain decimal string without a model formatting pass."""
    parser = _Parser(_tokens(normalize_math(expression)))
    try:
        with localcontext(Context(prec=50)):
            result = parser.expression()
    except DecimalException:
        raise CalculationError(
            "Invalid decimal operation", "evaluation_failed"
        ) from None
    if parser.peek():
        raise CalculationError("Unexpected trailing input")
    if not result:
        return "0"
    text = format(result, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text
