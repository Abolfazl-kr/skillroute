"""Validated skill arguments after resolving the step's input source."""

from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, StringConstraints

# Check for meaningful input without stripping the original source.
NonBlank = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class SkillInput(BaseModel):
    source_field: ClassVar[str] = "text"
    model_config = ConfigDict(extra="forbid", frozen=True)


class ResponseInput(SkillInput):
    target_language: NonBlank | None = None
    length: NonBlank | None = None
    style: NonBlank | None = None


class SummarizerInput(ResponseInput):
    focus: NonBlank | None = None
    text: NonBlank


class TranslatorInput(SkillInput):
    text: NonBlank
    target_language: NonBlank
    style: NonBlank | None = None


class CalculatorInput(SkillInput):
    source_field = "expression"
    expression: NonBlank


class GeneralChatInput(ResponseInput):
    source_field = "message"
    message: NonBlank
