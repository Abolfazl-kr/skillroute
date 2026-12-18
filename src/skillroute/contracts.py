"""Validated skill arguments after resolving the step's input source."""

from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, StringConstraints

# Check for meaningful input without stripping the original source.
NonBlank = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class SkillInput(BaseModel):
    source_field: ClassVar[str] = "text"
    model_config = ConfigDict(extra="forbid", frozen=True)


class SummarizerInput(SkillInput):
    text: NonBlank


class TranslatorInput(SkillInput):
    text: NonBlank
    target_language: NonBlank


class CalculatorInput(SkillInput):
    source_field = "expression"
    expression: NonBlank


class GeneralChatInput(SkillInput):
    source_field = "message"
    message: NonBlank
