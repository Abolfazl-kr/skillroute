"""Validated skill arguments after resolving the step's input source."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

# Check for meaningful input without stripping the original source.
NonBlank = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class SkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SummarizerInput(SkillInput):
    text: NonBlank


class TranslatorInput(SkillInput):
    text: NonBlank
    target_language: NonBlank


class CalculatorInput(SkillInput):
    expression: NonBlank


class GeneralChatInput(SkillInput):
    message: NonBlank
