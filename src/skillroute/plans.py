"""Routing wire schema and local checks for a complete plan."""

from dataclasses import dataclass, field
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationInfo,
    WithJsonSchema,
    model_validator,
)

from skillroute.contracts import NonBlank, SkillInput
from skillroute.registry import input_contract

type ExecutionMode = Literal["single", "parallel", "sequential"]
# Keep non-whitespace validation local. Grammar engines vary in regex support.
Content = Annotated[NonBlank, WithJsonSchema({"type": "string", "minLength": 1})]
StepID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")]


@dataclass(frozen=True)
class RoutingScope:
    query: str = field(repr=False)
    candidates: frozenset[str]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, hide_input_in_errors=True
    )


class Excerpt(StrictModel):
    kind: Literal["literal"]
    text: Content


class PreviousResult(StrictModel):
    kind: Literal["step"]
    step_id: StepID


class Arguments(StrictModel):
    target_language: Content | None = None


class Step(StrictModel):
    id: StepID
    skill: Content
    arguments: Arguments
    source: Annotated[Excerpt | PreviousResult, Field(discriminator="kind")]

    def resolve(self, previous: str | None = None) -> SkillInput:
        contract = input_contract(self.skill)
        value = self.source.text if isinstance(self.source, Excerpt) else previous
        return contract.model_validate(
            {
                contract.source_field: value,
                **self.arguments.model_dump(exclude_none=True),
            }
        )


class Ready(StrictModel):
    status: Literal["ready"]
    return_both: bool = False
    return_last: bool = False
    steps: tuple[Step, ...] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def validate_plan(self, info: ValidationInfo) -> Self:
        if self.return_last and self.return_both:
            raise ValueError("Conflicting output preferences")
        scope: RoutingScope | None = info.context
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError("Duplicate step ID")
            if scope is not None and step.skill not in scope.candidates:
                raise ValueError("Skill outside candidate set")
            if isinstance(step.source, PreviousResult):
                if step.source.step_id not in seen:
                    raise ValueError("Expected a reference to an earlier step")
                contract = input_contract(step.skill)
                options = set(contract.model_fields) - {contract.source_field}
                if options != step.arguments.model_dump(exclude_none=True).keys():
                    raise ValueError("Invalid arguments for a dependent step")
            else:
                if scope is not None and step.source.text not in scope.query:
                    raise ValueError("Source must be a verbatim excerpt")
                step.resolve()
            seen.add(step.id)
        return self

    @property
    def mode(self) -> ExecutionMode:
        if len(self.steps) == 1:
            return "single"
        return (
            "sequential"
            if isinstance(self.steps[1].source, PreviousResult)
            else "parallel"
        )


class Clarification(StrictModel):
    status: Literal["clarification"]
    message: Content
    steps: tuple[()] = ()


class Unsupported(StrictModel):
    status: Literal["unsupported"]
    message: Content
    steps: tuple[()] = ()


type Decision = Annotated[
    Ready | Clarification | Unsupported, Field(discriminator="status")
]


class RoutingDecision(RootModel[Decision]):
    """Top-level JSON object discriminated by status."""
