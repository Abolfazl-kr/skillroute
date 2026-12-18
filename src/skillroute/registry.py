"""Trusted skill bindings and packaged, data-only routing metadata."""

from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from skillroute.contracts import (
    CalculatorInput,
    GeneralChatInput,
    NonBlank,
    SkillInput,
    SummarizerInput,
    TranslatorInput,
)

type Handler = Callable[[SkillInput, str | None], Awaitable[str]]
Terms = Annotated[tuple[NonBlank, ...], Field(min_length=1)]


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class RoutingDescription(Metadata):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    en: NonBlank = Field(max_length=160)
    fa: NonBlank = Field(max_length=160)


class SearchTerms(Metadata):
    keywords: Terms
    examples: Terms


class Manifest(Metadata):
    routing: RoutingDescription
    en: SearchTerms
    fa: SearchTerms

    def search_text(self) -> str:
        return "\n".join(
            (
                self.routing.en,
                *self.en.keywords,
                *self.en.examples,
                self.routing.fa,
                *self.fa.keywords,
                *self.fa.examples,
            )
        )


@dataclass(frozen=True)
class Skill:
    manifest: Manifest
    input_schema: type[SkillInput]
    handler: Handler
    prompt_file: Traversable | None = None

    def __post_init__(self) -> None:
        if not callable(self.handler):
            raise TypeError("A trusted handler is required")
        if not isinstance(self.input_schema, type) or not issubclass(
            self.input_schema, SkillInput
        ):
            raise TypeError("A skill input contract is required")
        if self.prompt_file is not None and not self.prompt_file.is_file():
            raise ValueError(f"Missing execution prompt for {self.manifest.routing.id}")

    @cached_property
    def execution_prompt(self) -> str | None:
        if self.prompt_file is None:
            return None
        text = self.prompt_file.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"Empty execution prompt for {self.manifest.routing.id}")
        return text

    async def execute(self, arguments: Mapping[str, object]) -> str:
        validated = self.input_schema.model_validate(arguments)
        return await self.handler(validated, self.execution_prompt)


class SkillRegistry(Mapping[str, Skill]):
    """Iterate the same bindings for discovery, graph construction and execution."""

    def __init__(self, skills: Iterable[Skill]) -> None:
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            key = skill.manifest.routing.id
            if key in self._skills:
                raise ValueError(f"Duplicate skill ID: {key}")
            self._skills[key] = skill

    def __getitem__(self, key: str) -> Skill:
        return self._skills[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._skills)

    def __len__(self) -> int:
        return len(self._skills)


# Resource names and Python contracts come exclusively from trusted code.
_CATALOG: dict[str, tuple[type[SkillInput], str | None]] = {
    "summarizer": (SummarizerInput, "summarizer.txt"),
    "translator": (TranslatorInput, "translator.txt"),
    "calculator": (CalculatorInput, None),
    "general_chat": (GeneralChatInput, "general_chat.txt"),
}


def input_contract(skill_id: str) -> type[SkillInput]:
    """Look up a trusted schema without loading prompts or binding handlers."""
    if skill_id not in _CATALOG:
        raise ValueError("Unregistered skill")
    return _CATALOG[skill_id][0]


def packaged_manifests() -> tuple[Manifest, ...]:
    """Read the catalog without binding any request or loading prompt content."""
    root = files("skillroute").joinpath("catalog")
    manifests = []
    for key in _CATALOG:
        resource = root.joinpath(f"{key}.json")
        manifest = Manifest.model_validate_json(resource.read_bytes())
        if manifest.routing.id != key:
            raise ValueError(f"Unexpected skill ID in {resource.name}")
        manifests.append(manifest)
    return tuple(manifests)


def build_registry(handlers: Mapping[str, Handler]) -> SkillRegistry:
    if handlers.keys() != _CATALOG.keys():
        raise ValueError("Provide exactly one handler for each packaged skill")
    root = files("skillroute").joinpath("catalog")
    skills = []
    for manifest in packaged_manifests():
        key = manifest.routing.id
        schema, prompt = _CATALOG[key]
        skills.append(
            Skill(
                manifest,
                schema,
                handlers[key],
                root.joinpath(prompt) if prompt else None,
            )
        )
    return SkillRegistry(skills)
