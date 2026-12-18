import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from skillroute.contracts import (
    CalculatorInput,
    GeneralChatInput,
    SkillInput,
    SummarizerInput,
    TranslatorInput,
)
from skillroute.registry import Handler, Manifest, Skill, SkillRegistry, build_registry

IDS = {"summarizer", "translator", "calculator", "general_chat"}


async def echo(arguments: SkillInput, prompt: str | None) -> str:
    return arguments.model_dump_json()


@pytest.fixture
def handlers() -> dict[str, Handler]:
    return dict.fromkeys(IDS, echo)


@pytest.fixture
def registry(handlers: dict[str, Handler]) -> SkillRegistry:
    return build_registry(handlers)


def test_catalog(registry: SkillRegistry) -> None:
    assert set(registry) == IDS
    assert {key: skill.input_schema for key, skill in registry.items()} == {
        "summarizer": SummarizerInput,
        "translator": TranslatorInput,
        "calculator": CalculatorInput,
        "general_chat": GeneralChatInput,
    }
    for key, skill in registry.items():
        metadata = skill.manifest
        assert metadata.routing.id == key
        assert set(metadata.routing.model_dump()) == {"id", "en", "fa"}
        for language in (metadata.fa, metadata.en):
            for term in (*language.keywords, *language.examples):
                assert term in metadata.search_text()
        assert skill.handler is echo
    assert registry["calculator"].execution_prompt is None
    with pytest.raises(KeyError):
        registry["unknown"]


def test_duplicate_id(registry: SkillRegistry) -> None:
    with pytest.raises(ValueError, match="Duplicate skill ID"):
        SkillRegistry([*registry.values(), registry["translator"]])


@pytest.mark.parametrize(
    "section, field",
    [
        ("routing", "id"),
        ("routing", "en"),
        ("routing", "fa"),
        ("en", "keywords"),
        ("fa", "examples"),
    ],
)
def test_required_metadata(registry: SkillRegistry, section: str, field: str) -> None:
    data = registry["translator"].manifest.model_dump(mode="json")
    del data[section][field]
    with pytest.raises(ValidationError):
        Manifest.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("terms", [[], [" "], [None]])
def test_empty_search_terms(registry: SkillRegistry, terms: list[object]) -> None:
    data = registry["summarizer"].manifest.model_dump(mode="json")
    data["fa"]["keywords"] = terms
    with pytest.raises(ValidationError):
        Manifest.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("field", ["handler", "input_schema", "prompt_file"])
def test_manifest_cannot_select_code_or_paths(
    registry: SkillRegistry, field: str
) -> None:
    data = registry["general_chat"].manifest.model_dump(mode="json")
    data[field] = "outside.module"
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Manifest.model_validate_json(json.dumps(data))


def test_exact_bindings(handlers: dict[str, Handler]) -> None:
    with pytest.raises(ValueError, match="exactly"):
        build_registry({**handlers, "extra": echo})
    del handlers["calculator"]
    with pytest.raises(ValueError, match="exactly"):
        build_registry(handlers)


@pytest.mark.parametrize(
    "key, args",
    [
        ("translator", {"text": "source"}),
        ("translator", {"text": "source", "target_language": " "}),
        ("calculator", {"expression": 42}),
        ("summarizer", {"text": "\t "}),
        ("general_chat", {"message": "hello", "other": "bad"}),
    ],
)
def test_invalid_arguments(
    registry: SkillRegistry, key: str, args: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        asyncio.run(registry[key].execute(args))


def test_lazy_execution_prompt(
    handlers: dict[str, Handler], monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[str] = []
    original = Path.read_text

    def observe(path: Path, encoding: str | None = None) -> str:
        if path.suffix == ".txt":
            reads.append(path.name)
        return original(path, encoding=encoding)

    monkeypatch.setattr(Path, "read_text", observe)
    source = "  می‌روم\n ۱۲۳ "

    async def translate(args: SkillInput, prompt: str | None) -> str:
        assert isinstance(args, TranslatorInput)
        assert args.text == source
        assert prompt and "Translate" in prompt
        return args.target_language

    handlers["translator"] = translate
    registry = build_registry(handlers)
    for skill in registry.values():
        skill.manifest.search_text()
        skill.manifest.routing.model_dump_json()
        skill.input_schema.model_json_schema()
    selected = registry["translator"]
    with pytest.raises(ValidationError):
        asyncio.run(selected.execute({"text": source}))
    assert reads == []
    for _ in range(2):
        result = asyncio.run(
            selected.execute({"text": source, "target_language": "en"})
        )
        assert result == "en"
    assert reads == ["translator.txt"]


def test_extra_fixture_uses_same_discovery_and_dispatch(
    registry: SkillRegistry,
) -> None:
    class FixtureInput(SkillInput):
        sample: int

    async def fixture_handler(args: SkillInput, prompt: str | None) -> str:
        assert isinstance(args, FixtureInput)
        return str(args.sample)

    fixture = Manifest.model_validate_json(
        json.dumps(
            {
                "routing": {
                    "id": "fixture_only",
                    "en": "Echo a sample",
                    "fa": "بازتاب نمونه",
                },
                "en": {"keywords": ["echo"], "examples": ["Echo sample 9"]},
                "fa": {"keywords": ["نمونه"], "examples": ["نمونه ۹ را نشان بده"]},
            }
        )
    )
    extended = SkillRegistry(
        [*registry.values(), Skill(fixture, FixtureInput, fixture_handler)]
    )
    nodes = {key: skill.execute for key, skill in extended.items()}
    assert set(nodes) == IDS | {"fixture_only"}
    assert asyncio.run(nodes["fixture_only"]({"sample": 9})) == "9"
    assert set(registry) == IDS


def test_prompt_validation(registry: SkillRegistry, tmp_path: Path) -> None:
    manifest = registry["summarizer"].manifest
    resource = tmp_path / "prompt.txt"
    with pytest.raises(ValueError, match="Missing execution prompt"):
        Skill(manifest, SummarizerInput, echo, resource)
    resource.write_text("   ", encoding="utf-8")
    skill = Skill(manifest, SummarizerInput, echo, resource)
    with pytest.raises(ValueError, match="Empty execution prompt"):
        asyncio.run(skill.execute({"text": "source"}))
