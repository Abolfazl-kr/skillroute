"""Exercise a production wheel or container with isolated Python and no models."""

import json
import os
import sys
from collections.abc import Sequence
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import onnxruntime as ort  # type: ignore[import-untyped]
from typer.testing import CliRunner

import skillroute
from skillroute.cli import app
from skillroute.fake import Reply, ScriptedLLMClient
from skillroute.registry import packaged_manifests
from skillroute.retrieval import SemanticIndex
from skillroute.settings import Settings
from skillroute.text_skills import request_registry


class FakeEncoder:
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]


def main() -> None:
    assert os.geteuid() != 0
    assert Path(skillroute.__file__).resolve().is_relative_to(Path(sys.prefix))
    entries = distribution("skillroute").entry_points.select(
        group="console_scripts", name="agent"
    )
    (entry,) = entries
    assert entry.load() is app
    assert find_spec("pytest") is None
    assert "CPUExecutionProvider" in ort.get_available_providers()
    assert not any(key.endswith(("_API_KEY", "_TOKEN")) for key in os.environ)
    assert not list(Path.cwd().glob(".env*"))
    settings = Settings(retrieval_top_k=4, router_skill_token_budget=1000)
    assert settings.openrouter_api_key is None
    with NamedTemporaryFile(dir=settings.embedding_cache_dir) as probe:
        probe.write(b"ok")
    manifests = packaged_manifests()
    assert {item.routing.id for item in manifests} == {
        "calculator",
        "summarizer",
        "translator",
        "general_chat",
    }
    index = SemanticIndex(manifests, FakeEncoder(), settings)
    plan = {
        "status": "ready",
        "steps": [
            {
                "id": "summary",
                "skill": "summarizer",
                "arguments": {},
                "source": {"kind": "literal", "text": "باد وزید."},
            }
        ],
    }
    client = ScriptedLLMClient([Reply(json.dumps(plan)), Reply("باد آمد.")])
    registry = request_registry(client, "")
    assert len(registry) == 4
    for name in ("summarizer", "translator", "general_chat"):
        assert registry[name].execution_prompt
    runner = CliRunner()
    with (
        patch("skillroute.cli.create_llm_client", return_value=client),
        patch.object(SemanticIndex, "local", return_value=index),
    ):
        result = runner.invoke(
            app, ["chat", "--trace", "--json"], input="خلاصه کن: باد وزید."
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["output"] == "باد آمد."
        assert data["trace"]["attempts"] == 2
        assert data["trace"]["steps"] == [
            {"id": "summary", "skill": "summarizer", "depends_on": None}
        ]
        assert runner.invoke(app, ["chat"], input=" ").exit_code == 2
    print(
        f"Installed package OK, uid={os.geteuid()}, cache writable, offline CLI passed."
    )


if __name__ == "__main__":
    main()
