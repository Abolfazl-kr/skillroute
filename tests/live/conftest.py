"""Bind only real provider and encoder instances in the live test tree."""

import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from skillroute.factory import create_llm_client
from skillroute.llm import Attempt
from skillroute.ollama import OllamaClient, OllamaError
from skillroute.retrieval import SemanticIndex
from skillroute.settings import Settings

from .support import Probe

_RUN = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
_DIGEST = pytest.StashKey[str]()
_RECORD = pytest.StashKey[Probe]()


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings()


@pytest.fixture
def probe(request: pytest.FixtureRequest, settings: Settings) -> Probe:
    category = request.node.path.stem.removeprefix("test_")
    record = Probe(settings, "model" if category == "model_capabilities" else category)
    request.node.stash[_RECORD] = record
    return record


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Any:
    result = yield
    if _RECORD in item.stash and (
        result.when == "call" or (result.when == "setup" and result.failed)
    ):
        p = item.stash[_RECORD]
        data = p.report()
        errors = [
            row["status"]
            for row in data["trace"]["rows"]
            if row["attempt"] and row["status"] != "success"
        ]
        failure = p.phase
        if errors and failure != "retrieval":
            failure = "validation" if errors[-1] == "invalid_output" else errors[-1]
        if result.failed and call.excinfo is not None:
            failure_site = call.excinfo.traceback[-1]
            data["failure_site"] = (
                f"{Path(str(failure_site.path)).name}:{failure_site.lineno + 1}"
            )
        data.update(
            case_id=item.nodeid,
            pytest_ms=result.duration * 1000,
            final_status=result.outcome,
            failure=failure if result.failed else None,
            run=_RUN,
        )
        directory = Path("test-results/live") / _RUN
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (re.sub(r"[^-\w.]+", "_", item.name) + ".json")
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n"
        )
        result.sections.append(("Live diagnostics", str(path)))
        print(f"Live diagnostics: {path}")
    return result


@pytest.fixture
def discovered(
    probe: Probe, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[OllamaClient, str]:
    client = create_llm_client(probe.settings)
    assert isinstance(client, OllamaClient)
    assert client.model == probe.settings.llm_model
    try:
        digest = asyncio.run(client.model_digest())
    except OllamaError as exc:
        pytest.fail(
            f"{exc}. Check LLM_BASE_URL and installed tag {client.model}.",
            pytrace=False,
        )
    probe.data.update(digest=digest, options=client.inference_options)
    expected = request.session.stash.setdefault(_DIGEST, digest)
    assert digest == expected, "Model digest changed during the live run"
    send = client._send

    async def observe(body: dict[str, Any], number: int) -> tuple[Attempt, str | None]:
        attempt, text = await send(body, number)
        probe.observe(body, attempt, text)
        assert attempt.model == client.model
        return attempt, text

    # Transparent instrumentation only. Every request goes to the real adapter.
    monkeypatch.setattr(client, "_send", observe)
    return client, digest


@pytest.fixture(scope="session")
def shared_index(settings: Settings) -> SemanticIndex:
    return SemanticIndex.local(settings)


@pytest.fixture
def index(probe: Probe, request: pytest.FixtureRequest) -> SemanticIndex:
    # Initialize after discovery so missing weights also produce a report.
    probe.phase = "retrieval"
    loaded = request.getfixturevalue("shared_index")
    assert isinstance(loaded, SemanticIndex)
    return loaded
