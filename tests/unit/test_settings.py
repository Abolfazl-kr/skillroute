from pathlib import Path

import pytest
from pydantic import ValidationError

from skillroute.factory import UnsupportedProviderError, create_llm_client
from skillroute.fake import ScriptedLLMClient
from skillroute.llm import LLMClient
from skillroute.settings import Settings


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)


def test_factory_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    secret = "synthetic-test-value"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    monkeypatch.setenv("LLM_MODEL", "test/model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/api")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "4.5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    settings = Settings()
    for output in (
        str(settings),
        repr(settings),
        settings.model_dump_json(),
        str(settings.model_dump()),
    ):
        assert secret not in output

    client = ScriptedLLMClient([])

    def build(config: Settings) -> LLMClient:
        assert config.openrouter_api_key is not None
        assert config.openrouter_api_key.get_secret_value() == secret
        assert config.llm_model == "test/model"
        assert str(config.llm_base_url) == "https://example.test/api"
        assert config.llm_timeout_seconds == 4.5
        assert config.llm_max_retries == 3
        return client

    assert create_llm_client(settings, openrouter=build) is client
    monkeypatch.setenv("LLM_MAX_RETRIES", "-1")
    with pytest.raises(ValidationError) as error:
        Settings()
    assert secret not in str(error.value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_PROVIDER", "unknown"),
        ("LLM_MODEL", "  "),
        ("LLM_BASE_URL", "invalid"),
        ("LLM_BASE_URL", "https://name:password@example.test"),
        ("LLM_BASE_URL", "http://example.test"),
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("LLM_TIMEOUT_SECONDS", "inf"),
        ("LLM_MAX_RETRIES", "-1"),
        ("LLM_MAX_RETRIES", "4"),
    ],
)
def test_invalid_settings(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_factory_refuses_incomplete_or_unsupported() -> None:
    def unexpected(settings: Settings) -> LLMClient:
        pytest.fail("unexpected provider construction")

    with pytest.raises(ValueError, match="LLM_MODEL"):
        create_llm_client(
            Settings(llm_provider="openrouter", llm_model=None), openrouter=unexpected
        )
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        create_llm_client(
            Settings(llm_provider="openrouter", llm_model="test/model"),
            openrouter=unexpected,
        )
    with pytest.raises(UnsupportedProviderError, match="Only local Ollama"):
        create_llm_client(Settings(llm_provider="openrouter"))


def test_example_is_safe_and_environment_overrides_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    example = Path(__file__).resolve().parents[2] / ".env.example"
    Path(".env").write_bytes(example.read_bytes())
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    settings = Settings()
    assert settings.llm_max_retries == 0
    assert settings.llm_model == "qwen4:latest"
    assert not settings.openrouter_api_key
