"""Environment configuration for model access."""

from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

type RetrievalMode = Literal["semantic", "hybrid"]

LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "host.docker.internal"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
        frozen=True,
    )

    llm_provider: Literal["openrouter", "ollama"] = "ollama"
    ollama_think: bool | None = None
    llm_model: str | None = "qwen4:latest"
    llm_base_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")
    openrouter_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    llm_timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=2, ge=0, le=3)

    retrieval_mode: RetrievalMode = "semantic"
    retrieval_top_k: int = Field(default=3, gt=0)
    router_skill_token_budget: int = Field(default=600, gt=0)
    embedding_cache_dir: Path = Path("~/.cache/skillroute/multilingual-e5-small")

    reference_input_usd_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    reference_output_usd_per_million: Decimal | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    reference_rate_source: str | None = None

    @field_validator(
        "reference_input_usd_per_million",
        "reference_output_usd_per_million",
        "reference_rate_source",
        mode="before",
    )
    @classmethod
    def optional_reference(cls, value: object) -> object:
        return (value.strip() or None) if isinstance(value, str) else value

    @field_validator("llm_model")
    @classmethod
    def validate_model(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if any(char.isspace() for char in value):
            raise ValueError("LLM_MODEL must be a model ID without whitespace")
        return value

    @field_validator("llm_base_url")
    @classmethod
    def validate_url(cls, value: HttpUrl) -> HttpUrl:
        if value.scheme == "http" and value.host not in LOCAL_HOSTS:
            raise ValueError("HTTP requires a loopback host or host.docker.internal")
        if any((value.username, value.password, value.query, value.fragment)):
            raise ValueError("Use an endpoint without credentials, query or fragment")
        return value
