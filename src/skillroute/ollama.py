"""Local, non-streaming Ollama chat adapter."""

import asyncio
import re
from collections.abc import Callable
from functools import partial
from time import perf_counter
from typing import Any

import httpx
from pydantic import BaseModel, HttpUrl, PydanticInvalidForJsonSchema

from skillroute.llm import Attempt, Result, Status, Usage, generate
from skillroute.settings import LOCAL_HOSTS


class OllamaError(Exception):
    """Sanitized configuration or discovery failure."""


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _usage(data: dict[str, Any]) -> Usage:
    inputs = _count(data.get("prompt_eval_count"))
    outputs = _count(data.get("eval_count"))
    total = inputs + outputs if inputs is not None and outputs is not None else None
    return Usage(inputs, outputs, total)


def _status(code: int, data: dict[str, Any], typed: bool) -> Status:
    error = str(data.get("error", "")).lower()
    if code == 404 or ("model" in error and "not found" in error):
        return "model_not_installed"
    if typed and any(
        word in error for word in ("schema", "format", "structured output")
    ):
        return "unsupported_schema"
    if code in (408, 429, 500, 502, 503, 504):
        return "server_error"
    if code != 200 or "error" in data:
        return "request_rejected"
    return "success"


class OllamaClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: HttpUrl,
        timeout: float,
        max_retries: int,
        transport: httpx.AsyncBaseTransport | None = None,
        think: bool | None = None,
    ) -> None:
        if base_url.host not in LOCAL_HOSTS or base_url.username or base_url.password:
            raise ValueError(
                "Ollama requires loopback or host.docker.internal without credentials"
            )
        if not re.fullmatch(r"[a-zA-Z0-9._:/-]+", model) or model.lower().endswith(
            (":cloud", "-cloud")
        ):
            raise ValueError("LLM_MODEL must be a local model name")
        if not 0 <= max_retries <= 3:
            raise ValueError("Expected 0 to 3 retries")
        self.think = think
        self.model = model
        self._url = str(base_url).rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._transport = transport

    async def _request(
        self, path: str, body: dict[str, Any] | None = None
    ) -> tuple[Status, dict[str, Any]]:
        try:
            async with (
                asyncio.timeout(self._timeout),
                httpx.AsyncClient(
                    transport=self._transport, timeout=self._timeout, trust_env=False
                ) as client,
            ):
                url = self._url + path
                response = (
                    await client.get(url)
                    if body is None
                    else await client.post(url, json=body)
                )
        except (httpx.TimeoutException, TimeoutError):
            return "timeout", {}
        except httpx.TransportError:
            return "connection_error", {}
        except httpx.HTTPError:
            return "error", {}
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        return _status(
            response.status_code, data, body is not None and "format" in body
        ), data

    async def model_digest(self) -> str:
        status, data = await self._request("/api/tags")
        if status != "success":
            raise OllamaError(f"Local model discovery failed ({status})")
        models = data.get("models")
        if not isinstance(models, list):
            raise OllamaError("Invalid local model list")
        for entry in models:
            if (
                not isinstance(entry, dict)
                or entry.get("name", entry.get("model")) != self.model
            ):
                continue
            if entry.get("remote_host") or entry.get("remote_model"):
                raise OllamaError("Remote models are disabled")
            digest = entry.get("digest")
            if isinstance(digest, str) and re.fullmatch(
                r"(sha256:)?[a-fA-F0-9]{64}", digest
            ):
                return digest
            raise OllamaError("Invalid local model digest")
        raise OllamaError("Exact model tag is not installed locally")

    async def _send(
        self, body: dict[str, Any], number: int
    ) -> tuple[Attempt, str | None]:
        start = perf_counter()
        status, data = await self._request("/api/chat", body)
        elapsed = (perf_counter() - start) * 1000
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if (
            not isinstance(content, str)
            or not content.strip()
            or data.get("done") is False
        ):
            content = None
        # Preserve provider identity for single-model evaluation checks.
        model = data.get("model", self.model)
        if not isinstance(model, str) or not re.fullmatch(r"[a-zA-Z0-9._:/-]+", model):
            model = "<invalid model>"
        return Attempt(number, model, status, elapsed, _usage(data)), content

    @property
    def inference_options(self) -> dict[str, int]:
        return {"temperature": 0, "seed": 0}

    async def _chat[T](
        self,
        prompt: str,
        parse: Callable[[str], T],
        schema: dict[str, Any] | None = None,
        *,
        system: str | None = None,
    ) -> Result[T]:
        messages: list[dict[str, str]] = []
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": messages,
            "options": self.inference_options,
        }
        if self.think is not None:
            body["think"] = self.think
        if schema is not None:
            body["format"] = schema
            prefix = f"{system}\n" if system else ""
            system = prefix + "Return only JSON matching the supplied schema."
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await generate(
            partial(self._send, body), parse, self._max_retries, backoff=0.1
        )

    async def text(self, prompt: str, *, system: str | None = None) -> Result[str]:
        return await self._chat(prompt, str, system=system)

    async def structured[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        validation_context: object = None,
    ) -> Result[T]:
        try:
            format_schema = schema.model_json_schema()
        except PydanticInvalidForJsonSchema:
            raise OllamaError("Unsupported output schema") from None
        return await self._chat(
            prompt,
            lambda raw: schema.model_validate_json(raw, context=validation_context),
            format_schema,
            system=system,
        )
