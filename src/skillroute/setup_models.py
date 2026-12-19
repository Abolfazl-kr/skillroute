"""Explicit, repeatable setup for local encoder files and Ollama models."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from skillroute.settings import Settings

ENCODER_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
ENCODER_BASE_URL = (
    f"https://huggingface.co/Xenova/multilingual-e5-small/resolve/{ENCODER_REVISION}"
)
VALIDATED_MODEL = "qwen4:latest"
VALIDATED_MODEL_DIGEST = (
    "2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd"
)


@dataclass(frozen=True)
class EncoderAsset:
    name: str
    remote_path: str
    size: int
    sha256: str


ENCODER_ASSETS = (
    EncoderAsset(
        "tokenizer.json",
        "tokenizer.json",
        17_082_730,
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
    EncoderAsset(
        "model_int8.onnx",
        "onnx/model_int8.onnx",
        118_054_593,
        "4d24e2bc01a447951524466ef533e52944bf48509e6552810bcee1a2711cb02c",
    ),
)


class SetupFailure(RuntimeError):
    """A sanitized setup error suitable for terminal output."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid(path: Path, asset: EncoderAsset) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == asset.size
        and _sha256(path) == asset.sha256
    )


def _safe_cache_dir(raw: Path) -> Path:
    expanded = raw.expanduser()
    if not str(expanded).strip() or expanded == Path("."):
        raise SetupFailure("EMBEDDING_CACHE_DIR must not be empty")
    resolved = expanded.resolve()
    if resolved == Path(resolved.anchor):
        raise SetupFailure("Refusing to use a filesystem root as the encoder cache")
    return resolved


def _download(client: httpx.Client, asset: EncoderAsset, destination: Path) -> None:
    url = f"{ENCODER_BASE_URL}/{asset.remote_path}"
    try:
        with client.stream("GET", url, follow_redirects=True) as response:
            response.raise_for_status()
            with destination.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
    except (httpx.HTTPError, OSError) as exc:
        raise SetupFailure(f"Could not download {asset.name}: {exc}") from exc


def prepare_encoder(directory: Path, client: httpx.Client) -> None:
    root = _safe_cache_dir(directory)
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SetupFailure(f"Cannot create encoder cache {root}: {exc}") from exc
    for asset in ENCODER_ASSETS:
        target = root / asset.name
        if _valid(target, asset):
            print(f"PASS encoder {asset.name} already verified")
            continue
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(
                dir=root, prefix=f".{asset.name}.", suffix=".part", delete=False
            ) as handle:
                temporary = Path(handle.name)
            print(
                f"Downloading {asset.name} from pinned revision {ENCODER_REVISION}..."
            )
            _download(client, asset, temporary)
            if not _valid(temporary, asset):
                raise SetupFailure(
                    f"Checksum or size mismatch for {asset.name}; "
                    "existing file was preserved"
                )
            os.replace(temporary, target)
            temporary = None
            print(f"PASS encoder {asset.name} downloaded and verified")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _ollama_inventory(client: httpx.Client) -> list[object]:
    try:
        version = client.get("/api/version")
        version.raise_for_status()
        version_payload = version.json()
        tags = client.get("/api/tags")
        tags.raise_for_status()
        payload = tags.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise SetupFailure(
            f"Cannot connect to the configured Ollama service: {exc}"
        ) from exc
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise SetupFailure("Ollama returned an invalid model inventory")
    version_name = (
        version_payload.get("version", "unknown")
        if isinstance(version_payload, dict)
        else "unknown"
    )
    print(f"PASS Ollama service reachable ({version_name})")
    return models


def verify_ollama(
    settings: Settings,
    *,
    pull: bool,
    transport: httpx.BaseTransport | None = None,
) -> None:
    if settings.llm_provider != "ollama" or not settings.llm_model:
        raise SetupFailure("Setup supports the implemented local Ollama provider only")
    if pull:
        try:
            subprocess.run(["ollama", "pull", settings.llm_model], check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SetupFailure(f"Ollama model pull failed: {exc}") from exc
    with httpx.Client(
        base_url=str(settings.llm_base_url),
        timeout=settings.llm_timeout_seconds,
        trust_env=False,
        transport=transport,
    ) as client:
        models = _ollama_inventory(client)
    entry = next(
        (
            item
            for item in models
            if isinstance(item, dict)
            and item.get("name", item.get("model")) == settings.llm_model
        ),
        None,
    )
    if entry is None:
        raise SetupFailure(
            f"Exact model tag {settings.llm_model!r} is not installed; "
            "run make setup-models"
        )
    digest = entry.get("digest")
    print(f"PASS Ollama model={settings.llm_model} digest={digest}")
    if settings.llm_model == VALIDATED_MODEL and digest != VALIDATED_MODEL_DIGEST:
        raise SetupFailure(
            "The mutable qwen4:latest tag does not match the digest used for "
            "reported results"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--pull-llm", action="store_true", help="explicitly run ollama pull"
    )
    arguments = parser.parse_args()
    try:
        settings = Settings()
        verify_ollama(settings, pull=arguments.pull_llm)
        with httpx.Client(timeout=120, trust_env=True) as client:
            prepare_encoder(settings.embedding_cache_dir, client)
    except (SetupFailure, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
