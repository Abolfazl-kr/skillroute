import hashlib
import sys
from pathlib import Path

import httpx
import pytest

from skillroute.settings import Settings
from skillroute.setup_models import (
    ENCODER_ASSETS,
    VALIDATED_MODEL_DIGEST,
    EncoderAsset,
    SetupFailure,
    _ollama_inventory,
    _safe_cache_dir,
    main,
    prepare_encoder,
    verify_ollama,
)


def test_cache_directory_rejects_filesystem_root() -> None:
    with pytest.raises(SetupFailure, match="filesystem root"):
        _safe_cache_dir(Path("/"))
    with pytest.raises(SetupFailure, match="must not be empty"):
        _safe_cache_dir(Path(""))


def test_encoder_download_verifies_real_size_and_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b"verified encoder"
    asset = EncoderAsset(
        "tokenizer.json",
        "tokenizer.json",
        len(content),
        hashlib.sha256(content).hexdigest(),
    )
    monkeypatch.setattr("skillroute.setup_models.ENCODER_ASSETS", (asset,))
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=content)
    )
    with httpx.Client(transport=transport) as client:
        prepare_encoder(tmp_path, client)
    assert (tmp_path / asset.name).read_bytes() == content


def test_encoder_setup_reuses_verified_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = tuple(
        type(asset)(asset.name, asset.remote_path, len(asset.name), "unused")
        for asset in ENCODER_ASSETS
    )
    monkeypatch.setattr("skillroute.setup_models.ENCODER_ASSETS", assets)
    monkeypatch.setattr(
        "skillroute.setup_models._valid",
        lambda path, asset: (
            path.read_bytes() == asset.name.encode() if path.exists() else False
        ),
    )
    downloads: list[str] = []

    def download(client: httpx.Client, asset: EncoderAsset, destination: Path) -> None:
        del client
        name = asset.name
        downloads.append(name)
        destination.write_bytes(name.encode())

    monkeypatch.setattr("skillroute.setup_models._download", download)
    with httpx.Client() as client:
        prepare_encoder(tmp_path, client)
        prepare_encoder(tmp_path, client)
    assert downloads == [asset.name for asset in assets]


def test_failed_encoder_verification_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / ENCODER_ASSETS[0].name
    target.write_bytes(b"old")
    monkeypatch.setattr("skillroute.setup_models.ENCODER_ASSETS", (ENCODER_ASSETS[0],))
    monkeypatch.setattr(
        "skillroute.setup_models._download",
        lambda client, asset, destination: destination.write_bytes(b"invalid"),
    )
    with httpx.Client() as client, pytest.raises(SetupFailure, match="mismatch"):
        prepare_encoder(tmp_path, client)
    assert target.read_bytes() == b"old"


def test_encoder_download_http_error_is_sanitized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("skillroute.setup_models.ENCODER_ASSETS", (ENCODER_ASSETS[0],))
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    with (
        httpx.Client(transport=transport) as client,
        pytest.raises(SetupFailure, match="Could not download"),
    ):
        prepare_encoder(tmp_path, client)


def _ollama_transport(models: list[object]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "test"})
        return httpx.Response(200, json={"models": models})

    return httpx.MockTransport(handler)


def test_ollama_inventory_and_validated_digest() -> None:
    models: list[object] = [{"name": "qwen4:latest", "digest": VALIDATED_MODEL_DIGEST}]
    transport = _ollama_transport(models)
    with httpx.Client(base_url="http://127.0.0.1:11434", transport=transport) as client:
        assert _ollama_inventory(client) == models
    verify_ollama(Settings(), pull=False, transport=transport)


def test_ollama_rejects_missing_model_and_changed_digest() -> None:
    with pytest.raises(SetupFailure, match="not installed"):
        verify_ollama(Settings(), pull=False, transport=_ollama_transport([]))
    changed = _ollama_transport([{"name": "qwen4:latest", "digest": "f" * 64}])
    with pytest.raises(SetupFailure, match="does not match"):
        verify_ollama(Settings(), pull=False, transport=changed)


def test_ollama_inventory_rejects_invalid_payload() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"version": "test"}
            if request.url.path == "/api/version"
            else {"models": "invalid"},
        )
    )
    with (
        httpx.Client(base_url="http://127.0.0.1:11434", transport=transport) as client,
        pytest.raises(SetupFailure, match="invalid model inventory"),
    ):
        _ollama_inventory(client)


def test_main_runs_checks_without_implicit_pull(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(sys, "argv", ["skillroute.setup_models"])
    monkeypatch.setattr(
        "skillroute.setup_models.verify_ollama",
        lambda settings, *, pull: calls.append(pull),
    )
    monkeypatch.setattr(
        "skillroute.setup_models.prepare_encoder",
        lambda directory, client: None,
    )
    assert main() == 0
    assert calls == [False]


def test_main_reports_sanitized_setup_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(settings: Settings, *, pull: bool) -> None:
        raise SetupFailure("controlled failure")

    monkeypatch.setattr(sys, "argv", ["skillroute.setup_models", "--pull-llm"])
    monkeypatch.setattr("skillroute.setup_models.verify_ollama", fail)
    assert main() == 1
    assert "FAIL controlled failure" in capsys.readouterr().err
