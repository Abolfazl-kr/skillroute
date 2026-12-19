RUN := uv run --offline --locked
.PHONY: help setup setup-models check-prerequisites test test-unit test-integration test-model test-e2e test-live test-all smoke lint typecheck check coverage

help:
	@echo "Offline: test test-unit test-integration lint typecheck check coverage"
	@echo "Requires local Ollama: test-model test-e2e test-live test-all smoke"
	@echo "Fresh host: setup (dependencies, encoder, Ollama check) setup-models (also explicit LLM pull)"

check-prerequisites:
	@command -v git >/dev/null || { echo "Missing prerequisite: git" >&2; exit 1; }
	@command -v uv >/dev/null || { echo "Missing prerequisite: uv" >&2; exit 1; }
	@command -v ollama >/dev/null || { echo "Missing prerequisite: ollama" >&2; exit 1; }

setup: check-prerequisites
	uv sync --locked
	uv run --offline --locked python -m skillroute.setup_models

setup-models: check-prerequisites
	uv sync --locked
	uv run --offline --locked python -m skillroute.setup_models --pull-llm

test:
	$(RUN) pytest -m "not live"

test-unit:
	$(RUN) pytest tests/unit

test-integration:
	$(RUN) pytest tests/integration

test-model:
	$(RUN) pytest --live -m model -v

test-e2e:
	$(RUN) pytest --live -m e2e -v

test-live:
	$(RUN) pytest --live -m live -v

test-all:
	$(RUN) pytest --live

smoke:
	$(RUN) python -m skillroute.smoke --live

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

typecheck:
	$(RUN) mypy

check: lint typecheck test

coverage:
	$(RUN) pytest -m "not live" --cov=skillroute --cov-report=term-missing
