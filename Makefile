RUN := uv run --offline --locked
.PHONY: help test test-unit test-integration test-live test-all smoke lint typecheck check coverage

help:
	@echo "Offline: test test-unit test-integration lint typecheck check coverage"
	@echo "Requires local Ollama: test-live test-all smoke"

test:
	$(RUN) pytest -m "not live"

test-unit:
	$(RUN) pytest tests/unit

test-integration:
	$(RUN) pytest tests/integration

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
