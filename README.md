# SkillRoute

SkillRoute is a planned Persian and English CLI for routing tasks. The package includes
an async Ollama adapter and an offline scripted client. See the [specification](docs/spec.md)
for planned behavior and [AI usage](docs/ai-usage.md) for development disclosures.

## Quick start

Install uv 0.9.9 or later and run these commands from the project root.
uv can download Python 3.12 if needed. The first sync needs network access
unless the interpreter and locked packages are already cached.

```sh
uv sync --locked
uv run --offline --locked python -I -c "import skillroute; print(skillroute.__file__)"
```

The import should print the path to `skillroute/__init__.py`. No credentials
or environment file are required. The task routing CLI is pending.

## Local model access

`Settings` reads environment variables and an optional local `.env` file.
Environment variables take precedence. Update any older provider overrides
using [.env.example](.env.example). Ollama needs no API key.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | Only built-in provider. No automatic fallback. |
| `LLM_MODEL` | `qwen4:latest` | Exact tag of an already installed local model. |
| `LLM_BASE_URL` | `http://127.0.0.1:11434` | Loopback server root, without `/api`. |
| `LLM_TIMEOUT_SECONDS` | 120 | Positive finite timeout per request. |
| `LLM_MAX_RETRIES` | 2 | Additional chat attempts, from 0 to 3. |

Inject the factory's async client for both text and Pydantic output. The
adapter uses non-streaming `POST /api/chat` and validates structured replies
locally. Transient errors and malformed completions share one retry limit
with exponential backoff. Each attempt retains elapsed milliseconds and
available token counts. Local reported cost is unknown. Use
`ScriptedLLMClient` for offline tests.

### Optional live check

With a local Ollama server running and the exact local model already installed,
run this command from the project root after syncing dependencies.

```sh
uv run python -m skillroute.smoke --live
```

Without `--live` the command only displays help. The live check reads
`GET /api/tags`, prints the selected tag and digest, then tests a short
Persian text response and a schema-validated language code. It prints
attempt metadata without prompt or response content. Exit code 0 indicates
both checks passed. For a missing tag, check `LLM_MODEL` against the local
inventory. For connection failures, check the server and `LLM_BASE_URL`.
The client never pulls a model.

The default tag is a development setting. Availability, model eligibility
under the 35B total parameter limit and acceptance of local inference under
REQ-06 remain unverified. Cloud support is optional future work. Retrieval
embeddings will use a separate encoder.

## Offline checks

After syncing, run the following from the project root.

```sh
uv run --offline --locked pytest
uv run --offline --locked ruff check .
uv run --offline --locked ruff format --check .
uv run --offline --locked mypy
```

Build the installable wheel in `dist/` with `uv build --wheel`.
