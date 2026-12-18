# SkillRoute

SkillRoute is a planned Persian and English CLI for routing tasks. This increment
provides the Python package and development checks. See the [specification](docs/spec.md)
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
or environment file are required. The CLI and provider integration are pending.

## Offline checks

After syncing, run the following from the project root.

```sh
uv run --offline --locked pytest
uv run --offline --locked ruff check .
uv run --offline --locked ruff format --check .
uv run --offline --locked mypy
```

Build the installable wheel in `dist/` with `uv build --wheel`.
