#!/usr/bin/env bash
# Build from the project root, then install and run outside the checkout.
set -euo pipefail
work=$(mktemp -d /tmp/skillroute-wheel.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
uv build --wheel --out-dir "$work/dist"
UV_PROJECT_ENVIRONMENT="$work/venv" uv sync --locked --no-dev --no-install-project --python 3.12
cp tests/installed_smoke.py "$work/"
cd "$work"
uv pip install --offline --python venv/bin/python --no-deps dist/skillroute-*.whl
mkdir cache
clean=(env -i "PATH=$work/venv/bin:/usr/bin:/bin" "HOME=$work" "EMBEDDING_CACHE_DIR=$work/cache")
"${clean[@]}" agent --help
"${clean[@]}" agent chat --help
"${clean[@]}" python -I installed_smoke.py
