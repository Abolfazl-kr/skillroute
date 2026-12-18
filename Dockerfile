FROM python:3.12-slim AS build
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
RUN python -m pip install --no-cache-dir uv==0.9.9
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-editable --no-install-project
COPY src/skillroute/ ./src/skillroute/
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim AS runtime
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EMBEDDING_CACHE_DIR=/home/agent/cache/multilingual-e5-small
RUN groupadd --gid 10001 agent \
    && useradd --uid 10001 --gid agent --create-home agent \
    && install -d -o agent -g agent /home/agent/cache "$EMBEDDING_CACHE_DIR"
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
USER 10001:10001
ENTRYPOINT ["agent"]
