FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8000 \
    DB_PATH=/data/memlayer.db \
    CACHE_DIR=/data/.cache

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY memlayer ./memlayer
COPY bench ./bench
COPY scripts ./scripts
RUN uv sync --frozen --no-dev --no-editable && mkdir -p /data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=3)"]

CMD ["sh", "-c", "mkdir -p \"$(dirname \"$DB_PATH\")\" \"$CACHE_DIR\" && exec uvicorn memlayer.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
