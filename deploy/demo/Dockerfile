# Single-container demo image (Render free tier, Hugging Face Spaces): FastAPI on internal :8000,
# Streamlit on $PORT (default 7860). Build from the repo root.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Hugging Face Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    DB_PATH=/tmp/memlayer/memlayer.db \
    CACHE_DIR=/tmp/memlayer/.cache \
    MEMLAYER_API_URL=http://127.0.0.1:8000 \
    MEMLAYER_DEFAULT_USER=demo_story \
    AUTO_SEED_DEMO=true \
    AUTO_SEED_USER=demo_story

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY memlayer ./memlayer
COPY bench ./bench
COPY scripts ./scripts
COPY ui ./ui
COPY reports ./reports
COPY .streamlit ./.streamlit
COPY deploy/demo/start.sh ./start.sh
RUN uv sync --frozen --no-dev --no-editable && chmod +x start.sh && chown -R user /app

USER user
EXPOSE 7860
CMD ["./start.sh"]
