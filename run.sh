#!/usr/bin/env bash
# One-command MemLayer demo: install, start the API, seed the demo user, start the UI.
# Usage: ./run.sh [--no-seed]   (env: API_PORT=8000 UI_PORT=8501 DEMO_USER=demo_story)
set -euo pipefail
cd "$(dirname "$0")"

API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-8501}"
DEMO_USER="${DEMO_USER:-demo_story}"
SEED=1
[ "${1:-}" = "--no-seed" ] && SEED=0

step() { printf '\033[36m==> %s\033[0m\n' "$1"; }

# 1. .env with a real API key
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Put your OpenAI key in OPENAI_API_KEY, then re-run."
  exit 1
fi
KEY="$(grep -E '^\s*OPENAI_API_KEY\s*=' .env | head -1 | cut -d= -f2- | tr -d '[:space:]"')"
if [ -z "$KEY" ] || [ "$KEY" = "your-openai-api-key-here" ]; then
  echo "OPENAI_API_KEY is not set in .env. Add your key, then re-run."
  exit 1
fi

# 2. Dependencies
if command -v uv >/dev/null 2>&1; then
  step "Installing dependencies (uv sync)"
  uv sync --quiet
else
  step "uv not found; using python -m venv + pip"
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/python -m pip install --quiet -e .
fi
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python.exe; fi

# 3. Ports
for p in "$API_PORT" "$UI_PORT"; do
  if "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$p)) else 1)"; then :; else
    echo "Port $p is already in use. Free it or set API_PORT/UI_PORT."
    exit 1
  fi
done

http_ok() {  # url -> exit 0 if it answers 200 (bypasses any system proxy)
  "$PY" -c "import sys,urllib.request as u; o=u.build_opener(u.ProxyHandler({})); sys.exit(0 if o.open(sys.argv[1], timeout=2).status == 200 else 1)" "$1" 2>/dev/null
}

wait_http() {  # url seconds pid -- the first start in a fresh env can take a minute
  local end=$((SECONDS + $2))
  while [ "$SECONDS" -lt "$end" ]; do
    kill -0 "$3" 2>/dev/null || { echo; return 1; }  # process died
    if http_ok "$1"; then echo; return 0; fi
    printf '.'
    sleep 1
  done
  echo
  return 1
}

export MEMLAYER_API_URL="http://127.0.0.1:${API_PORT}"
export MEMLAYER_DEFAULT_USER="$DEMO_USER"
API_PID=""
cleanup() { [ -n "$API_PID" ] && kill "$API_PID" 2>/dev/null || true; echo "Stopped."; }
trap cleanup EXIT INT TERM

# 4. API
step "Starting API on $MEMLAYER_API_URL"
"$PY" -m uvicorn memlayer.api:app --port "$API_PORT" >api.log 2>api.err.log &
API_PID=$!
wait_http "$MEMLAYER_API_URL/health" 180 "$API_PID" || { echo; tail -20 api.err.log; echo "API did not start; see api.err.log"; exit 1; }

# 5. Seed
if [ "$SEED" = 1 ]; then
  step "Seeding demo user '$DEMO_USER' through the real pipeline (cached after the first run)"
  "$PY" -m scripts.seed_demo --api-url "$MEMLAYER_API_URL" --user "$DEMO_USER"
fi

# 6. UI (foreground; Ctrl+C stops everything)
echo
echo "MemLayer demo: UI http://localhost:${UI_PORT} (user '$DEMO_USER' preselected),"
echo "API docs ${MEMLAYER_API_URL}/docs, walkthrough docs/DEMO_SCRIPT.md. Ctrl+C to stop."
"$PY" -m streamlit run ui/app.py --server.port "$UI_PORT" --browser.gatherUsageStats false
