#!/bin/sh
# Start the API in the background, wait for /health, then run Streamlit in the foreground.
set -e
mkdir -p "$(dirname "$DB_PATH")" "$CACHE_DIR"
uvicorn memlayer.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!
i=0
until python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; do
  i=$((i + 1))
  if [ "$i" -gt 120 ] || ! kill -0 "$API_PID" 2>/dev/null; then
    echo "API failed to start" >&2
    exit 1
  fi
  sleep 1
done
exec streamlit run ui/app.py --server.address 0.0.0.0 --server.port "${PORT:-7860}" \
  --server.headless true --browser.gatherUsageStats false
