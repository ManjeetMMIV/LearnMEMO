# Deploying MemLayer (LearnMEMO)

MemLayer deploys as two HTTP-coupled container services:

| Service | Dockerfile | Port | Persistent Storage | Purpose |
|---|---|---|---|---|
| **API** (`memlayer.api:app`) | [Dockerfile](../Dockerfile) | `8000` (or `$PORT`) | Mount disk at `/data` | FastAPI + SQLite (`memlayer.db`) + LLM disk cache + in-memory `NumpyIndex` |
| **UI** (`ui/app.py`) | [Dockerfile.ui](../Dockerfile.ui) | `8501` (or `$PORT`) | None (reads committed `reports/`) | Streamlit Chat, Memory Inspector & Benchmark viewer |

> **Important SQLite constraint:** Because MemLayer stores state in a single SQLite file (`memlayer.db`) and maintains an in-memory per-user vector index (`NumpyIndex`), always run **1 replica** of the API container with a **persistent disk mounted at `/data`** (`DB_PATH=/data/memlayer.db`, `CACHE_DIR=/data/.cache`).

---

## Shared Production Environment Variables

### API Service
- `OPENAI_API_KEY`: your OpenAI or OpenRouter key (required)
- `OPENAI_BASE_URL`: optional OpenAI-compatible base URL (for OpenRouter, set `https://openrouter.ai/api/v1`)
- `OPENAI_CHAT_MODEL`: `gpt-4o-mini` (or on OpenRouter: `openai/gpt-4o-mini`, `google/gemini-2.0-flash-001`, or a `:free` model)
- `OPENAI_EMBED_MODEL`: `text-embedding-3-small` (or on OpenRouter: `openai/text-embedding-3-small`)
- `OPENAI_EMBED_API_KEY` / `OPENAI_EMBED_BASE_URL`: optional separate credentials if you want to mix chat and embedding providers
- `EMBED_DIM`: `1536`
- `DB_PATH`: `/data/memlayer.db`
- `CACHE_DIR`: `/data/.cache`
- `AUTO_SEED_DEMO`: `true` (ingests `demo_story` in the background on startup only when the database has no users yet)
- `AUTO_SEED_USER`: `demo_story`
- `MEMLAYER_API_KEY`: optional strong secret protecting all `/users/*` endpoints via `X-API-Key` or `Authorization: Bearer ...` (`/health`, `/docs`, `/redoc`, `/openapi.json` remain accessible)
- `CORS_ORIGINS`: optional comma-separated origins (leave empty when only the server-side Streamlit UI calls the API)

### UI Service
- `MEMLAYER_API_URL`: URL of the API service (e.g., internal service host or `https://...`)
- `MEMLAYER_API_KEY`: same secret configured on the API service (kept server-side in Streamlit and scoped only to `MEMLAYER_API_URL`)
- `MEMLAYER_DEFAULT_USER`: `demo_story`
- `MEMLAYER_LOCK_API_URL`: `true` (hides the editable backend URL box in public demos)

---

## 1. Local Docker Compose (Test Both Containers Together)

```bash
cp .env.example .env   # add OPENAI_API_KEY (and optionally MEMLAYER_API_KEY)
docker compose up --build
```

- UI: `http://localhost:8501` (`demo_story` seeds automatically on first empty boot)
- API Docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

---

## 0. Quickest: free single-container demo on Render (`render.yaml`)

[render.yaml](../render.yaml) deploys one **free** web service from
[deploy/demo/Dockerfile](../deploy/demo/Dockerfile): the API runs inside the container and the
Streamlit UI is public. Chat runs on Groq's free tier (`openai/gpt-oss-120b`, falling back to
`qwen/qwen3.8-27b` and `openai/gpt-oss-20b` when a model is rate-limited); embeddings run on
OpenRouter (`nvidia/nemotron-3.5-embed-8b:free`), since Groq has no embedding models.

1. Render dashboard → **New** → **Blueprint** → pick this GitHub repo.
2. When asked, paste your **Groq** key into `OPENAI_API_KEY` and your **OpenRouter** key into
   `OPENAI_EMBED_API_KEY`, then **Apply**.
3. Open the `memlayer-demo` URL once the build finishes (first build takes a few minutes).

Free services sleep after ~15 minutes idle (first request then takes ~1 minute) and have no
persistent disk, so memories reset on each restart and `demo_story` is re-seeded. The same image
also runs on Hugging Face Spaces via [scripts/deploy_hf.py](../scripts/deploy_hf.py).

## 2. Deploy on Render, paid two-service setup (`render.starter.yaml`)

[render.starter.yaml](../render.starter.yaml) configures both services together (in the Render
dashboard choose **New → Blueprint** and set the blueprint path to `render.starter.yaml`):
- `memlayer-api` (`starter` plan required for the 1 GB `/data` persistent disk, `healthCheckPath: /health`, auto-generated `MEMLAYER_API_KEY`, `AUTO_SEED_DEMO=true`)
- `memlayer-ui` automatically wired to `memlayer-api`'s private `hostport` and shared `MEMLAYER_API_KEY`

**Steps:**
1. Push your repo to GitHub.
2. In the Render Dashboard, choose **New + -> Blueprint** and select your `LearnMEMO` repository.
3. Render prompts for `OPENAI_API_KEY` (`sync: false`). Paste your key and click **Apply**.
4. Wait ~1–2 minutes for both services to pass `/health` and `/_stcore/health`, then open the `memlayer-ui` URL.

*(Note: If you want `memlayer-ui` on Render's free tier, change its `plan: starter` to `plan: free` in `render.starter.yaml`; the API service must stay on `starter` to retain `/data` across deploys.)*

---

## 3. Deploy on Railway (`railway.toml` + `railway.ui.toml`)

1. Create a new Railway project from your GitHub repo -> Railway detects [railway.toml](../railway.toml) (`Dockerfile`, `/health`, `numReplicas = 1`) for the **API** service.
2. In the API service settings:
   - Attach a **Volume** mounted at `/data`.
   - Set env vars: `OPENAI_API_KEY`, `OPENAI_CHAT_MODEL=gpt-4o-mini`, `OPENAI_EMBED_MODEL=text-embedding-3-small`, `EMBED_DIM=1536`, `DB_PATH=/data/memlayer.db`, `CACHE_DIR=/data/.cache`, `AUTO_SEED_DEMO=true`, `AUTO_SEED_USER=demo_story`, and `MEMLAYER_API_KEY`.
3. Add a **second service** in the same Railway project pointing to the same repo, and set its **Config-as-Code path** to `/railway.ui.toml` (uses [Dockerfile.ui](../Dockerfile.ui)).
4. In the UI service env vars, set:
   - `MEMLAYER_API_URL=http://${{memlayer-api.RAILWAY_PRIVATE_DOMAIN}}:${{memlayer-api.PORT}}` (replace `memlayer-api` with your API service name; or use its public `https://...` URL)
   - `MEMLAYER_API_KEY=${{memlayer-api.MEMLAYER_API_KEY}}`
   - `MEMLAYER_DEFAULT_USER=demo_story`
   - `MEMLAYER_LOCK_API_URL=true`

---

## 4. Deploy on Fly.io (`fly.toml` + `fly.ui.toml`)

Fly uses two small apps: one for the API (with a single NVMe volume) and one for Streamlit.

```bash
# 1. API app (pick a unique app name when prompted)
fly launch --copy-config --no-deploy
fly volumes create memlayer_data --region iad --size 1
fly secrets set OPENAI_API_KEY="sk-..." MEMLAYER_API_KEY="$(openssl rand -hex 24)"
fly deploy --ha=false

# 2. UI app (uses fly.ui.toml; replace <api-app-name> with your API app name)
fly launch --config fly.ui.toml --copy-config --no-deploy
fly secrets set \
  MEMLAYER_API_URL="http://<api-app-name>.internal:8000" \
  MEMLAYER_API_KEY="<same-memlayer-api-key>"
fly deploy --config fly.ui.toml
```

*(Note: Keep `--ha=false` on the API app so only one Machine mounts `memlayer_data`. To scale the API to zero when idle instead of keeping 1 warm Machine, change `auto_stop_machines = "stop"` and `min_machines_running = 0` in [fly.toml](../fly.toml).)*

---

## Post-Deploy Verification

```bash
# 1. Public health check (no API key required)
curl -sS https://<your-api-url>/health

# 2. Verify auth protection when MEMLAYER_API_KEY is set (expect 401 without key, 200 with key)
curl -i https://<your-api-url>/users
curl -sS -H "X-API-Key: <your-memlayer-api-key>" https://<your-api-url>/users
```

Then open your deployed Streamlit URL, wait ~20 seconds on very first boot for `demo_story` background seeding to complete if `/users` was empty, and test **Chat**, **Inspector** (check Aarav's Mumbai → Pune history and Finlytics → Quantiva supersession), and **Benchmark**.
