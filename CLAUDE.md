# CLAUDE.md — MemLayer (Agent Memory Layer)

## What we are building
A memory layer that any AI agent can plug into. It:
1. **Extracts** durable facts from conversation turns (LLM, structured output).
2. **Stores** them in SQLite with embeddings, timestamps and per-user namespaces.
3. **Recalls** the most relevant memories for a query (vector + recency + importance).
4. **Reconciles** conflicts: a new fact *supersedes* an old one. The old one is never silently kept active, and its history is preserved.
5. Ships with a **FastAPI API**, a **Streamlit demo chat + memory inspector** (view/edit/delete), and a **benchmark** (30 seeded conversations, recall questions, answer key, accuracy report).

Bonus: memory decay for trivia, per-user namespaces, JSON export/import.

 Prefer simple, working, tested code over clever code.

## Stack (do not change without asking)
- Python 3.11+, `uv` (or pip + venv) for dependencies
- OpenAI API (paid key) via the official `openai` SDK, for chat + embeddings
  - Model names come from `.env` only and are never hardcoded: `OPENAI_CHAT_MODEL`, `OPENAI_EMBED_MODEL`
- SQLite (stdlib `sqlite3`) is the source of truth; embeddings are stored as float32 BLOBs
- Vector search: numpy brute-force cosine behind a `VectorIndex` interface (FAISS optional later)
- FastAPI + Pydantic v2 for the API; Streamlit for the UI (it calls the API over HTTP)
- pytest for tests

## Repo layout
```
memlayer/            core package
  config.py          settings from .env (pydantic-settings)
  llm.py             OpenAI wrapper: chat_json(), embed(); retries; on-disk cache
  models.py          Pydantic models (Memory, MemoryEvent, Turn, ExtractedFact, ...)
  store.py           SQLite repository (all SQL lives here)
  vector.py          VectorIndex protocol + NumpyIndex
  extract.py         turns -> candidate facts
  reconcile.py       candidate facts -> ADD / UPDATE / SUPERSEDE / NOOP / DELETE
  recall.py          query -> ranked memories
  decay.py           trivia decay + archive
  agent.py           demo chat agent that uses the memory layer
  api.py             FastAPI app
  portability.py     export/import
ui/app.py            Streamlit: Chat tab + Inspector tab + Benchmark tab
bench/
  data/conversations/c01.json ... c30.json
  schema.json        JSON Schema for a benchmark conversation
  run.py             ingest -> ask -> grade -> write report
  grade.py           deterministic + LLM-judge grading
  baselines.py       no-memory, full-history, raw-turn RAG, no-supersession ablation
reports/             benchmark outputs (md + json + png)
tests/
PLAN.md              phase plan (read the current phase before starting)
PROGRESS.md          you update this at the end of every phase
```

## Core data model (keep these names)
- `memories`: id, user_id, subject, attribute, value, statement, category
  (`preference|biographical|relationship|plan|skill|trivia|other`), importance (0–1),
  confidence (0–1), embedding, status (`active|superseded|deleted|archived`),
  valid_from, valid_to, superseded_by, source_turn_id, created_at, updated_at,
  last_accessed_at, access_count
- `memory_events` (history): id, memory_id, user_id, event
  (`ADD|UPDATE|SUPERSEDE|DELETE|EDIT|ARCHIVE|RESTORE`), old_value, new_value, reason,
  actor (`llm|user|system`), created_at
- `turns`: id, user_id, session_id, role, content, created_at

## Hard rules
- Every query and every write is scoped by `user_id`. No cross-namespace reads, ever. Test this.
- Supersede, never overwrite: the old memory goes to `status=superseded` with `valid_to` and `superseded_by` set, and an event is logged.
- Every ingest function accepts an optional `timestamp` override so the benchmark can replay dated sessions.
- All LLM calls go through `llm.py`: temperature 0, JSON/structured output, retry with backoff, disk cache keyed by (model, prompt hash). The cache keeps benchmark runs cheap and repeatable.
- Prompts live in `memlayer/prompts/*.txt` or as module constants, never inline-scattered.
- No secrets in code or git. `.env` is in `.gitignore`; keep `.env.example` up to date.
- Original work only: don't copy code, text or branding from Mem0, Zep, Letta or Hindsight.
- Tests that hit OpenAI are marked `@pytest.mark.live` and skipped by default. Unit tests use a fake LLM.

## Commands
- Install: `uv sync` (or `pip install -e ".[dev]"`)
- API: `uvicorn memlayer.api:app --reload --port 8000`
- UI: `streamlit run ui/app.py`
- Tests: `pytest -q` (offline) · `pytest -q -m live` (uses API credits)
- Benchmark: `python -m bench.run --out reports/` (add `--limit 3` for a smoke run)

## Working style
- At the start of a phase, read PLAN.md for that phase and propose a short plan before coding.
- Keep phases small; run the tests before saying a phase is done.
- At the end of every phase: update PROGRESS.md (done / known issues / next), then suggest a git commit message.
