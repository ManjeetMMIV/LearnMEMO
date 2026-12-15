# LearnMEMO: MemLayer, a memory layer that learns

MemLayer is a long-term memory service that any AI agent can plug into. It pulls durable facts out of
conversations, stores them per user, recalls the relevant ones for each new message, and, most
importantly, **keeps them current**: when a user moves city, changes job or corrects a name, the old
fact is superseded (not silently kept, not overwritten), and its full history stays available.

It comes with a FastAPI service, a Streamlit chat + memory inspector, and a 30-conversation benchmark
that compares it against raw-turn RAG, full-history prompting, an ablation without supersession, and
no memory at all.

## Contents
- [The problem](#the-problem)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Data model](#data-model)
- [API](#api)
- [Benchmark results](#benchmark-results)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [What we'd do next](#what-wed-do-next)
- [Development](#development)

## The problem

Chat agents forget everything between sessions. The obvious fixes each fail in their own way:

- **Stuff the whole history into the prompt.** Costs grow with every message and eventually hit
  the context limit.
- **Retrieve raw past messages (RAG).** It returns *what was said*, not *what is true now*. "I live
  in Mumbai" and "I moved to Pune" both come back, and the model has to sort out which one is current.
- **Store extracted facts naively.** Without conflict handling, memories pile up and contradict
  each other ("lives in Mumbai" and "lives in Pune" both active).

MemLayer stores compact facts, detects when a new fact replaces an old one, and records the change.
Answers stay current, and "where did I live before?" still works.

## Quickstart

Requirements: Python 3.11+, an OpenAI API key, and [uv](https://docs.astral.sh/uv/) (recommended;
the run scripts fall back to `venv` + `pip`).

```bash
git clone https://github.com/ManjeetMMIV/LearnMEMO.git
cd LearnMEMO
cp .env.example .env          # then set OPENAI_API_KEY in .env
```

Then start everything (install, API, demo data, UI) with one command:

```powershell
.\run.ps1                     # Windows (if blocked: powershell -ExecutionPolicy Bypass -File .\run.ps1)
```
```bash
./run.sh                      # macOS / Linux / Git Bash
```

The script installs dependencies, starts the API on `:8000`, seeds a `demo_story` user through the
real pipeline (moves city, changes job, corrects a sister's name), and opens the UI on `:8501`.
Use `-NoSeed` / `--no-seed` to keep existing data. Seeding uses a few cents of OpenAI credit the first
time; LLM calls are cached on disk, so later runs are free.
[docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) is a 3-minute walkthrough.

Running the pieces by hand:

```bash
uv sync --extra dev
uvicorn memlayer.api:app --reload --port 8000      # API, docs at http://127.0.0.1:8000/docs
python -m scripts.seed_demo                        # optional demo user
streamlit run ui/app.py                            # UI
```

## How it works

```mermaid
flowchart LR
    subgraph Clients
        UI[Streamlit UI<br/>chat + inspector + benchmark]
        AG[Any agent]
    end
    UI -- HTTP --> API
    AG -- HTTP --> API
    API[FastAPI<br/>memlayer.api] --> ING
    API --> REC
    subgraph Ingest
        ING[ingest turns] --> EX[extract<br/>LLM, structured output]
        EX --> RC[reconcile<br/>ADD / UPDATE / SUPERSEDE / DELETE / NOOP]
    end
    subgraph Recall
        REC[recall query] --> SC[hybrid score<br/>similarity + recency + importance + keywords]
    end
    RC --> DB[(SQLite<br/>memories, memory_events, turns)]
    RC --> VI[VectorIndex<br/>numpy cosine]
    SC --> VI
    SC --> DB
    DEC[decay<br/>archive stale trivia] --> DB
    LLM[llm.py<br/>OpenAI, temp 0, retries, disk cache] -.-> EX
    LLM -.-> RC
    LLM -.-> SC
```

**1. Extraction** ([memlayer/extract.py](memlayer/extract.py), prompt in
[memlayer/prompts/extract.txt](memlayer/prompts/extract.txt)). For each new exchange, the LLM
returns atomic facts as structured output: `subject`, `attribute` (a snake_case *slot* such as
`home_city`), `value`, a standalone `statement`, `category`, `importance`, `confidence`, whether it
is a correction, whether the slot is single-valued, and whether it is durable. The slot names already
stored for the user are fed back in, so the model reuses `home_city` instead of inventing
`current_city`. Transient facts ("I'm tired today") and low-confidence facts are dropped.

**2. Reconciliation** ([memlayer/reconcile.py](memlayer/reconcile.py)). Each candidate fact is
compared with existing memories found by **exact slot match** plus **vector similarity**:
- same slot and same value → `NOOP` (no duplicate)
- single-valued slot with a different value → `SUPERSEDE`, decided in code with no LLM call
- anything else → the LLM chooses `ADD`, `UPDATE` (adds detail), `SUPERSEDE`, `DELETE` (the user
  asked to forget), or `NOOP`

A superseded memory gets `status=superseded`, `valid_to` and `superseded_by`, and a `SUPERSEDE` event
is logged. Nothing is overwritten in place.

**3. Recall** ([memlayer/recall.py](memlayer/recall.py)). Active memories are ranked by
`0.55·similarity + 0.15·recency + 0.15·importance + 0.15·keyword overlap` (weights in config).
Questions about the past ("before", "previously", "used to") also bring in superseded memories,
labelled with their validity dates. Every recall updates `last_accessed_at` and `access_count`.

**4. Decay** ([memlayer/decay.py](memlayer/decay.py)).
`strength = importance × 0.5^(days since last use / half-life)`, boosted by how often the memory is
recalled. Trivia has a 14-day half-life; preferences, biographical facts, relationships and skills
never decay. Weak memories are **archived**, never deleted, and can be restored.

**5. Portability** ([memlayer/portability.py](memlayer/portability.py)). Versioned JSON
export/import of a namespace. Import re-embeds with the current model and remaps all IDs and links.
Soft-deleted data is excluded from exports unless asked for.

Every query and write is scoped by `user_id`, and tests check that no data crosses namespaces.

## Data model

| Table | Columns |
|---|---|
| `memories` | `id, user_id, subject, attribute, value, statement, category` (`preference, biographical, relationship, plan, skill, trivia, other`), `importance, confidence, embedding` (float32 BLOB), `status` (`active, superseded, deleted, archived`), `valid_from, valid_to, superseded_by, source_turn_id, created_at, updated_at, last_accessed_at, access_count` |
| `memory_events` | `id, memory_id, user_id, event` (`ADD, UPDATE, SUPERSEDE, DELETE, EDIT, ARCHIVE, RESTORE`), `old_value, new_value, reason, actor` (`llm, user, system`), `created_at` |
| `turns` | `id, user_id, session_id, role, content, created_at` |

SQLite is the source of truth. The vector index is rebuilt from it on demand.

## API

Interactive docs: `http://127.0.0.1:8000/docs`.

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/users` | List user namespaces |
| POST | `/users/{user_id}/ingest` | Store turns, extract facts, reconcile into memory (optional `timestamp`) |
| POST | `/users/{user_id}/recall` | Ranked memories with score breakdown for a query |
| POST | `/users/{user_id}/chat` | Demo agent: recall → reply → ingest the exchange |
| GET | `/users/{user_id}/memories` | List memories (filter by `status`, `category`, `q`) |
| GET | `/users/{user_id}/memories/{id}` | One memory with its full history |
| PATCH | `/users/{user_id}/memories/{id}` | Edit (re-embeds, logs `EDIT`) |
| DELETE | `/users/{user_id}/memories/{id}` | Soft delete, or `?hard=true` to purge |
| POST | `/users/{user_id}/memories/{id}/restore` | Restore an archived memory |
| POST | `/users/{user_id}/maintenance/decay` | Run decay (`now`, `dry_run`) |
| GET | `/users/{user_id}/stats` | Counts by status/category, events, turns, sessions |
| DELETE | `/users/{user_id}?confirm={user_id}` | Delete the whole namespace |
| GET | `/users/{user_id}/export` | Versioned JSON export (`include_turns`, `include_deleted`) |
| POST | `/users/{user_id}/import` | Import an export (`mode=merge` or `replace`) |

## Benchmark results

30 hand-checked conversations (68 sessions spread over weeks, 121 questions): stable preferences,
changing facts, explicit corrections, contradictions across sessions, retractions, people and
multi-valued facts, trivia/noise, and long multi-session chats. All systems use the same answer
prompt and `gpt-4o-mini`. Answers are graded by an LLM judge (headline) and by a stricter
substring grader (cross-check). Full report: [reports/20261215_054059/report.md](reports/20261215_054059/report.md).

| System | Judge accuracy | Updated facts | Stale answers | Abstention | Context tokens / answer |
|---|---:|---:|---:|---:|---:|
| **memlayer** | 95.0% | 100% | **0.0%** | **100%** | ~141 |
| no supersession (ablation) | 91.7% | 100% | 0.8% | 90% | ~159 |
| raw-turn RAG (k=8) | 98.4% | 100% | 0.0% | 95% | ~176 |
| full history in prompt | 99.2% | 100% | 0.0% | 95% | ~292 |
| no memory | 16.5% | 0% | 0.0% | 100% | 0 |

*Updated facts* uses the judge's grading; the substring grader gives memlayer 100% and raw RAG and
full history 96.7%.

![Overall comparison](reports/20261215_054059/overall_comparison.png)

**How to read this:**
- **Supersession matters.** The same pipeline without it gives stale answers and makes up answers
  it should have declined. With it, memlayer never gave a stale answer and correctly said "I don't
  know" every time it should have.
- **On short conversations, raw RAG and full history are still ahead overall.** Each benchmark
  conversation is short enough that 8 raw turns (or the whole transcript) cover most of it, so those
  baselines score near the ceiling. Memlayer's misses are mostly cases where a fact was condensed
  away (negation questions: 75% vs 100%). Its advantage is a smaller, cleaner context, which matters
  more as histories grow; this benchmark is too short to show that.
- **Memlayer costs more to ingest**: every message goes through extraction and reconciliation.
  A cold run of the whole benchmark costs about $0.12 for memlayer vs $0.007 for raw RAG.
- The report's tuning log shows four runs. The first three used prompt examples taken from the
  benchmark; the final run removed them and used an audited answer key, so we stopped tuning there
  rather than fit the 30 conversations.

A separate deterministic check (`python -m bench.decay_check`) shows trivia being archived after
simulated time while preferences and biographical facts survive.

Run it yourself:

```bash
python -m bench.run --out reports/ --limit 3    # smoke run; check the token counter first
python -m bench.run --out reports/              # full run (~$0.15 cold, near-free when cached)
```

## Design decisions

- **Slots (subject + attribute) make conflict detection cheap and reliable.** Embedding similarity
  alone often misses that "I moved to Pune" replaces "I live in Mumbai". Feeding existing slot names
  back into extraction keeps slots consistent, so most supersessions are decided by a code path
  with no LLM call.
- **Single-valued vs multi-valued slots.** A home city replaces the old one; liked foods accumulate.
  The extractor labels each fact.
- **Timestamps come from the conversation, not the wall clock.** Every ingest function accepts a
  `timestamp`, so replayed or out-of-order data (like the benchmark) stays correct.
- **Soft delete + event log.** Every change is an event with actor and reason. That gives an audit
  trail, an inspector history, and "what was it before?" answers for free.
- **Archive, don't delete, on decay.** Forgetting trivia should be reversible.
- **Cost control.** Temperature 0, structured output, and a disk cache keyed by (model, prompt hash)
  make runs repeatable and reruns free. The benchmark reports tokens for every call, cached or not.
- **Simple storage.** SQLite plus brute-force numpy cosine behind a `VectorIndex` interface is fast
  enough per user and easy to swap for FAISS later.

## Limitations

- **Corrections don't cascade.** Correcting "my sister Priya" to "Riya" supersedes the relationship,
  but other facts that mention Priya ("Priya lives in Bengaluru") keep the old name. The seeded demo
  shows this.
- **Extraction quality bounds everything.** If the LLM drops a fact or puts it in the wrong slot,
  recall can't recover it. Explicit refusals ("no thanks, pottery isn't for me") are the weakest area.
- **The benchmark is small and short.** 30 conversations and 121 questions can't separate memlayer
  from raw RAG, and its numbers move by a few points from one question.
- **One process, one SQLite file.** No auth, no multi-tenant isolation beyond `user_id`, and the
  vector index is in memory.
- **Ingest latency.** Extraction and reconciliation are LLM calls (the demo agent can run them in
  the background after replying).

## What we'd do next

1. A harder, held-out benchmark: long histories (hundreds of turns) where raw RAG's top-k no longer
   covers the conversation, scored on accuracy *and* context cost.
2. Cascading entity renames: when a person's name is corrected, update facts whose subject or
   statement uses the old name.
3. Keep the wording of explicit refusals and negations so negation questions stop losing to raw RAG.
4. Auth and per-tenant API keys; Postgres + pgvector for multi-process deployments.
5. Periodic consolidation: merge near-duplicate memories and summarise old trivia.

## Deployment

Ready-to-deploy container definitions and configs are included for **Docker Compose**, **Render**
([render.yaml](render.yaml) for a free one-service demo, [render.starter.yaml](render.starter.yaml) for the paid setup), **Railway** ([railway.toml](railway.toml), [railway.ui.toml](railway.ui.toml)),
and **Fly.io** ([fly.toml](fly.toml), [fly.ui.toml](fly.ui.toml)), with persistent `/data` storage for
SQLite, automatic first-boot `demo_story` seeding (`AUTO_SEED_DEMO=true`), and optional
`MEMLAYER_API_KEY` protection. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for step-by-step setup.

## Development

```bash
uv sync --extra dev
pytest -q                 # offline tests (fake LLM)
pytest -q -m live         # live OpenAI tests (uses API credits)
ruff check .
python -m bench.validate  # benchmark dataset checks
```

Project layout: `memlayer/` (core package), `ui/app.py` (Streamlit), `bench/` (dataset, runner,
grading, baselines, decay check), `reports/` (benchmark outputs), `scripts/` (seed and recall demos),
`tests/`, plus [PLAN.md](PLAN.md) and [PROGRESS.md](PROGRESS.md) for phase-by-phase history.
