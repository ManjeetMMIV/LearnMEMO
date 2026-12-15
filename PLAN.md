# PLAN.md — MemLayer, phase by phase

## How to use this file with Claude Code
1. Put `CLAUDE.md` and `PLAN.md` in an empty repo folder and run `claude` there.
2. For each phase: start a fresh context (`/clear`), switch to **Plan mode** (Shift+Tab), paste the phase prompt, review the plan it proposes, then let it build.
3. Don't start the next phase until the phase's **Done when** checks pass. Commit after every phase.

---

## Phase 0 — Scaffolding and the LLM wrapper
**Goal:** a repo that installs, has config, and talks to OpenAI cheaply and repeatably.

**Paste into Claude Code:**
```
Read CLAUDE.md. Phase 0: scaffold the repo exactly as laid out in CLAUDE.md.
- pyproject.toml with deps: openai, fastapi, uvicorn, pydantic, pydantic-settings, numpy,
  streamlit, httpx, python-dotenv, tenacity, matplotlib; dev: pytest, pytest-asyncio, ruff.
- .env.example with OPENAI_API_KEY, OPENAI_CHAT_MODEL, OPENAI_EMBED_MODEL, DB_PATH,
  CACHE_DIR, EMBED_DIM. Add .gitignore (.env, *.db, .cache/, reports/*.png).
- memlayer/config.py using pydantic-settings.
- memlayer/llm.py: class LLM with
    chat_json(system, user, schema: type[BaseModel]) -> BaseModel   (structured outputs, temp 0)
    chat_text(system, user) -> str
    embed(texts: list[str]) -> np.ndarray (float32, L2-normalised, batched)
  with tenacity retries, a disk cache keyed by sha256(model + payload), and token-usage
  counters (so the benchmark can report cost). Check the installed openai SDK for the
  current structured-output API rather than assuming one.
- A FakeLLM in tests/fakes.py with the same interface (deterministic embeddings from a hash)
  so unit tests run offline.
- tests: cache hit avoids a second call (FakeLLM); one @pytest.mark.live smoke test.
- Create PROGRESS.md. Propose a plan first.
```
**Done when:** `pytest -q` passes offline; `pytest -m live` makes one real chat call and one embed call; a second run hits the cache.

---

## Phase 1 — Storage layer and namespaces
**Goal:** SQLite schema, repository, vector index, with per-user isolation from day one.

**Paste:**
```
Phase 1 (read CLAUDE.md data model). Implement memlayer/models.py and memlayer/store.py:
- Tables: memories, memory_events, turns (+ indexes on user_id, status, (user_id, subject, attribute)).
- Embeddings as float32 BLOB; helper to (de)serialise.
- Repository methods: add_turn, add_memory, get_memory, list_memories(user_id, status=None,
  category=None, search=None), update_memory_fields, set_status, log_event, get_history(memory_id),
  find_by_slot(user_id, subject, attribute, status='active'), list_users, delete_user_namespace.
- Every method requires user_id; raise if a memory id is accessed with the wrong user_id.
- memlayer/vector.py: VectorIndex protocol (upsert, remove, search(user_id, vec, k, filter)) and
  NumpyIndex that loads active embeddings per user lazily and stays in sync with the store.
- Tests: CRUD, history logging, cross-user isolation (user A can never see/edit user B),
  vector search returns the nearest item, superseded items excluded by default.
```
**Done when:** all tests pass, including a test that tries to read another user's memory and fails.

---

## Phase 2 — Fact extraction
**Goal:** turn conversation turns into clean, durable, atomic facts.

**Paste:**
```
Phase 2. Implement memlayer/extract.py.
- ExtractedFact model: subject ("user" or a named person/thing), attribute (snake_case slot,
  e.g. home_city, diet, favourite_language, employer), value, statement (one standalone sentence
  in third person), category, importance 0–1, is_correction (bool: user is correcting/changing
  something), durability ("durable" | "transient"), single_valued (bool: can only have one
  value at a time, e.g. home_city yes, likes_food no).
- extract_facts(turns, existing_slots_hint) -> list[ExtractedFact]. Use a window of the last
  N turns as context but only extract from the newest user turn(s). Give the LLM a short list of
  the user's existing attribute names so it reuses slot names instead of inventing synonyms
  (home_city vs city_of_residence) — this matters a lot for conflict detection later.
- Prompt rules: only facts about the user or their world; skip small talk, questions, assistant
  suggestions the user didn't accept, and transient states ("I'm tired today"); split compound
  statements; normalise values (lowercase where safe, canonical units).
- Drop transient facts and facts with confidence below a configurable threshold.
- Put 8–10 few-shot cases in tests/test_extract_live.py (live) covering: preference, change
  ("I moved to Pune"), correction ("actually it's Rahul, not Rohan"), negation ("I don't eat meat
  anymore"), small talk (expect nothing), assistant-proposed idea the user rejected (expect nothing).
```
**Done when:** the live extraction tests pass on at least 9 of 10 cases; offline tests cover parsing and filtering.

---

## Phase 3 — Conflict and staleness handling ★ the heart of the project
**Goal:** a new fact supersedes an old one, history is kept, and duplicates aren't stored twice.

**Paste:**
```
Phase 3. Implement memlayer/reconcile.py and the ingest pipeline.
For each ExtractedFact:
1. Candidates = (a) active memories with the same (subject, attribute) slot, plus
   (b) top-k (k=5) active memories by embedding similarity above a threshold.
2. Fast path (no LLM): same slot, single_valued=True, different value -> SUPERSEDE.
   Same slot and same normalised value -> NOOP (bump confidence, update last_seen).
3. Otherwise ask the LLM to choose one action with a reason, as structured output:
   ADD (new info), UPDATE (refines same fact, e.g. "Pune" -> "Baner, Pune"),
   SUPERSEDE <id> (contradicts/replaces an old fact), DELETE <id> (user retracts: "forget that",
   "I no longer have a car"), NOOP (duplicate).
4. Apply it in one SQLite transaction:
   - SUPERSEDE: insert new memory; old -> status=superseded, valid_to=ts, superseded_by=new_id;
     log SUPERSEDE event with old_value/new_value/reason.
   - UPDATE: change value/statement, re-embed, log UPDATE with old/new.
   - DELETE: status=deleted, log event (soft delete; keep the row for history).
5. ingest(user_id, session_id, turns, timestamp=None) -> IngestResult listing every action taken.
   Store turns too. Respect the timestamp override for valid_from/valid_to.
Tests (offline with FakeLLM + scripted decisions, plus a few live ones):
- "I live in Mumbai" then "I moved to Pune" -> one active (Pune), one superseded (Mumbai), history shows both.
- Saying the same thing twice -> one memory.
- Multi-valued slot (likes: biryani, then likes: dosa) -> both active.
- "Forget my phone number" -> deleted, event logged.
- Correction chain A -> B -> C keeps the full chain in history.
- Out-of-order timestamps: an older fact ingested later must NOT supersede a newer one.
```
**Done when:** all of the scenarios above pass, and you can print a memory's full history chain.

---

## Phase 4 — Recall
**Goal:** the right memories for a query, ranked, explainable.

**Paste:**
```
Phase 4. Implement memlayer/recall.py.
recall(user_id, query, k=8, include_history=False, now=None) -> list[RecalledMemory] with
score breakdown (similarity, recency, importance, keyword).
- Score = w_sim*cosine + w_rec*recency_decay(updated_at) + w_imp*importance + w_kw*keyword_overlap
  (simple BM25-lite or token overlap on statement). Weights in config.
- Optional query rewriting: one cheap LLM call turns the query into 1–3 search phrases
  (configurable on/off; benchmark both).
- include_history=True (or auto-detected when the query mentions before/previously/used to/
  originally) also returns superseded memories with their valid_from/valid_to, so
  "where did I live before Pune?" works.
- Update last_accessed_at and access_count for returned memories (used by decay later).
- Return a formatted context block for prompts: "- [category] statement (as of YYYY-MM-DD)".
Tests: ranking puts the slot match first; superseded excluded by default; history mode includes
them; per-user isolation; recall latency under 50 ms for 2,000 memories (offline vectors).
```
**Done when:** tests pass, and a manual script shows sensible top-5 results for ten hand-written queries.

---

## Phase 5 — API and demo chat agent
**Goal:** an agent can plug in over HTTP, and a demo agent that uses it.

**Paste:**
```
Phase 5. Implement memlayer/api.py (FastAPI) and memlayer/agent.py.
Endpoints (user namespace via path param /users/{user_id}/...):
- POST /users/{u}/ingest           {session_id, turns[], timestamp?} -> IngestResult
- POST /users/{u}/recall           {query, k?, include_history?} -> memories + scores
- GET  /users/{u}/memories         ?status=&category=&q=
- GET  /users/{u}/memories/{id}    + history
- PATCH /users/{u}/memories/{id}   (user edit -> EDIT event, re-embed)
- DELETE /users/{u}/memories/{id}  (soft delete; ?hard=true for real removal)
- POST /users/{u}/chat             {session_id, message} -> reply + memories_used + ingest actions
- GET  /users                      list namespaces
- GET  /health
agent.chat(): recall -> build system prompt with the memory block -> answer -> ingest the turn
(user message + reply) in the background, after replying. The agent must say it doesn't know
when memory has no answer, and never invent facts about the user.
Add OpenAPI examples. Tests with FastAPI TestClient + FakeLLM.
```
**Done when:** `/docs` works, and a curl sequence shows "I moved to Pune" changing what `/recall` returns.

---

## Phase 6 — Memory inspector and demo UI
**Goal:** what judges will actually look at. Make the supersession visible.

**Paste:**
```
Phase 6. Build ui/app.py in Streamlit; it talks to the API only, via httpx.
- Sidebar: user namespace picker + "new user" + API status.
- Tab "Chat": chat window; under each assistant reply an expander "Memories used" (with scores)
  and "Memory changes" (ADD/SUPERSEDE/... badges from the ingest result).
- Tab "Inspector": table of memories with filters (status, category, search). Select a row ->
  details panel with edit form (value/statement/category/importance), delete button, and a
  history timeline (old value -> new value, reason, actor, time). Toggle "show superseded/deleted".
- Tab "Benchmark": loads the latest reports/*.json and shows the headline numbers + chart
  (filled in properly in Phase 8).
Keep it clean and simple; no external CSS frameworks.
```
**Done when:** you can chat, watch a fact get superseded live, open its history, edit it and delete it.

---

## Phase 7 — Benchmark dataset: 30 conversations
**Goal:** a fair, varied, hand-checked test set. Claude Code drafts it; **you review every file**.

Suggested mix (30 total, 3–5 questions each, about 110 questions):
| Type | # convs | What it tests |
|---|---|---|
| Stable preferences | 6 | basic recall (diet, tools, music, work hours) |
| Changing facts | 7 | supersession (moved city, new job, new phone, switched language) |
| Explicit corrections | 4 | "actually, it's X not Y" |
| Contradictions across sessions | 4 | later session conflicts with earlier, weeks apart |
| Retractions / forget | 2 | "forget that", "I sold my car" |
| Multi-valued + people | 3 | lists, family/friends facts, subject ≠ user |
| Trivia / noise | 2 | decay, and small talk that should NOT be stored |
| Long multi-session | 2 | 5+ sessions, facts buried in noise |

Question types to tag: `single_fact`, `updated_fact`, `history` (what was it before), `preference`, `multi_hop` (two facts combined), `abstention` (answer: UNKNOWN), `negation`.

**Paste:**
```
Phase 7. Create bench/schema.json and 30 files bench/data/conversations/c01.json..c30.json.
Format:
{ "id": "c07", "user_id": "bench_c07", "category": "changing_fact",
  "sessions": [ {"session_id": "s1", "timestamp": "2026-01-10T10:00:00",
                 "turns": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]} ],
  "questions": [ {"id":"c07_q1","question":"Which city does the user live in now?",
                  "answer":"Pune","accept":["pune"],"reject":["mumbai"],"type":"updated_fact"} ] }
`accept` = strings any of which make an answer correct; `reject` = stale/wrong values whose
presence marks the answer as STALE. Use the mix table in PLAN.md Phase 7. Make conversations
natural (6–20 turns per session, realistic Indian and international contexts, small talk mixed in),
spread sessions over weeks, and put at least 25 questions where the right answer changed over time.
Include at least 10 abstention questions. Write bench/validate.py that checks every file against
the schema and prints counts by category and question type.
```
**Done when:** `python -m bench.validate` passes and you've personally read all 30 files and fixed any ambiguous answer keys. This review matters more than anything else in the benchmark.

---

## Phase 8 — Benchmark runner, baselines and report
**Goal:** one command produces a credible report.

**Paste:**
```
Phase 8. Implement bench/run.py, bench/grade.py, bench/baselines.py.
Per conversation: fresh namespace -> ingest sessions in order with their timestamps (through the
real pipeline) -> for each question: recall -> answer with a fixed answer prompt -> grade.
Grading (store both):
- deterministic: correct if any accept string in normalised answer AND no reject string;
  STALE if a reject string appears; abstention correct if the answer says it doesn't know.
- LLM judge: CORRECT / INCORRECT / STALE with a one-line reason (temperature 0, cached).
Retrieval metric: hit@k = did any recalled memory contain an accept string.
Systems to compare (same answer prompt for all):
  1. memlayer (full)   2. memlayer without supersession (ablation: keep everything active)
  3. raw-turn RAG (embed raw turns, top-k)   4. full history in context   5. no memory
Outputs in reports/<timestamp>/: results.jsonl (every question, every system), summary.json,
report.md (overall accuracy, accuracy by question type and category, stale-answer rate,
hit@k, abstention accuracy, avg latency, tokens and estimated cost), and charts (png).
List the 10 worst failures with retrieved memories, for error analysis.
Flags: --limit N, --systems a,b, --no-judge, --seed. Fully reproducible thanks to the cache.
```
**Done when:** `python -m bench.run` finishes and `report.md` shows memlayer beating the no-supersession ablation on `updated_fact` with a lower stale rate, and matching raw-turn RAG on `updated_fact` with a 0% stale rate. If it doesn't, that is your next task: read the failures, then fix extraction slot names or reconciliation.
(Revised during Phase 8: on 30 short conversations raw-turn RAG with k=8 already covers most of each conversation and scores at the ceiling, so "beat raw RAG" could only be met by fitting prompts to the test set. On this dataset memlayer's measurable advantages are a 0% stale rate, 100% abstention and a smaller answer context than raw RAG or full history; its ingestion makes it the most expensive system to run.)

**Then iterate:** look at failures → tweak prompts/thresholds → re-run. Record each change and its effect in a table in `report.md`. Judges like seeing a measured improvement.

---

## Phase 9 — Bonus features
**Paste:**
```
Phase 9. Bonus features.
1. Decay (memlayer/decay.py): per-category half-life in config (trivia: 14 days; preference/
   biographical: none). strength = importance * 0.5^(age_since_last_access / half_life), boosted by
   access_count. run_decay(user_id, now) archives memories below a threshold (status=archived,
   ARCHIVE event), never hard-deletes. Archived memories are excluded from recall but restorable.
   Endpoint POST /users/{u}/maintenance/decay and an Inspector button. Add a benchmark check that
   trivia gets archived after simulated time while preferences survive.
2. Namespaces: already enforced; add GET /users/{u}/stats and a "delete namespace" action with confirm.
3. Export/import (memlayer/portability.py): GET /users/{u}/export -> versioned JSON (memories,
   events, turns optional, embed model name). POST /users/{u}/import with mode merge|replace;
   re-embed if the embed model differs; validate the schema. Round-trip test: export -> import into
   a new user -> identical memories and history.
```
**Done when:** the decay demo works in the UI and the round-trip export test passes.

---

## Phase 10 — Polish and demo
**Paste:**
```
Phase 10. Final polish.
- README.md: problem, architecture diagram (mermaid), how extraction → reconciliation → recall
  works, data model, API table, how to run, benchmark results table copied from the latest report,
  design decisions and limitations, and what we'd do next.
- scripts/seed_demo.py: creates a demo user with a short story (moves city, changes job, corrects
  a name) so the inspector has interesting history right away.
- Ruff clean, all offline tests green, .env.example complete, a 'make demo' or run.sh.
- docs/DEMO_SCRIPT.md: a 3-minute walkthrough (chat → watch supersede → inspector history →
  edit/delete → benchmark tab → export).
```
**Done when:** a fresh clone → install → `.env` → run script → working demo in under 5 minutes.

---

## Design decisions to keep in mind (and mention in the README)
- **Slots (subject + attribute) make conflict detection cheap and reliable.** Embedding similarity alone misses "I moved to Pune" vs "I live in Mumbai" surprisingly often. Feeding existing slot names back into extraction (Phase 2) is the trick that makes this work.
- **Single-valued vs multi-valued attributes:** a home city replaces; liked foods accumulate.
- **Timestamps come from the conversation, not the wall clock,** so replayed or out-of-order data stays correct.
- **Soft delete + event log** gives auditability and the "history" questions for free.
- **Cost control:** caching + temperature 0 + a small chat model for extraction. A full benchmark run should cost little; check the token counter after the first `--limit 3` run before running everything.

## If you fall behind, cut in this order
1. LLM query rewriting in recall
2. The full-history baseline (keep no-memory, raw RAG and the ablation)
3. Streamlit Benchmark tab (the report.md is enough)
4. Import (keep export)
Never cut: supersession with history, the inspector, the benchmark report.