"""Tests for ranked recall, history mode, query rewriting, access tracking, and latency."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from memlayer.config import Settings
from memlayer.models import MemoryCreate, QueryRewriteOutput
from memlayer.recall import format_recall_context, recall
from memlayer.store import MemoryStore, serialize_embedding
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM


@pytest.fixture
def env(tmp_path: Path) -> tuple[MemoryStore, NumpyIndex, FakeLLM]:
    store = MemoryStore(tmp_path / "recall.db")
    index = NumpyIndex(store)
    fake = FakeLLM(embed_dim=32)
    try:
        yield store, index, fake
    finally:
        store.close()


def test_recall_puts_slot_match_first_and_breaks_down_scores(
    env: tuple[MemoryStore, NumpyIndex, FakeLLM],
) -> None:
    store, index, fake = env
    now = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    q_vec = fake.embed(["What is my home city?"])[0]
    other_vec = fake.embed(["Unrelated topic about gardening"])[0]

    home = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="home_city",
            value="Pune",
            statement="The user lives in Pune.",
            category="biographical",
            importance=0.9,
            embedding=q_vec.tolist(),
            valid_from=now,
            created_at=now,
            updated_at=now,
            last_accessed_at=now,
        ),
    )
    visited = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="visited_city",
            value="Pune",
            statement="The user visited Pune for a weekend.",
            category="trivia",
            importance=0.3,
            embedding=other_vec.tolist(),
            valid_from=now - timedelta(days=20),
            created_at=now - timedelta(days=20),
            updated_at=now - timedelta(days=20),
            last_accessed_at=now - timedelta(days=20),
        ),
    )
    noise = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="likes_drink",
            value="tea",
            statement="The user likes masala chai.",
            category="preference",
            importance=0.6,
            embedding=other_vec.tolist(),
            valid_from=now,
            created_at=now,
            updated_at=now,
            last_accessed_at=now,
        ),
    )

    results = recall(
        "u1", "What is my home city?", k=3, now=now, store=store, vector_index=index, llm=fake
    )
    assert len(results) == 3
    assert results[0].memory.id == home.id
    assert results[1].memory.id == visited.id or results[0].score > results[1].score
    assert results[0].scores.similarity == pytest.approx(1.0, abs=1e-5)
    assert results[0].scores.keyword > results[2].scores.keyword
    assert results[0].scores.total == pytest.approx(results[0].score)
    assert noise.id in {r.memory.id for r in results}


def test_recall_excludes_superseded_by_default_and_handles_history_mode(
    env: tuple[MemoryStore, NumpyIndex, FakeLLM],
) -> None:
    store, index, fake = env
    t1 = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 2, 15, 9, 0, tzinfo=UTC)
    now = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)

    mumbai_vec = fake.embed(["Where did the user live before Pune?"])[0]
    pune_vec = fake.embed(["The user currently lives in Pune."])[0]

    mumbai = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="home_city",
            value="Mumbai",
            statement="The user lived in Mumbai.",
            category="biographical",
            importance=0.9,
            embedding=mumbai_vec.tolist(),
            status="superseded",
            valid_from=t1,
            valid_to=t2,
            superseded_by="pune-id",
            created_at=t1,
            updated_at=t2,
            last_accessed_at=t1,
        ),
    )
    pune = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="home_city",
            value="Pune",
            statement="The user lives in Pune.",
            category="biographical",
            importance=0.9,
            embedding=pune_vec.tolist(),
            status="active",
            valid_from=t2,
            created_at=t2,
            updated_at=t2,
            last_accessed_at=t2,
        ),
    )
    deleted = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="phone_number",
            value="9876543210",
            statement="The user's phone number was 9876543210.",
            category="biographical",
            importance=0.8,
            embedding=mumbai_vec.tolist(),
            status="deleted",
            valid_from=t1,
            valid_to=t2,
            created_at=t1,
            updated_at=t2,
            last_accessed_at=t1,
        ),
    )
    archived = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="trivia_fact",
            value="clouds",
            statement="The user mentioned clouds once.",
            category="trivia",
            importance=0.2,
            embedding=mumbai_vec.tolist(),
            status="archived",
            valid_from=t1,
            created_at=t1,
            updated_at=t1,
            last_accessed_at=t1,
        ),
    )

    # Default recall excludes superseded, deleted, archived
    default_hits = recall(
        "u1", "Where do I live?", k=5, now=now, store=store, vector_index=index, llm=fake
    )
    assert [r.memory.id for r in default_hits] == [pune.id]

    # Auto-detected history queries ("before", "previously", "used to", "originally")
    for q in (
        "Where did I live before Pune?",
        "Where did I previously live?",
        "What city did I used to live in?",
        "Where was I living originally?",
    ):
        hist_hits = recall("u1", q, k=5, now=now, store=store, vector_index=index, llm=fake)
        ids = {r.memory.id for r in hist_hits}
        assert mumbai.id in ids
        assert pune.id in ids
        assert deleted.id not in ids
        assert archived.id not in ids

    # Explicit include_history=True
    explicit_hist = recall(
        "u1",
        "Tell me about my home cities",
        k=5,
        include_history=True,
        now=now,
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert {r.memory.id for r in explicit_hist} == {mumbai.id, pune.id}

    # Explicit include_history=False suppresses auto-detection
    suppressed = recall(
        "u1",
        "Where did I live before Pune?",
        k=5,
        include_history=False,
        now=now,
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert [r.memory.id for r in suppressed] == [pune.id]

    # Prompt formatting includes expected active and historical date annotations
    formatted = format_recall_context(explicit_hist)
    assert "- [biographical] The user lives in Pune. (as of 2026-02-15)" in formatted
    assert (
        "- [biographical] The user lived in Mumbai. (historical: 2026-01-10 to 2026-02-15)"
        in formatted
    )


def test_recall_query_rewriting_toggle(env: tuple[MemoryStore, NumpyIndex, FakeLLM]) -> None:
    store, index, _ = env
    now = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    fake = FakeLLM(
        embed_dim=32,
        json_responses=[
            QueryRewriteOutput(phrases=["employer company", "workplace software"])
        ],
    )
    work_vec = fake.embed(["employer company"])[0]
    other_vec = fake.embed(["favourite colour"])[0]

    job = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="employer",
            value="Razorpay",
            statement="The user works at Razorpay.",
            category="biographical",
            importance=0.85,
            embedding=work_vec.tolist(),
            valid_from=now,
            created_at=now,
            updated_at=now,
            last_accessed_at=now,
        ),
    )
    store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="colour",
            value="blue",
            statement="The user likes blue.",
            category="preference",
            importance=0.4,
            embedding=other_vec.tolist(),
            valid_from=now,
            created_at=now,
            updated_at=now,
            last_accessed_at=now,
        ),
    )

    off_hits = recall(
        "u1",
        "Who signs my paycheck?",
        k=1,
        now=now,
        store=store,
        vector_index=index,
        llm=fake,
        rewrite=False,
    )
    assert fake.raw_chat_calls == 0

    on_hits = recall(
        "u1",
        "Who signs my paycheck?",
        k=1,
        now=now,
        store=store,
        vector_index=index,
        llm=fake,
        rewrite=True,
    )
    assert fake.raw_chat_calls == 1
    assert on_hits[0].memory.id == job.id
    assert on_hits[0].scores.similarity == pytest.approx(1.0, abs=1e-5)
    assert len(off_hits) == 1


def test_recall_updates_access_tracking_and_enforces_user_isolation(
    env: tuple[MemoryStore, NumpyIndex, FakeLLM],
) -> None:
    store, index, fake = env
    t_init = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t_recall = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)

    v1 = fake.embed(["User likes Python"])[0]
    v2 = fake.embed(["User likes hiking"])[0]

    m1 = store.add_memory(
        "alice",
        MemoryCreate(
            subject="user",
            attribute="language",
            value="Python",
            statement="Alice likes Python.",
            category="skill",
            importance=0.9,
            embedding=v1.tolist(),
            valid_from=t_init,
            created_at=t_init,
            updated_at=t_init,
            last_accessed_at=t_init,
        ),
    )
    m2 = store.add_memory(
        "alice",
        MemoryCreate(
            subject="user",
            attribute="hobby",
            value="hiking",
            statement="Alice enjoys hiking.",
            category="preference",
            importance=0.4,
            embedding=v2.tolist(),
            valid_from=t_init,
            created_at=t_init,
            updated_at=t_init,
            last_accessed_at=t_init,
        ),
    )
    bob_mem = store.add_memory(
        "bob",
        MemoryCreate(
            subject="user",
            attribute="language",
            value="Python",
            statement="Bob likes Python.",
            category="skill",
            importance=0.9,
            embedding=v1.tolist(),
            valid_from=t_init,
            created_at=t_init,
            updated_at=t_init,
            last_accessed_at=t_init,
        ),
    )

    hits = recall(
        "alice",
        "User likes Python",
        k=1,
        now=t_recall,
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert [h.memory.id for h in hits] == [m1.id]
    assert hits[0].memory.access_count == 1
    assert hits[0].memory.last_accessed_at == t_recall

    # Stored row updated; updated_at untouched; unreturned & other-user rows untouched
    m1_db = store.get_memory("alice", m1.id)
    m2_db = store.get_memory("alice", m2.id)
    bob_db = store.get_memory("bob", bob_mem.id)
    assert m1_db.access_count == 1
    assert m1_db.last_accessed_at == t_recall
    assert m1_db.updated_at == t_init
    assert m2_db.access_count == 0
    assert m2_db.last_accessed_at == t_init
    assert bob_db.access_count == 0
    assert bob_db.last_accessed_at == t_init


def test_recall_latency_under_50ms_for_2000_memories(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "bench_2k.db")
    index = NumpyIndex(store)
    dim = 1536
    rng = np.random.default_rng(42)
    now = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    now_iso = now.isoformat()

    # Seed 2,000 active memories directly in one transaction for fast test setup
    vecs = rng.standard_normal((2000, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    target_vec = np.zeros(dim, dtype=np.float32)
    target_vec[0] = 1.0
    vecs[1234] = target_vec

    rows = []
    for i in range(2000):
        stmt = (
            "The user's favourite programming language is Rust."
            if i == 1234
            else f"The user noted synthetic item number {i}."
        )
        attr = "favourite_language" if i == 1234 else f"note_{i}"
        val = "Rust" if i == 1234 else f"val_{i}"
        rows.append(
            (
                f"mem_{i}",
                "bench_user",
                "user",
                attr,
                val,
                stmt,
                "trivia",
                0.5,
                0.9,
                serialize_embedding(vecs[i]),
                "active",
                now_iso,
                None,
                None,
                None,
                now_iso,
                now_iso,
                now_iso,
                0,
            )
        )

    with store.transaction():
        store._conn.executemany(
            """
            INSERT INTO memories (
                id, user_id, subject, attribute, value, statement, category,
                importance, confidence, embedding, status, valid_from, valid_to,
                superseded_by, source_turn_id, created_at, updated_at,
                last_accessed_at, access_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    class PrecomputedEmbedFake(FakeLLM):
        def embed(self, texts: list[str]) -> np.ndarray:
            return np.tile(target_vec, (len(texts), 1)).astype(np.float32)

    fake = PrecomputedEmbedFake(embed_dim=dim)
    cfg = Settings(_env_file=None, embed_dim=dim)  # type: ignore[call-arg]

    try:
        # Warm lazy NumpyIndex load (offline vectors in RAM)
        index.search("bench_user", target_vec, k=1)

        timings_ms: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            hits = recall(
                "bench_user",
                "What is my favourite programming language?",
                k=8,
                now=now,
                store=store,
                vector_index=index,
                llm=fake,
                settings=cfg,
            )
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
            assert hits[0].memory.id == "mem_1234"

        median_ms = sorted(timings_ms)[len(timings_ms) // 2]
        assert median_ms < 50.0, f"Median recall latency {median_ms:.2f} ms exceeded 50 ms"
    finally:
        store.close()
