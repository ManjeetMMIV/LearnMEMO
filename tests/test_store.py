"""Tests for SQLite repository CRUD, history logging, transactions, and namespace isolation."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from memlayer.models import MemoryCreate
from memlayer.store import (
    MemoryNotFoundError,
    MemoryStore,
    NamespaceError,
    deserialize_embedding,
    serialize_embedding,
)
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    s = MemoryStore(tmp_path / "test.db")
    try:
        yield s
    finally:
        s.close()


def test_schema_tables_and_indexes_exist(tmp_path: Path) -> None:
    db_file = tmp_path / "schema.db"
    with MemoryStore(db_file):
        pass

    conn = sqlite3.connect(db_file)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"memories", "memory_events", "turns"}.issubset(tables)

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert {
            "idx_memories_user_id",
            "idx_memories_status",
            "idx_memories_slot",
            "idx_events_memory_id",
            "idx_turns_user_id",
        }.issubset(indexes)
    finally:
        conn.close()


def test_embedding_blob_round_trip() -> None:
    vec = np.array([0.25, -0.5, 0.75, 1.0], dtype=np.float32)
    blob = serialize_embedding(vec)
    assert isinstance(blob, bytes)
    assert len(blob) == 16
    restored = deserialize_embedding(blob)
    assert restored.dtype == np.float32
    assert np.allclose(restored, vec)

    with pytest.raises(ValueError):
        serialize_embedding([])
    with pytest.raises(ValueError):
        deserialize_embedding(b"\x01\x02\x03")


def test_turns_crud_and_timestamps(store: MemoryStore) -> None:
    t1 = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 10, 10, 5, tzinfo=UTC)

    turn1 = store.add_turn("u1", "s1", "user", "Hi, I live in Mumbai", created_at=t1)
    turn2 = store.add_turn("u1", "s1", "assistant", "Got it!", created_at=t2)
    store.add_turn("u1", "s2", "user", "Different session", created_at=t2)
    store.add_turn("u2", "s1", "user", "Other user turn", created_at=t1)

    u1_s1 = store.list_turns("u1", session_id="s1")
    assert [t.id for t in u1_s1] == [turn1.id, turn2.id]
    assert len(store.list_turns("u1")) == 3
    assert len(store.list_turns("u2")) == 1


def test_memory_crud_filters_slots_and_history(store: MemoryStore) -> None:
    fake = FakeLLM(embed_dim=8)
    vecs = fake.embed(["User lives in Mumbai", "User likes filter coffee"])
    ts1 = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    ts2 = datetime(2026, 1, 12, 9, 0, tzinfo=UTC)

    m1 = store.add_memory(
        "alice",
        MemoryCreate(
            subject="user",
            attribute="home_city",
            value="Mumbai",
            statement="Alice lives in Mumbai.",
            category="biographical",
            importance=0.9,
            confidence=0.95,
            embedding=vecs[0].tolist(),
            valid_from=ts1,
        ),
        actor="llm",
        reason="extracted from intro",
    )
    m2 = store.add_memory(
        "alice",
        MemoryCreate(
            subject="user",
            attribute="likes_drink",
            value="filter coffee",
            statement="Alice likes filter coffee 100%.",
            category="preference",
            importance=0.6,
            embedding=vecs[1].tolist(),
            valid_from=ts2,
        ),
    )

    fetched = store.get_memory("alice", m1.id)
    assert fetched.value == "Mumbai"
    assert fetched.embedding is not None
    assert np.allclose(fetched.embedding, vecs[0], atol=1e-6)

    # Search, category, status, and LIKE escaping
    assert [m.id for m in store.list_memories("alice", category="preference")] == [m2.id]
    assert [m.id for m in store.list_memories("alice", search="100%")] == [m2.id]
    assert [m.id for m in store.list_memories("alice", search="Mumbai")] == [m1.id]

    # Slot lookup (case-insensitive)
    assert [m.id for m in store.find_by_slot("alice", "USER", "Home_City")] == [m1.id]

    # Update fields & log event
    updated = store.update_memory_fields(
        "alice",
        m2.id,
        value="South Indian filter coffee",
        statement="Alice loves South Indian filter coffee.",
        updated_at=ts2,
    )
    assert updated.value == "South Indian filter coffee"
    store.log_event(
        "alice",
        m2.id,
        "EDIT",
        old_value="filter coffee",
        new_value="South Indian filter coffee",
        reason="user clarified",
        actor="user",
        created_at=datetime(2026, 1, 13, 9, 0, tzinfo=UTC),
    )

    history = store.get_history("alice", m2.id)
    assert [e.event for e in history] == ["ADD", "EDIT"]
    assert history[1].old_value == "filter coffee"
    assert history[1].new_value == "South Indian filter coffee"
    assert history[1].actor == "user"

    # Supersede m1 and verify active vs superseded queries
    m1_sup = store.set_status(
        "alice",
        m1.id,
        "superseded",
        valid_to=ts2,
        superseded_by="new-mem-id",
        updated_at=ts2,
    )
    assert m1_sup.status == "superseded"
    assert m1_sup.valid_to == ts2
    assert m1_sup.superseded_by == "new-mem-id"
    assert store.find_by_slot("alice", "user", "home_city", status="active") == []
    superseded_slot = store.find_by_slot("alice", "user", "home_city", status="superseded")
    assert [m.id for m in superseded_slot] == [m1.id]
    assert [m.id for m in store.list_memories("alice", status="active")] == [m2.id]
    assert len(store.list_memories("alice")) == 2

    # Restore m1 back to active
    restored = store.set_status("alice", m1.id, "active")
    assert restored.status == "active"
    assert restored.valid_to is None
    assert restored.superseded_by is None

    # Disallow mutating immutable fields
    with pytest.raises(ValueError):
        store.update_memory_fields("alice", m1.id, id="hijack")
    with pytest.raises(ValueError):
        store.update_memory_fields("alice", m1.id, created_at=ts1)


def test_cross_user_isolation(store: MemoryStore) -> None:
    store.add_turn("user_a", "s1", "user", "User A secret")
    store.add_turn("user_b", "s1", "user", "User B secret")

    mem_a = store.add_memory(
        "user_a",
        MemoryCreate(
            subject="user",
            attribute="city",
            value="Delhi",
            statement="User A lives in Delhi.",
        ),
    )
    mem_b = store.add_memory(
        "user_b",
        MemoryCreate(
            subject="user",
            attribute="city",
            value="Chennai",
            statement="User B lives in Chennai.",
        ),
    )

    # Reading or mutating user_b's memory as user_a must fail
    with pytest.raises(NamespaceError):
        store.get_memory("user_a", mem_b.id)
    with pytest.raises(NamespaceError):
        store.get_history("user_a", mem_b.id)
    with pytest.raises(NamespaceError):
        store.update_memory_fields("user_a", mem_b.id, value="hijacked")
    with pytest.raises(NamespaceError):
        store.set_status("user_a", mem_b.id, "deleted")
    with pytest.raises(NamespaceError):
        store.log_event("user_a", mem_b.id, "DELETE", reason="hijack")

    # User B's memory remains intact
    assert store.get_memory("user_b", mem_b.id).value == "Chennai"
    assert [m.id for m in store.list_memories("user_a")] == [mem_a.id]
    assert [m.id for m in store.find_by_slot("user_a", "user", "city")] == [mem_a.id]
    assert [t.content for t in store.list_turns("user_a")] == ["User A secret"]

    # Nonexistent ID raises MemoryNotFoundError; blank user_id raises ValueError
    with pytest.raises(MemoryNotFoundError):
        store.get_memory("user_a", "does-not-exist")
    with pytest.raises(ValueError):
        store.list_memories("   ")

    # Deleting user_a namespace removes only user_a's rows
    assert store.list_users() == ["user_a", "user_b"]
    deleted_count = store.delete_user_namespace("user_a")
    assert deleted_count == 1
    assert store.list_users() == ["user_b"]
    assert store.list_memories("user_a") == []
    assert store.list_turns("user_a") == []
    assert store.get_memory("user_b", mem_b.id).value == "Chennai"


def test_transaction_rollback_rolls_back_db_and_vector_sync(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "tx.db")
    index = NumpyIndex(store)
    try:
        m1 = store.add_memory(
            "u1",
            MemoryCreate(
                subject="user",
                attribute="lang",
                value="Python",
                statement="User codes in Python.",
                embedding=[1.0, 0.0, 0.0],
            ),
        )
        assert [h.memory_id for h in index.search("u1", [1.0, 0.0, 0.0], k=5)] == [m1.id]

        with pytest.raises(RuntimeError, match="abort"):
            with store.transaction():
                store.add_memory(
                    "u1",
                    MemoryCreate(
                        subject="user",
                        attribute="editor",
                        value="Neovim",
                        statement="User uses Neovim.",
                        embedding=[0.0, 1.0, 0.0],
                    ),
                )
                store.set_status("u1", m1.id, "superseded")
                raise RuntimeError("abort")

        # Both DB and NumpyIndex reflect pre-transaction state
        assert [m.id for m in store.list_memories("u1", status="active")] == [m1.id]
        hits = index.search("u1", [1.0, 0.0, 0.0], k=5)
        assert [h.memory_id for h in hits] == [m1.id]
    finally:
        store.close()
