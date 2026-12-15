"""Tests for VectorIndex protocol, NumpyIndex lazy loading, store sync, and isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from memlayer.models import MemoryCreate
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex, VectorIndex


def test_numpy_index_protocol_and_nearest_neighbor() -> None:
    index = NumpyIndex()
    assert isinstance(index, VectorIndex)
    assert index.search("u1", [1.0, 0.0, 0.0], k=5) == []

    index.upsert("u1", "m_x", [10.0, 0.0, 0.0], {"category": "skill"})
    index.upsert("u1", "m_xy", [1.0, 1.0, 0.0], {"category": "preference"})
    index.upsert("u1", "m_y", [0.0, 1.0, 0.0], {"category": "preference"})

    hits = index.search("u1", [1.0, 0.1, 0.0], k=2)
    assert [h.memory_id for h in hits] == ["m_x", "m_xy"]
    assert hits[0].score > hits[1].score

    # Dict filter and callable filter
    pref_hits = index.search("u1", [1.0, 0.1, 0.0], k=5, filter={"category": "preference"})
    assert [h.memory_id for h in pref_hits] == ["m_xy", "m_y"]

    fn_hits = index.search(
        "u1", [1.0, 0.0, 0.0], k=5, filter=lambda meta: meta["category"] == "skill"
    )
    assert [h.memory_id for h in fn_hits] == ["m_x"]

    # Manually marked superseded item is excluded by default unless explicitly requested
    index.upsert("u1", "m_old", [1.0, 0.0, 0.0], {"status": "superseded"})
    default_ids = [h.memory_id for h in index.search("u1", [1.0, 0.0, 0.0], k=10)]
    assert "m_old" not in default_ids
    sup_ids = [
        h.memory_id
        for h in index.search("u1", [1.0, 0.0, 0.0], k=10, filter={"status": "superseded"})
    ]
    assert sup_ids == ["m_old"]


def test_lazy_per_user_loading_and_store_sync(tmp_path: Path) -> None:
    db_path = tmp_path / "vector_sync.db"
    # Populate store first without any vector index attached
    seed_store = MemoryStore(db_path)
    try:
        a_active = seed_store.add_memory(
            "user_a",
            MemoryCreate(
                subject="user",
                attribute="city",
                value="Pune",
                statement="User A lives in Pune.",
                category="biographical",
                embedding=[1.0, 0.0, 0.0, 0.0],
            ),
        )
        a_old = seed_store.add_memory(
            "user_a",
            MemoryCreate(
                subject="user",
                attribute="city_old",
                value="Mumbai",
                statement="User A lived in Mumbai.",
                category="biographical",
                embedding=[0.99, 0.05, 0.0, 0.0],
                status="superseded",
            ),
        )
        b_active = seed_store.add_memory(
            "user_b",
            MemoryCreate(
                subject="user",
                attribute="city",
                value="Bengaluru",
                statement="User B lives in Bengaluru.",
                category="biographical",
                embedding=[1.0, 0.0, 0.0, 0.0],
            ),
        )
    finally:
        seed_store.close()

    # Reopen store with lazy NumpyIndex
    store = MemoryStore(db_path)
    index = NumpyIndex(store)
    try:
        assert index.loaded_users == set()

        # Searching user_a loads ONLY user_a, and excludes superseded a_old
        hits_a = index.search("user_a", [1.0, 0.0, 0.0, 0.0], k=5)
        assert index.loaded_users == {"user_a"}
        assert [h.memory_id for h in hits_a] == [a_active.id]
        assert a_old.id not in [h.memory_id for h in hits_a]
        assert b_active.id not in [h.memory_id for h in hits_a]

        # Adding a new active memory updates loaded index immediately
        a_second = store.add_memory(
            "user_a",
            MemoryCreate(
                subject="user",
                attribute="language",
                value="Python",
                statement="User A writes Python.",
                category="skill",
                embedding=[0.0, 1.0, 0.0, 0.0],
            ),
        )
        hits_skill = index.search("user_a", [0.0, 1.0, 0.0, 0.0], k=2)
        assert hits_skill[0].memory_id == a_second.id

        # Re-embedding updates the vector in the index
        store.update_memory_fields(
            "user_a",
            a_second.id,
            embedding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        )
        hits_moved = index.search("user_a", [0.0, 0.0, 1.0, 0.0], k=2)
        assert hits_moved[0].memory_id == a_second.id
        assert np.isclose(hits_moved[0].score, 1.0, atol=1e-5)

        # Marking superseded removes it from search immediately
        store.set_status("user_a", a_active.id, "superseded")
        remaining_ids = [h.memory_id for h in index.search("user_a", [1.0, 0.0, 0.0, 0.0], k=5)]
        assert a_active.id not in remaining_ids

        # Restoring back to active puts it back into search
        store.set_status("user_a", a_active.id, "active")
        restored_ids = [h.memory_id for h in index.search("user_a", [1.0, 0.0, 0.0, 0.0], k=5)]
        assert a_active.id in restored_ids

        # Deleting user_a namespace clears user_a vectors while keeping user_b untouched
        store.delete_user_namespace("user_a")
        assert index.search("user_a", [1.0, 0.0, 0.0, 0.0], k=5) == []
        hits_b = index.search("user_b", [1.0, 0.0, 0.0, 0.0], k=5)
        assert [h.memory_id for h in hits_b] == [b_active.id]
    finally:
        store.close()
