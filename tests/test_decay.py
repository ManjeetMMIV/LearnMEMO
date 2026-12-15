"""Tests for memory decay (archive, never delete) and restore."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memlayer.config import Settings
from memlayer.decay import memory_strength, restore_memory, run_decay
from memlayer.models import Memory, MemoryCreate
from memlayer.recall import recall
from memlayer.store import MemoryStore, NamespaceError
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM

T0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
DIM = 32


def _settings() -> Settings:
    return Settings(_env_file=None, embed_dim=DIM)  # type: ignore[call-arg]


def _add(
    store: MemoryStore,
    llm: FakeLLM,
    user_id: str,
    statement: str,
    *,
    category: str,
    importance: float,
    access_count: int = 0,
) -> Memory:
    return store.add_memory(
        user_id,
        MemoryCreate(
            subject="user",
            attribute=statement.split()[2],
            value=statement,
            statement=statement,
            category=category,  # type: ignore[arg-type]
            importance=importance,
            embedding=llm.embed([statement])[0].tolist(),
            valid_from=T0,
            access_count=access_count,
        ),
    )


@pytest.fixture()
def env(tmp_path: Path):  # type: ignore[no-untyped-def]
    store = MemoryStore(tmp_path / "decay.db")
    index = NumpyIndex(store)
    store.attach_vector_index(index)
    llm = FakeLLM(embed_dim=DIM)
    yield store, index, llm
    store.close()


def test_strength_formula_halves_per_half_life() -> None:
    mem = Memory(
        user_id="u", subject="user", attribute="a", value="v", statement="s",
        importance=0.8, last_accessed_at=T0,
    )
    s0, _ = memory_strength(mem, T0, 14.0, access_boost=0.0)
    s14, age = memory_strength(mem, T0 + timedelta(days=14), 14.0, access_boost=0.0)
    assert s0 == pytest.approx(0.8)
    assert s14 == pytest.approx(0.4)
    assert age == pytest.approx(14.0)
    # No half-life -> no decay, however old.
    never, _ = memory_strength(mem, T0 + timedelta(days=3650), None, access_boost=0.0)
    assert never == pytest.approx(0.8)
    # Frequent access boosts strength.
    mem.access_count = 10
    boosted, _ = memory_strength(mem, T0 + timedelta(days=14), 14.0, access_boost=0.25)
    assert boosted > s14


def test_trivia_archived_preferences_survive(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    trivia = _add(store, llm, "u1", "The user saw a heron today", category="trivia",
                  importance=0.4)
    pref = _add(store, llm, "u1", "The user prefers dark mode", category="preference",
                importance=0.6)
    bio = _add(store, llm, "u1", "The user lives in Pune", category="biographical",
               importance=0.9)

    early = run_decay("u1", T0 + timedelta(days=7), store=store, settings=_settings())
    assert early.archived_count == 0

    late = run_decay("u1", T0 + timedelta(days=365), store=store, settings=_settings())
    assert late.evaluated == 3
    assert {i.memory_id for i in late.items if i.archived} == {trivia.id}
    assert store.get_memory("u1", trivia.id).status == "archived"
    assert store.get_memory("u1", pref.id).status == "active"
    assert store.get_memory("u1", bio.id).status == "active"

    history = store.get_history("u1", trivia.id)
    assert history[-1].event == "ARCHIVE"
    assert history[-1].actor == "system"
    assert "decay" in history[-1].reason


def test_dry_run_changes_nothing(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    trivia = _add(store, llm, "u1", "The user saw a heron today", category="trivia",
                  importance=0.4)
    report = run_decay("u1", T0 + timedelta(days=365), store=store, settings=_settings(),
                       dry_run=True)
    assert report.archived_count == 1
    assert store.get_memory("u1", trivia.id).status == "active"
    assert [e.event for e in store.get_history("u1", trivia.id)] == ["ADD"]


def test_frequently_used_trivia_lasts_longer(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    unused = _add(store, llm, "u1", "The user saw a heron today", category="trivia",
                  importance=0.4)
    used = _add(store, llm, "u1", "The user spotted a kingfisher", category="trivia",
                importance=0.4, access_count=20)
    run_decay("u1", T0 + timedelta(days=21), store=store, settings=_settings())
    assert store.get_memory("u1", unused.id).status == "archived"
    assert store.get_memory("u1", used.id).status == "active"


def test_archived_excluded_from_recall_then_restored(env) -> None:  # type: ignore[no-untyped-def]
    store, index, llm = env
    trivia = _add(store, llm, "u1", "The user saw a heron today", category="trivia",
                  importance=0.4)
    later = T0 + timedelta(days=365)
    run_decay("u1", later, store=store, settings=_settings())

    hits = recall("u1", "heron", k=5, now=later, store=store, vector_index=index, llm=llm,
                  settings=_settings())
    assert trivia.id not in {h.memory.id for h in hits}

    restored = restore_memory("u1", trivia.id, store=store, now=later)
    assert restored.status == "active"
    assert restored.last_accessed_at == later
    assert store.get_history("u1", trivia.id)[-1].event == "RESTORE"

    hits = recall("u1", "heron", k=5, now=later, store=store, vector_index=index, llm=llm,
                  settings=_settings())
    assert trivia.id in {h.memory.id for h in hits}
    # Restoring resets the decay clock, so an immediate pass does not re-archive it.
    again = run_decay("u1", later, store=store, settings=_settings())
    assert again.archived_count == 0


def test_restore_requires_archived(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    pref = _add(store, llm, "u1", "The user prefers dark mode", category="preference",
                importance=0.6)
    with pytest.raises(ValueError):
        restore_memory("u1", pref.id, store=store)


def test_decay_is_namespace_scoped(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    a = _add(store, llm, "alice", "The user saw a heron today", category="trivia",
             importance=0.4)
    b = _add(store, llm, "bob", "The user saw a heron today", category="trivia",
             importance=0.4)
    report = run_decay("alice", T0 + timedelta(days=365), store=store, settings=_settings())
    assert {i.memory_id for i in report.items} == {a.id}
    assert store.get_memory("bob", b.id).status == "active"

    run_decay("bob", T0 + timedelta(days=365), store=store, settings=_settings())
    with pytest.raises(NamespaceError):
        restore_memory("alice", b.id, store=store)


def test_bench_decay_check_passes() -> None:
    from bench.decay_check import render_markdown, run_check

    result = run_check(_settings())
    assert result["passed"], result["failures"]
    by_key = {m["key"]: m for m in result["memories"]}
    assert by_key["trivia_film"]["statuses"]["30"] == "archived"
    assert by_key["pref_diet"]["statuses"]["365"] == "active"
    assert "PASS" in render_markdown(result)


def test_restore_after_simulated_future_decay_keeps_history_order(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    trivia = _add(store, llm, "u1", "The user saw a heron today", category="trivia",
                  importance=0.4)
    future = T0 + timedelta(days=365)
    run_decay("u1", future, store=store, settings=_settings())
    restore_memory("u1", trivia.id, store=store, now=T0 + timedelta(days=1))
    history = store.get_history("u1", trivia.id)
    assert [e.event for e in history] == ["ADD", "ARCHIVE", "RESTORE"]
    assert history[-1].created_at >= history[-2].created_at
