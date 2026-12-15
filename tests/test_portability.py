"""Tests for namespace export/import, including the export -> import round trip."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memlayer.config import Settings
from memlayer.models import MemoryCreate
from memlayer.portability import ExportBundle, export_user, import_user
from memlayer.recall import recall
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM

T0 = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
DIM = 32


def _vec(llm: FakeLLM, text: str) -> list[float]:
    return llm.embed([text])[0].tolist()


def _seed(store: MemoryStore, llm: FakeLLM, user_id: str) -> None:
    """A namespace with supersession, an edit, a soft delete, turns, and access stats."""
    t1 = store.add_turn(user_id, "s1", "user", "I live in Mumbai.", created_at=T0)
    store.add_turn(user_id, "s1", "assistant", "Noted!", created_at=T0 + timedelta(seconds=5))
    t2 = store.add_turn(
        user_id, "s2", "user", "I moved to Pune.", created_at=T0 + timedelta(days=20)
    )

    def add(stmt: str, attr: str, value: str, cat: str, when: datetime, turn: str | None):
        return store.add_memory(
            user_id,
            MemoryCreate(
                subject="user", attribute=attr, value=value, statement=stmt,
                category=cat,  # type: ignore[arg-type]
                importance=0.8, confidence=0.9, embedding=_vec(llm, stmt),
                valid_from=when, source_turn_id=turn, access_count=2,
            ),
            actor="llm",
            reason="extracted",
        )

    mumbai = add("The user lives in Mumbai.", "home_city", "mumbai", "biographical", T0, t1.id)
    pune = add(
        "The user lives in Pune.", "home_city", "pune", "biographical",
        T0 + timedelta(days=20), t2.id,
    )
    store.set_status(
        user_id, mumbai.id, "superseded", valid_to=T0 + timedelta(days=20),
        superseded_by=pune.id, updated_at=T0 + timedelta(days=20),
    )
    store.log_event(
        user_id, mumbai.id, "SUPERSEDE", old_value="mumbai", new_value="pune",
        reason="moved", actor="llm", created_at=T0 + timedelta(days=20),
    )
    dark = add("The user prefers dark mode.", "ui_theme", "dark", "preference", T0, t1.id)
    store.update_memory_fields(
        user_id, dark.id, value="dark mode", updated_at=T0 + timedelta(days=3)
    )
    store.log_event(
        user_id, dark.id, "EDIT", old_value="dark", new_value="dark mode",
        reason="edited via inspector", actor="user", created_at=T0 + timedelta(days=3),
    )
    phone = add("The user's phone is 98200.", "phone_number", "98200", "biographical", T0, None)
    store.delete_memory(
        user_id, phone.id, reason="user asked to forget", deleted_at=T0 + timedelta(days=4)
    )


def _snapshot(store: MemoryStore, user_id: str) -> dict[str, Any]:
    """ID-independent view of a namespace: links are resolved to statements/contents."""
    mems = store.list_memories(user_id)
    by_id = {m.id: m for m in mems}
    turns = {t.id: t for t in store.list_turns(user_id)}
    memories = sorted(
        (
            m.subject, m.attribute, m.value, m.statement, m.category, m.importance,
            m.confidence, m.status, m.valid_from, m.valid_to,
            by_id[m.superseded_by].statement if m.superseded_by else None,
            turns[m.source_turn_id].content if m.source_turn_id else None,
            m.created_at, m.updated_at, m.last_accessed_at, m.access_count,
        )
        for m in mems
    )
    events = sorted(
        (
            by_id[e.memory_id].statement, e.event, e.old_value, e.new_value, e.reason,
            e.actor, e.created_at,
        )
        for e in store.list_events(user_id)
    )
    turn_rows = sorted((t.session_id, t.role, t.content, t.created_at) for t in turns.values())
    return {"memories": memories, "events": events, "turns": turn_rows}


@pytest.fixture()
def env(tmp_path: Path):  # type: ignore[no-untyped-def]
    store = MemoryStore(tmp_path / "port.db")
    index = NumpyIndex(store)
    store.attach_vector_index(index)
    llm = FakeLLM(embed_dim=DIM)
    yield store, index, llm
    store.close()


def test_round_trip_export_import_is_identical(env) -> None:  # type: ignore[no-untyped-def]
    store, index, llm = env
    _seed(store, llm, "alice")

    bundle = export_user("alice", store=store, embed_model="fake-embed", include_deleted=True)
    # Survives serialization to a JSON file and back.
    reloaded = ExportBundle.model_validate(json.loads(bundle.model_dump_json()))

    result = import_user("alice_copy", reloaded, store=store, llm=llm, embed_model="fake-embed")
    assert result.memories_imported == 4
    assert result.events_imported == len(bundle.events)
    assert result.turns_imported == 3

    assert _snapshot(store, "alice_copy") == _snapshot(store, "alice")
    # New namespace gets its own IDs; the original is untouched.
    assert not {m.id for m in store.list_memories("alice")} & {
        m.id for m in store.list_memories("alice_copy")
    }

    # Imported memories are re-embedded and recallable.
    settings = Settings(_env_file=None, embed_dim=DIM)  # type: ignore[call-arg]
    hits = recall("alice_copy", "The user lives in Pune.", k=3, now=T0 + timedelta(days=30),
                  store=store, vector_index=index, llm=llm, settings=settings)
    assert hits and hits[0].memory.value == "pune"
    assert all(m.embedding for m in store.list_memories("alice_copy"))


def test_export_excludes_deleted_by_default(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    _seed(store, llm, "alice")
    bundle = export_user("alice", store=store)
    text = bundle.model_dump_json()
    assert "98200" not in text
    assert {m.status for m in bundle.memories} == {"active", "superseded"}
    assert bundle.includes_deleted is False


def test_export_without_turns(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    _seed(store, llm, "alice")
    bundle = export_user("alice", store=store, include_turns=False)
    assert bundle.turns == [] and bundle.includes_turns is False
    import_user("bob", bundle, store=store, llm=llm)
    assert all(m.source_turn_id is None for m in store.list_memories("bob"))
    assert store.list_turns("bob") == []


def test_merge_keeps_existing_and_skips_duplicates(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    _seed(store, llm, "alice")
    bundle = export_user("alice", store=store)
    before = _snapshot(store, "alice")

    result = import_user("alice", bundle, mode="merge", store=store, llm=llm)
    assert result.memories_imported == 0
    assert result.memories_skipped == len(bundle.memories)
    assert result.turns_imported == 0
    assert _snapshot(store, "alice") == before


def test_replace_wipes_namespace_first(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    _seed(store, llm, "alice")
    store.add_memory(
        "bob",
        MemoryCreate(subject="user", attribute="pet", value="cat",
                     statement="The user has a cat.", embedding=_vec(llm, "cat")),
    )
    bundle = export_user("alice", store=store)
    import_user("bob", bundle, mode="replace", store=store, llm=llm)
    values = {m.value for m in store.list_memories("bob")}
    assert "cat" not in values
    assert values == {m.value for m in bundle.memories}


def test_embed_model_change_is_reported(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    _seed(store, llm, "alice")
    bundle = export_user("alice", store=store, embed_model="old-embed-model")
    result = import_user("bob", bundle, store=store, llm=llm, embed_model="new-embed-model")
    assert result.embed_model_changed is True
    assert result.reembedded == len(bundle.memories)


def test_failed_embedding_leaves_namespace_untouched(env) -> None:  # type: ignore[no-untyped-def]
    store, _index, llm = env
    _seed(store, llm, "alice")
    bundle = export_user("alice", store=store)
    _seed(store, llm, "bob")
    before = _snapshot(store, "bob")

    class BrokenLLM(FakeLLM):
        def embed(self, texts: list[str]):  # type: ignore[no-untyped-def]
            raise RuntimeError("embedding service down")

    with pytest.raises(RuntimeError):
        import_user("bob", bundle, mode="replace", store=store, llm=BrokenLLM(embed_dim=DIM))
    assert _snapshot(store, "bob") == before


def test_invalid_bundles_rejected() -> None:
    base = {"exported_at": T0.isoformat(), "source_user_id": "a"}
    with pytest.raises(ValidationError):
        ExportBundle.model_validate({**base, "version": 2})
    with pytest.raises(ValidationError):
        ExportBundle.model_validate({**base, "format": "something-else"})
    with pytest.raises(ValidationError):  # event pointing at a memory not in the file
        ExportBundle.model_validate(
            {**base, "events": [{"id": "e1", "memory_id": "missing", "event": "ADD",
                                 "actor": "llm", "created_at": T0.isoformat()}]}
        )
    with pytest.raises(ValidationError):  # unknown field
        ExportBundle.model_validate({**base, "surprise": True})
