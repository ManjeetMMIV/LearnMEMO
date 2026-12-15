"""HTTP tests for decay/restore, stats, namespace deletion, and export/import endpoints."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from memlayer.api import create_app
from memlayer.config import Settings
from memlayer.models import MemoryCreate
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM

T0 = datetime(2026, 1, 1, tzinfo=UTC)
DIM = 32


@pytest.fixture()
def api(tmp_path: Path) -> Iterator[tuple[TestClient, MemoryStore, FakeLLM]]:
    store = MemoryStore(tmp_path / "api9.db")
    index = NumpyIndex(store)
    llm = FakeLLM(embed_dim=DIM)
    cfg = Settings(_env_file=None, embed_dim=DIM, openai_embed_model="fake-embed")  # type: ignore[call-arg]
    app = create_app(cfg, store=store, vector_index=index, llm=llm)
    with TestClient(app) as client:
        yield client, store, llm
    store.close()


def _add(store: MemoryStore, llm: FakeLLM, user: str, stmt: str, category: str, imp: float):
    return store.add_memory(
        user,
        MemoryCreate(
            subject="user", attribute=stmt.split()[-1].strip("."), value=stmt, statement=stmt,
            category=category,  # type: ignore[arg-type]
            importance=imp, embedding=llm.embed([stmt])[0].tolist(), valid_from=T0,
        ),
    )


def test_decay_endpoint_archives_and_restore_endpoint(api) -> None:  # type: ignore[no-untyped-def]
    client, store, llm = api
    trivia = _add(store, llm, "alice", "The user saw a heron.", "trivia", 0.4)
    pref = _add(store, llm, "alice", "The user prefers tea.", "preference", 0.6)
    later = (T0 + timedelta(days=60)).isoformat()

    dry = client.post("/users/alice/maintenance/decay", json={"now": later, "dry_run": True})
    assert dry.status_code == 200
    assert dry.json()["archived_count"] == 1
    assert store.get_memory("alice", trivia.id).status == "active"

    res = client.post("/users/alice/maintenance/decay", json={"now": later})
    assert res.status_code == 200
    body = res.json()
    assert body["evaluated"] == 2 and body["archived_count"] == 1
    assert [i["memory_id"] for i in body["items"] if i["archived"]] == [trivia.id]
    assert store.get_memory("alice", pref.id).status == "active"

    archived = client.get("/users/alice/memories", params={"status": "archived"}).json()
    assert [m["id"] for m in archived["memories"]] == [trivia.id]

    restored = client.post(f"/users/alice/memories/{trivia.id}/restore")
    assert restored.status_code == 200
    assert restored.json()["memory"]["status"] == "active"
    assert [e["event"] for e in restored.json()["history"]][-2:] == ["ARCHIVE", "RESTORE"]

    # Restoring an active memory is a client error.
    assert client.post(f"/users/alice/memories/{pref.id}/restore").status_code == 400


def test_decay_unknown_user_404_and_cross_user_restore_404(api) -> None:  # type: ignore[no-untyped-def]
    client, store, llm = api
    assert client.post("/users/ghost/maintenance/decay").status_code == 404
    trivia = _add(store, llm, "alice", "The user saw a heron.", "trivia", 0.4)
    _add(store, llm, "bob", "The user likes jazz.", "preference", 0.6)
    client.post(
        "/users/alice/maintenance/decay", json={"now": (T0 + timedelta(days=60)).isoformat()}
    )
    assert client.post(f"/users/bob/memories/{trivia.id}/restore").status_code == 404
    assert store.get_memory("alice", trivia.id).status == "archived"


def test_stats_are_namespace_scoped(api) -> None:  # type: ignore[no-untyped-def]
    client, store, llm = api
    _add(store, llm, "alice", "The user saw a heron.", "trivia", 0.4)
    _add(store, llm, "alice", "The user prefers tea.", "preference", 0.6)
    store.add_turn("alice", "s1", "user", "hi", created_at=T0)
    _add(store, llm, "bob", "The user likes jazz.", "preference", 0.6)

    stats = client.get("/users/alice/stats").json()
    assert stats["total_memories"] == 2
    assert stats["by_status"] == {"active": 2}
    assert stats["active_by_category"] == {"trivia": 1, "preference": 1}
    assert stats["events"] == 2
    assert stats["turns"] == 1 and stats["sessions"] == 1
    assert client.get("/users/bob/stats").json()["total_memories"] == 1
    assert client.get("/users/ghost/stats").status_code == 404


def test_delete_namespace_requires_confirm(api) -> None:  # type: ignore[no-untyped-def]
    client, store, llm = api
    _add(store, llm, "alice", "The user prefers tea.", "preference", 0.6)
    _add(store, llm, "bob", "The user likes jazz.", "preference", 0.6)

    assert client.delete("/users/alice").status_code == 400
    assert client.delete("/users/alice", params={"confirm": "bob"}).status_code == 400
    assert store.list_memories("alice")

    res = client.delete("/users/alice", params={"confirm": "alice"})
    assert res.status_code == 200
    assert res.json()["deleted_memories"] == 1
    assert store.list_memories("alice") == []
    assert len(store.list_memories("bob")) == 1
    assert "alice" not in client.get("/users").json()["users"]
    assert client.delete("/users/alice", params={"confirm": "alice"}).status_code == 404


def test_export_import_over_http(api) -> None:  # type: ignore[no-untyped-def]
    client, store, llm = api
    _add(store, llm, "alice", "The user prefers tea.", "preference", 0.6)
    _add(store, llm, "bob", "The user likes jazz.", "preference", 0.6)

    exported = client.get("/users/alice/export")
    assert exported.status_code == 200
    data = exported.json()
    assert data["format"] == "memlayer.export" and data["version"] == 1
    assert data["embed_model"] == "fake-embed"
    assert [m["value"] for m in data["memories"]] == ["The user prefers tea."]
    assert "jazz" not in exported.text  # no cross-namespace data

    res = client.post("/users/carol/import", json=data)
    assert res.status_code == 200 and res.json()["memories_imported"] == 1
    assert [m["value"] for m in client.get("/users/carol/memories").json()["memories"]] == [
        "The user prefers tea."
    ]

    replaced = client.post("/users/bob/import", params={"mode": "replace"}, json=data)
    assert replaced.status_code == 200
    assert [m.value for m in store.list_memories("bob")] == ["The user prefers tea."]

    bad = dict(data, version=99)
    assert client.post("/users/dave/import", json=bad).status_code == 422
    assert client.post("/users/dave/import", params={"mode": "nuke"}, json=data).status_code == 422
    assert client.get("/users/ghost/export").status_code == 404


def test_provider_rate_limit_returns_503_with_readable_message(
    api: tuple[TestClient, MemoryStore, FakeLLM], monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from openai import RateLimitError

    client, _store, llm = api

    def limited(*_args: object, **_kwargs: object) -> None:
        req = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
        raise RateLimitError(
            "free-models-per-day", response=httpx.Response(429, request=req), body=None
        )

    monkeypatch.setattr(llm, "embed", limited)
    monkeypatch.setattr(llm, "chat_json", limited)
    monkeypatch.setattr(llm, "chat_text", limited)
    res = client.post("/users/u1/chat", json={"session_id": "s", "message": "hi"})
    assert res.status_code == 503
    assert "rate-limiting" in res.json()["detail"]
