"""Tests for FastAPI endpoints, OpenAPI docs/examples, MemoryAgent, and HTTP isolation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import BaseModel

from memlayer.agent import MemoryAgent
from memlayer.api import create_app
from memlayer.config import Settings
from memlayer.models import ExtractedFact, ExtractionOutput
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM


def _make_fact(
    attribute: str,
    value: str,
    statement: str,
    *,
    category: str = "biographical",
    is_correction: bool = False,
    single_valued: bool = True,
) -> ExtractedFact:
    return ExtractedFact(
        subject="user",
        attribute=attribute,
        value=value,
        statement=statement,
        category=category,  # type: ignore[arg-type]
        importance=0.9,
        confidence=0.95,
        is_correction=is_correction,
        durability="durable",
        single_valued=single_valued,
    )


def _scripted_llm(dim: int = 32) -> FakeLLM:
    def json_responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            target = user.split("TARGET_TURNS", 1)[-1]
            if "moved to Pune" in target:
                return ExtractionOutput(
                    facts=[
                        _make_fact(
                            "home_city",
                            "Pune",
                            "The user moved to Pune.",
                            is_correction=True,
                        )
                    ]
                )
            if "live in Mumbai" in target:
                return ExtractionOutput(
                    facts=[_make_fact("home_city", "Mumbai", "The user lives in Mumbai.")]
                )
            if "biryani" in target:
                return ExtractionOutput(
                    facts=[
                        _make_fact(
                            "likes_food",
                            "biryani",
                            "The user loves biryani.",
                            category="preference",
                            single_valued=False,
                        )
                    ]
                )
            return ExtractionOutput(facts=[])
        return schema.model_validate({})

    def text_responder(system: str, user: str) -> str:
        if "(no stored memories matched this query)" in system:
            return "I don't know because I don't have that information stored about you."
        if "Pune" in system and "live" in user.lower():
            return "You currently live in Pune."
        return "Noted!"

    return FakeLLM(
        embed_dim=dim,
        json_responder=json_responder,
        text_responder=text_responder,
    )


def test_health_docs_and_openapi_examples(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "docs.db")
    cfg = Settings(_env_file=None, embed_dim=32)  # type: ignore[call-arg]
    app = create_app(cfg, store=store, llm=_scripted_llm(32))

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            docs = client.get("/docs")
            assert docs.status_code == 200
            assert "MemLayer API" in docs.text

            spec = client.get("/openapi.json").json()
            assert "/users/{user_id}/ingest" in spec["paths"]
            assert "/users/{user_id}/recall" in spec["paths"]
            assert "/users/{user_id}/chat" in spec["paths"]
            ingest_schema = spec["components"]["schemas"]["IngestRequest"]
            assert "examples" in ingest_schema
    finally:
        store.close()


def test_http_ingest_supersession_recall_edit_delete_and_isolation(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "api.db")
    index = NumpyIndex(store)
    cfg = Settings(_env_file=None, embed_dim=32)  # type: ignore[call-arg]
    app = create_app(cfg, store=store, vector_index=index, llm=_scripted_llm(32))

    try:
        with TestClient(app) as client:
            # 1. Ingest "I live in Mumbai" -> recall returns Mumbai
            r1 = client.post(
                "/users/alice/ingest",
                json={
                    "session_id": "s1",
                    "turns": [{"role": "user", "content": "I live in Mumbai."}],
                    "timestamp": "2026-01-10T10:00:00Z",
                },
            )
            assert r1.status_code == 200
            assert [a["action"] for a in r1.json()["actions"]] == ["ADD"]

            rec1 = client.post(
                "/users/alice/recall",
                json={"query": "Where do I live?", "k": 5},
            )
            assert rec1.status_code == 200
            assert rec1.json()["memories"][0]["memory"]["value"] == "Mumbai"

            # 2. Ingest "I moved to Pune" -> recall returns Pune instead of Mumbai
            r2 = client.post(
                "/users/alice/ingest",
                json={
                    "session_id": "s2",
                    "turns": [{"role": "user", "content": "I moved to Pune."}],
                    "timestamp": "2026-02-01T10:00:00Z",
                },
            )
            assert r2.status_code == 200
            assert [a["action"] for a in r2.json()["actions"]] == ["SUPERSEDE"]
            pune_id = r2.json()["actions"][0]["memory_id"]

            rec2 = client.post(
                "/users/alice/recall",
                json={"query": "Where do I live?", "k": 5},
            )
            assert rec2.status_code == 200
            assert len(rec2.json()["memories"]) == 1
            assert rec2.json()["memories"][0]["memory"]["value"] == "Pune"
            assert "scores" in rec2.json()["memories"][0]

            # 3. List memories with filters & inspect history
            active_list = client.get("/users/alice/memories", params={"status": "active"})
            assert active_list.status_code == 200
            assert [m["id"] for m in active_list.json()["memories"]] == [pune_id]

            sup_list = client.get("/users/alice/memories", params={"status": "superseded"})
            assert sup_list.status_code == 200
            old_mumbai_id = sup_list.json()["memories"][0]["id"]

            detail = client.get(f"/users/alice/memories/{old_mumbai_id}")
            assert detail.status_code == 200
            assert [e["event"] for e in detail.json()["history"]] == ["ADD", "SUPERSEDE"]

            # 4. PATCH edit logs EDIT event and updates memory
            patched = client.patch(
                f"/users/alice/memories/{pune_id}",
                json={
                    "value": "Baner, Pune",
                    "statement": "The user lives in Baner, Pune.",
                    "reason": "clarified neighborhood",
                },
            )
            assert patched.status_code == 200
            assert patched.json()["memory"]["value"] == "Baner, Pune"
            assert [e["event"] for e in patched.json()["history"]] == ["ADD", "EDIT"]

            # Empty PATCH rejected cleanly
            bad_patch = client.patch(f"/users/alice/memories/{pune_id}", json={})
            assert bad_patch.status_code == 400

            # 5. Cross-user isolation over HTTP
            client.post(
                "/users/bob/ingest",
                json={
                    "session_id": "s1",
                    "turns": [{"role": "user", "content": "I love biryani."}],
                },
            )
            assert client.get("/users").json()["users"] == ["alice", "bob"]
            assert client.get(f"/users/bob/memories/{pune_id}").status_code == 404
            assert (
                client.patch(
                    f"/users/bob/memories/{pune_id}",
                    json={"value": "hacked"},
                ).status_code
                == 404
            )
            assert client.delete(f"/users/bob/memories/{pune_id}").status_code == 404

            # 6. Soft delete then hard delete
            soft_del = client.delete(f"/users/alice/memories/{pune_id}")
            assert soft_del.status_code == 200
            assert soft_del.json()["status"] == "deleted"
            soft_detail = client.get(f"/users/alice/memories/{pune_id}")
            assert soft_detail.status_code == 200
            assert soft_detail.json()["memory"]["status"] == "deleted"
            assert [e["event"] for e in soft_detail.json()["history"]] == [
                "ADD",
                "EDIT",
                "DELETE",
            ]

            hard_del = client.delete(f"/users/alice/memories/{pune_id}", params={"hard": True})
            assert hard_del.status_code == 200
            assert hard_del.json()["status"] == "purged"
            assert client.get(f"/users/alice/memories/{pune_id}").status_code == 404
    finally:
        store.close()


def test_http_chat_and_agent_background_ingest_and_unknown_guard(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "chat.db")
    index = NumpyIndex(store)
    cfg = Settings(_env_file=None, embed_dim=32)  # type: ignore[call-arg]
    fake = _scripted_llm(32)
    app = create_app(cfg, store=store, vector_index=index, llm=fake)

    try:
        with TestClient(app) as client:
            # Unknown question when user has no memories -> agent says it doesn't know
            unknown_resp = client.post(
                "/users/charlie/chat",
                json={"session_id": "s1", "message": "What is my favorite colour?"},
            )
            assert unknown_resp.status_code == 200
            unknown_data = unknown_resp.json()
            assert "don't know" in unknown_data["reply"].lower()
            assert unknown_data["memories_used"] == []
            assert unknown_data["ingest_actions"] == []

            # Chat introducing a fact returns reply + ingest_actions
            move_resp = client.post(
                "/users/charlie/chat",
                json={"session_id": "s1", "message": "I moved to Pune recently."},
            )
            assert move_resp.status_code == 200
            move_data = move_resp.json()
            assert move_data["ingest_pending"] is False
            assert [a["action"] for a in move_data["ingest_actions"]] == ["ADD"]

            # Follow-up question uses the newly ingested memory
            ask_resp = client.post(
                "/users/charlie/chat",
                json={"session_id": "s1", "message": "Where do I live?"},
            )
            assert ask_resp.status_code == 200
            ask_data = ask_resp.json()
            assert "Pune" in ask_data["reply"]
            assert len(ask_data["memories_used"]) >= 1
            assert ask_data["memories_used"][0]["memory"]["value"] == "Pune"

        # Direct MemoryAgent.chat() defaults to background=True after replying
        with MemoryAgent(store, vector_index=index, llm=fake, settings=cfg) as agent:
            res = agent.chat("dana", "s1", "I love biryani.")
            assert res.ingest_pending is True
            assert res.ingest_actions == []
            completed = agent.wait_pending(timeout=5.0)
            assert len(completed) == 1
            assert [a.action for a in completed[0].actions] == ["ADD"]
            assert len(store.list_memories("dana", status="active")) == 1
    finally:
        store.close()
