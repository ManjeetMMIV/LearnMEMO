"""Tests for Streamlit UI isolation, MemLayerAPIClient, benchmark loading, and AppTest."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

from memlayer.api import create_app
from memlayer.config import Settings
from memlayer.models import ExtractedFact, ExtractionOutput
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM
from ui.app import MemLayerAPIClient, MemLayerAPIError, load_latest_benchmark_report


def _build_api_test_client(tmp_path: Path) -> tuple[MemoryStore, TestClient]:
    def json_responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            target = user.split("TARGET_TURNS", 1)[-1]
            if "moved to Pune" in target:
                return ExtractionOutput(
                    facts=[
                        ExtractedFact(
                            subject="user",
                            attribute="home_city",
                            value="Pune",
                            statement="The user moved to Pune.",
                            category="biographical",
                            importance=0.9,
                            confidence=0.95,
                            is_correction=True,
                            durability="durable",
                            single_valued=True,
                        )
                    ]
                )
            if "live in Mumbai" in target:
                return ExtractionOutput(
                    facts=[
                        ExtractedFact(
                            subject="user",
                            attribute="home_city",
                            value="Mumbai",
                            statement="The user lives in Mumbai.",
                            category="biographical",
                            importance=0.9,
                            confidence=0.95,
                            is_correction=False,
                            durability="durable",
                            single_valued=True,
                        )
                    ]
                )
            return ExtractionOutput(facts=[])
        return schema.model_validate({})

    def text_responder(system: str, _user: str) -> str:
        if "Pune" in system:
            return "You moved to Pune."
        if "Mumbai" in system:
            return "Got it, you live in Mumbai."
        return "I don't know yet."

    store = MemoryStore(tmp_path / "ui_test.db")
    index = NumpyIndex(store)
    cfg = Settings(_env_file=None, embed_dim=32)  # type: ignore[call-arg]
    fake = FakeLLM(embed_dim=32, json_responder=json_responder, text_responder=text_responder)
    app = create_app(cfg, store=store, vector_index=index, llm=fake)
    return store, TestClient(app)


def test_ui_imports_only_http_not_memlayer_internals() -> None:
    tree = ast.parse(Path("ui/app.py").read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    assert "httpx" in imported
    assert not any(mod == "memlayer" or mod.startswith("memlayer.") for mod in imported)


def test_api_client_full_lifecycle_via_asgi(tmp_path: Path) -> None:
    store, test_client = _build_api_test_client(tmp_path)
    try:
        with test_client:
            client = MemLayerAPIClient("http://testserver", http_client=test_client)
            assert client.health() == {"status": "ok"}

            r1 = client.chat("alice", "s1", "I live in Mumbai.")
            assert [a["action"] for a in r1["ingest_actions"]] == ["ADD"]

            r2 = client.chat("alice", "s2", "I moved to Pune.")
            assert [a["action"] for a in r2["ingest_actions"]] == ["SUPERSEDE"]
            assert client.list_users() == ["alice"]

            active = client.list_memories("alice", status="active")
            superseded = client.list_memories("alice", status="superseded")
            assert [m["value"] for m in active] == ["Pune"]
            assert [m["value"] for m in superseded] == ["Mumbai"]

            pune_id = active[0]["id"]
            mumbai_id = superseded[0]["id"]
            mumbai_detail = client.get_memory_detail("alice", mumbai_id)
            assert [e["event"] for e in mumbai_detail["history"]] == ["ADD", "SUPERSEDE"]

            patched = client.patch_memory(
                "alice",
                pune_id,
                {
                    "value": "Baner, Pune",
                    "statement": "The user lives in Baner, Pune.",
                    "reason": "neighborhood update",
                },
            )
            assert patched["memory"]["value"] == "Baner, Pune"
            assert [e["event"] for e in patched["history"]] == ["ADD", "EDIT"]

            soft_res = client.delete_memory("alice", pune_id, hard=False)
            assert soft_res["status"] == "deleted"
            hard_res = client.delete_memory("alice", pune_id, hard=True)
            assert hard_res["status"] == "purged"

            with pytest.raises(MemLayerAPIError, match="HTTP 404"):
                client.get_memory_detail("alice", pune_id)
    finally:
        store.close()


def test_load_latest_benchmark_report(tmp_path: Path) -> None:
    assert load_latest_benchmark_report(tmp_path / "missing") is None
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    assert load_latest_benchmark_report(reports_dir) is None

    old_dir = reports_dir / "2026-01-01"
    old_dir.mkdir()
    old_json = old_dir / "summary.json"
    old_json.write_text(json.dumps({"systems": {"memlayer": {"accuracy": 0.7}}}), encoding="utf-8")
    os.utime(old_json, (1000, 1000))

    new_dir = reports_dir / "2026-02-01"
    new_dir.mkdir()
    new_json = new_dir / "summary.json"
    new_json.write_text(
        json.dumps({"systems": {"memlayer": {"accuracy": 0.92, "stale_rate": 0.02}}}),
        encoding="utf-8",
    )
    new_png = new_dir / "accuracy.png"
    new_png.write_bytes(b"png")
    os.utime(new_json, (2000, 2000))

    loaded = load_latest_benchmark_report(reports_dir)
    assert loaded is not None
    path, data, pngs = loaded
    assert path == new_json
    assert data["systems"]["memlayer"]["accuracy"] == 0.92
    assert pngs == [new_png]


def test_streamlit_apptest_chat_supersede_inspect_edit_delete(tmp_path: Path) -> None:
    store, test_client = _build_api_test_client(tmp_path)
    try:
        with test_client:
            api_client = MemLayerAPIClient("http://testserver", http_client=test_client)
            app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
            at = AppTest.from_file(app_path, default_timeout=15.0)
            at.session_state["api_client_override"] = api_client
            at.run()

            assert not at.exception
            assert any("API online" in s.value for s in at.sidebar.success)

            # Turn 1: live in Mumbai -> ADD
            at.chat_input[0].set_value("I live in Mumbai.").run()
            assert not at.exception
            assert any("ADD" in m.value for m in at.markdown)

            # Turn 2: moved to Pune -> SUPERSEDE
            at.chat_input[0].set_value("I moved to Pune.").run()
            assert not at.exception
            assert any("SUPERSEDE" in m.value for m in at.markdown)

            # Inspector: toggle show superseded/deleted so both Mumbai & Pune appear
            toggle = next(t for t in at.toggle if t.key == "inspector_show_inactive")
            toggle.set_value(True).run()
            assert not at.exception

            all_mems = store.list_memories("demo")
            assert {m.status for m in all_mems} == {"active", "superseded"}
            active_id = next(m.id for m in all_mems if m.status == "active")

            # Edit active memory via Inspector edit form
            select = next(s for s in at.selectbox if s.key == "inspector_select_memory")
            select.set_value(active_id).run()
            value_input = next(ti for ti in at.text_input if ti.value == "Pune")
            value_input.set_value("Baner, Pune")
            save_btn = next(b for b in at.button if b.label == "Save edits")
            save_btn.click().run()
            assert not at.exception
            assert store.get_memory("demo", active_id).value == "Baner, Pune"
            assert [e.event for e in store.get_history("demo", active_id)] == ["ADD", "EDIT"]

            # Soft-delete via Inspector button
            soft_del_btn = next(b for b in at.button if b.key == f"soft_del_{active_id}")
            soft_del_btn.click().run()
            assert not at.exception
            assert store.get_memory("demo", active_id).status == "deleted"
    finally:
        store.close()


def test_streamlit_apptest_decay_demo_archive_and_restore(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from memlayer.models import MemoryCreate

    store, test_client = _build_api_test_client(tmp_path)
    try:
        old = datetime(2025, 1, 1, tzinfo=UTC)
        trivia = store.add_memory(
            "demo",
            MemoryCreate(subject="user", attribute="saw_bird", value="heron",
                         statement="The user saw a heron.", category="trivia",
                         importance=0.4, valid_from=old),
        )
        pref = store.add_memory(
            "demo",
            MemoryCreate(subject="user", attribute="drink", value="tea",
                         statement="The user prefers tea.", category="preference",
                         importance=0.6, valid_from=old),
        )
        with test_client:
            api_client = MemLayerAPIClient("http://testserver", http_client=test_client)
            app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
            at = AppTest.from_file(app_path, default_timeout=15.0)
            at.session_state["api_client_override"] = api_client
            at.run()
            assert not at.exception

            # Dry run previews without archiving.
            next(b for b in at.button if b.key == "decay_run_demo").click().run()
            assert not at.exception
            assert any("would archive 1 of 2" in m.value for m in at.markdown)
            assert store.get_memory("demo", trivia.id).status == "active"

            # Real run archives the stale trivia; the preference survives.
            next(c for c in at.checkbox if c.key == "decay_dry_demo").uncheck().run()
            next(b for b in at.button if b.key == "decay_run_demo").click().run()
            assert not at.exception
            assert store.get_memory("demo", trivia.id).status == "archived"
            assert store.get_memory("demo", pref.id).status == "active"

            # Find it among inactive memories and restore it from the Inspector.
            next(t for t in at.toggle if t.key == "inspector_show_inactive").set_value(True).run()
            select = next(s for s in at.selectbox if s.key == "inspector_select_memory")
            select.set_value(trivia.id).run()
            next(b for b in at.button if b.key == f"restore_{trivia.id}").click().run()
            assert not at.exception
            assert store.get_memory("demo", trivia.id).status == "active"
            events = [e.event for e in store.get_history("demo", trivia.id)]
            assert events == ["ADD", "ARCHIVE", "RESTORE"]
    finally:
        store.close()


def test_streamlit_apptest_delete_namespace_needs_typed_confirm(tmp_path: Path) -> None:
    from memlayer.models import MemoryCreate

    store, test_client = _build_api_test_client(tmp_path)
    try:
        store.add_memory(
            "demo",
            MemoryCreate(subject="user", attribute="drink", value="tea",
                         statement="The user prefers tea.", category="preference"),
        )
        with test_client:
            api_client = MemLayerAPIClient("http://testserver", http_client=test_client)
            app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
            at = AppTest.from_file(app_path, default_timeout=15.0)
            at.session_state["api_client_override"] = api_client
            at.run()
            delete_btn = next(b for b in at.button if b.key == "ns_delete_demo")
            assert delete_btn.disabled

            next(t for t in at.text_input if t.key == "ns_confirm_demo").set_value("demo").run()
            next(b for b in at.button if b.key == "ns_delete_demo").click().run()
            assert not at.exception
            assert store.list_memories("demo") == []
            assert any("Deleted namespace" in s.value for s in at.success)
    finally:
        store.close()


def test_benchmark_loader_uses_run_timestamp_and_ignores_other_json(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    for ts, acc in (("20260101_000000", 0.80), ("20260301_000000", 0.95)):
        run_dir = reports_dir / ts
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text(
            json.dumps({"timestamp": ts, "systems": {"memlayer": {"accuracy": acc}}}),
            encoding="utf-8",
        )
        # Same file time for every file, as after a fresh git clone.
        os.utime(run_dir / "summary.json", (5000, 5000))
    # Non-summary JSON next to the newest run and at the root must be ignored.
    (reports_dir / "20260301_000000" / "decay_check.json").write_text(
        json.dumps({"passed": True}), encoding="utf-8"
    )
    (reports_dir / "decay_check.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    loaded = load_latest_benchmark_report(reports_dir)
    assert loaded is not None
    path, data, _pngs = loaded
    assert path == reports_dir / "20260301_000000" / "summary.json"
    assert data["systems"]["memlayer"]["accuracy"] == 0.95
