"""Offline tests for deployment auth, auto-seeding, UI URL normalization, and PaaS configs."""

from __future__ import annotations

import time
import tomllib
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import BaseModel

from memlayer.api import create_app
from memlayer.config import Settings
from memlayer.demo_data import seed_demo_store
from memlayer.models import ExtractedFact, ExtractionOutput
from memlayer.store import MemoryStore
from tests.fakes import FakeLLM
from ui.app import MemLayerAPIClient, _normalize_api_url, _same_origin

ROOT = Path(__file__).resolve().parent.parent


def _deploy_fake_llm(dim: int = 32) -> FakeLLM:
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

    return FakeLLM(embed_dim=dim, json_responder=json_responder)


def test_api_key_protection_and_cors_headers(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "auth.db")
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        embed_dim=32,
        memlayer_api_key="super-secret-key",
        cors_origins="https://ui.example.com",
    )
    app = create_app(cfg, store=store, llm=_deploy_fake_llm(32))

    try:
        with TestClient(app) as client:
            # Public health and OpenAPI docs remain reachable without a key.
            assert client.get("/health").status_code == 200
            assert client.get("/docs").status_code == 200
            assert client.get("/openapi.json").status_code == 200

            # Missing or wrong API key returns 401 with CORS header preserved.
            unauth = client.get("/users", headers={"Origin": "https://ui.example.com"})
            assert unauth.status_code == 401
            assert unauth.headers.get("access-control-allow-origin") == "https://ui.example.com"

            wrong = client.get("/users", headers={"X-API-Key": "wrong-key"})
            assert wrong.status_code == 401

            # Both X-API-Key and Authorization: Bearer are accepted.
            ok_header = client.get("/users", headers={"X-API-Key": "super-secret-key"})
            assert ok_header.status_code == 200

            ok_bearer = client.post(
                "/users/alice/ingest",
                headers={"Authorization": "Bearer super-secret-key"},
                json={
                    "session_id": "s1",
                    "turns": [{"role": "user", "content": "I live in Mumbai."}],
                },
            )
            assert ok_bearer.status_code == 200
            assert ok_bearer.json()["extracted_count"] == 1
    finally:
        store.close()


def test_auto_seed_on_empty_db_and_idempotence(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "seed.db")
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        embed_dim=32,
        auto_seed_demo=True,
        auto_seed_user="demo_story",
    )
    fake = _deploy_fake_llm(32)
    app = create_app(cfg, store=store, llm=fake)

    try:
        with TestClient(app) as client:
            deadline = time.monotonic() + 5.0
            mems: list[dict[str, object]] = []
            while time.monotonic() < deadline:
                mems = client.get("/users/demo_story/memories").json()["memories"]
                if any(m["value"] == "Pune" and m["status"] == "active" for m in mems):
                    break
                time.sleep(0.05)
            assert any(m["value"] == "Pune" and m["status"] == "active" for m in mems)
            assert any(m["value"] == "Mumbai" and m["status"] == "superseded" for m in mems)

        # Calling seed_demo_store without reset on a populated DB must be a no-op.
        added = seed_demo_store(store, llm=fake, settings=cfg, user_id="demo_story", reset=False)
        assert added == 0
    finally:
        store.close()


def test_ui_url_normalization_and_origin_scoping() -> None:
    assert _normalize_api_url("memlayer-api:10000") == "http://memlayer-api:10000"
    assert _normalize_api_url("https://api.example.com/") == "https://api.example.com"
    assert _same_origin("memlayer-api:10000", "http://memlayer-api:10000/")
    assert not _same_origin("https://attacker.example.com", "http://memlayer-api:10000")

    client = MemLayerAPIClient("memlayer-api:10000", api_key="secret-123")
    try:
        assert client.base_url == "http://memlayer-api:10000"
        assert client._client.headers.get("x-api-key") == "secret-123"
    finally:
        client.close()


def test_deployment_manifests_and_dockerfiles_are_valid() -> None:
    required = (
        "Dockerfile",
        "Dockerfile.ui",
        "docker-compose.yml",
        "render.yaml",
        "render.starter.yaml",
        ".dockerignore",
    )
    for rel in required:
        assert (ROOT / rel).is_file(), f"Missing deployment file: {rel}"

    api_df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    ui_df = (ROOT / "Dockerfile.ui").read_text(encoding="utf-8")
    assert "memlayer.api:app" in api_df
    assert "ui/app.py" in ui_df

    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "/data/memlayer.db" in compose
    assert "MEMLAYER_API_URL: http://api:8000" in compose

    demo = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "plan: free" in demo
    assert "dockerfilePath: ./deploy/demo/Dockerfile" in demo
    assert "OPENAI_API_KEY          # your Groq key (gsk_...)\n        sync: false" in demo
    assert "OPENAI_EMBED_API_KEY    # your OpenRouter key (sk-or-...)\n        sync: false" in demo
    demo_df = (ROOT / "deploy" / "demo" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY deploy/demo/start.sh" in demo_df
    start = (ROOT / "deploy" / "demo" / "start.sh").read_bytes()
    assert b"\r" not in start and b"memlayer.api:app" in start and b"${PORT:-7860}" in start

    render = (ROOT / "render.starter.yaml").read_text(encoding="utf-8")
    assert "mountPath: /data" in render
    assert "healthCheckPath: /health" in render
    assert "generateValue: true" in render

    railway_api = tomllib.loads((ROOT / "railway.toml").read_text(encoding="utf-8"))
    assert railway_api["build"]["dockerfilePath"] == "Dockerfile"
    assert railway_api["deploy"]["healthcheckPath"] == "/health"
    assert railway_api["deploy"]["numReplicas"] == 1

    railway_ui = tomllib.loads((ROOT / "railway.ui.toml").read_text(encoding="utf-8"))
    assert railway_ui["build"]["dockerfilePath"] == "Dockerfile.ui"
    assert railway_ui["deploy"]["healthcheckPath"] == "/_stcore/health"

    fly_api = tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))
    assert fly_api["mounts"]["destination"] == "/data"
    assert fly_api["http_service"]["internal_port"] == 8000
    assert fly_api["http_service"]["checks"][0]["path"] == "/health"

    fly_ui = tomllib.loads((ROOT / "fly.ui.toml").read_text(encoding="utf-8"))
    assert fly_ui["build"]["dockerfile"] == "Dockerfile.ui"
    assert fly_ui["http_service"]["internal_port"] == 8501
