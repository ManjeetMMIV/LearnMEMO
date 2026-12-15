"""Live end-to-end tests for Phase 3 reconciliation and ingest pipeline."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from memlayer.config import get_settings
from memlayer.llm import LLM
from memlayer.reconcile import format_history_chain, ingest
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex


@pytest.mark.live
def test_live_reconcile_supersede_multivalued_and_delete(tmp_path: Path) -> None:
    cfg = get_settings()
    if not cfg.openai_api_key:
        pytest.fail("OPENAI_API_KEY must be set in .env to run live tests.")
    if not cfg.openai_chat_model:
        pytest.fail("OPENAI_CHAT_MODEL must be set in .env to run live tests.")
    if not cfg.openai_embed_model:
        pytest.fail("OPENAI_EMBED_MODEL must be set in .env to run live tests.")

    llm = LLM(cfg, cache_dir=tmp_path / "cache")
    store = MemoryStore(tmp_path / "live_reconcile.db")
    index = NumpyIndex(store)
    try:
        t1 = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
        t2 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)

        ingest(
            "live_u1",
            "s1",
            [{"role": "user", "content": "I live in Mumbai and my phone number is 9876543210."}],
            timestamp=t1,
            store=store,
            vector_index=index,
            llm=llm,
        )
        ingest(
            "live_u1",
            "s2",
            [{"role": "user", "content": "I moved to Pune last week."}],
            timestamp=t2,
            store=store,
            vector_index=index,
            llm=llm,
        )

        active_cities = store.find_by_slot("live_u1", "user", "home_city", status="active")
        assert len(active_cities) == 1
        assert "pune" in active_cities[0].value.lower()
        assert "Mumbai" in format_history_chain(store, "live_u1", active_cities[0].id)

        ingest(
            "live_u1",
            "s3",
            [{"role": "user", "content": "Forget my phone number please."}],
            timestamp=t2,
            store=store,
            vector_index=index,
            llm=llm,
        )
        assert store.find_by_slot("live_u1", "user", "phone_number", status="active") == []
    finally:
        store.close()
