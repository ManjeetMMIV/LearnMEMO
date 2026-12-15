"""Offline tests for conflict/staleness reconciliation, history chains, and ingest."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from memlayer.models import ExtractedFact, ExtractionOutput, MemoryCreate, ReconcileDecision
from memlayer.reconcile import format_history_chain, get_memory_chain, ingest
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM


@pytest.fixture
def env(tmp_path: Path) -> tuple[MemoryStore, NumpyIndex]:
    store = MemoryStore(tmp_path / "reconcile.db")
    index = NumpyIndex(store)
    try:
        yield store, index
    finally:
        store.close()


def _fact(
    attribute: str,
    value: str,
    statement: str,
    *,
    subject: str = "user",
    category: str = "biographical",
    importance: float = 0.85,
    confidence: float = 0.9,
    is_correction: bool = False,
    single_valued: bool = True,
) -> ExtractedFact:
    return ExtractedFact(
        subject=subject,
        attribute=attribute,
        value=value,
        statement=statement,
        category=category,  # type: ignore[arg-type]
        importance=importance,
        confidence=confidence,
        is_correction=is_correction,
        durability="durable",
        single_valued=single_valued,
    )


def test_supersede_mumbai_to_pune_fast_path_and_history_chain(
    env: tuple[MemoryStore, NumpyIndex],
) -> None:
    store, index = env
    t1 = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)

    fake = FakeLLM(
        embed_dim=32,
        json_responses=[
            ExtractionOutput(
                facts=[
                    _fact("home_city", "Mumbai", "The user lives in Mumbai.", single_valued=True)
                ]
            ),
            ExtractionOutput(
                facts=[
                    _fact(
                        "home_city",
                        "Pune",
                        "The user moved to Pune.",
                        is_correction=True,
                        single_valued=True,
                    )
                ]
            ),
        ],
    )

    res1 = ingest(
        "u1",
        "s1",
        [{"role": "user", "content": "I live in Mumbai."}],
        timestamp=t1,
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert res1.turns_stored == 1
    assert [a.action for a in res1.actions] == ["ADD"]

    res2 = ingest(
        "u1",
        "s2",
        [{"role": "user", "content": "I moved to Pune."}],
        timestamp=t2,
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert [a.action for a in res2.actions] == ["SUPERSEDE"]
    # Fast-path supersession makes no LLM reconcile call (only the 2 extract calls)
    assert fake.raw_chat_calls == 2

    active = store.list_memories("u1", status="active")
    superseded = store.list_memories("u1", status="superseded")
    assert len(active) == 1
    assert active[0].value == "Pune"
    assert active[0].valid_from == t2
    assert len(superseded) == 1
    assert superseded[0].value == "Mumbai"
    assert superseded[0].valid_to == t2
    assert superseded[0].superseded_by == active[0].id

    # Vector index returns Pune only (Mumbai removed)
    q_vec = fake.embed(["Where does the user live?"])[0]
    hits = index.search("u1", q_vec, k=5)
    assert [h.memory_id for h in hits] == [active[0].id]

    # History chain shows both Mumbai and Pune
    chain = get_memory_chain(store, "u1", active[0].id)
    assert [link.memory.value for link in chain] == ["Mumbai", "Pune"]
    assert [ev.event for ev in chain[0].events] == ["ADD", "SUPERSEDE"]
    assert chain[0].events[1].old_value == "Mumbai"
    assert chain[0].events[1].new_value == "Pune"

    rendered = format_history_chain(store, "u1", active[0].id)
    assert "Mumbai" in rendered
    assert "Pune" in rendered
    assert "SUPERSEDE" in rendered


def test_duplicate_fact_results_in_single_memory_noop(
    env: tuple[MemoryStore, NumpyIndex],
) -> None:
    store, index = env
    t1 = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 15, 9, 0, tzinfo=UTC)

    fake = FakeLLM(
        embed_dim=16,
        json_responses=[
            ExtractionOutput(
                facts=[_fact("home_city", "Mumbai", "The user lives in Mumbai.", confidence=0.85)]
            ),
            ExtractionOutput(
                facts=[_fact("home_city", "mumbai.", "The user lives in Mumbai.", confidence=0.9)]
            ),
        ],
    )

    ingest(
        "u1",
        "s1",
        [{"role": "user", "content": "I live in Mumbai"}],
        timestamp=t1,
        store=store,
        vector_index=index,
        llm=fake,
    )
    res2 = ingest(
        "u1",
        "s2",
        [{"role": "user", "content": "Yep, I live in Mumbai."}],
        timestamp=t2,
        store=store,
        vector_index=index,
        llm=fake,
    )

    assert [a.action for a in res2.actions] == ["NOOP"]
    assert fake.raw_chat_calls == 2  # fast-path NOOP, no reconcile LLM call
    all_mems = store.list_memories("u1")
    assert len(all_mems) == 1
    assert all_mems[0].confidence == pytest.approx(0.95)
    assert all_mems[0].last_accessed_at == t2


def test_multi_valued_slot_keeps_both_active(
    env: tuple[MemoryStore, NumpyIndex],
) -> None:
    store, index = env

    def responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            if "biryani" in user.lower():
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "likes_food",
                            "biryani",
                            "The user likes biryani.",
                            category="preference",
                            single_valued=False,
                        )
                    ]
                )
            return ExtractionOutput(
                facts=[
                    _fact(
                        "likes_food",
                        "dosa",
                        "The user likes dosa.",
                        category="preference",
                        single_valued=False,
                    )
                ]
            )
        return ReconcileDecision(
            action="ADD",
            target_id=None,
            updated_value=None,
            updated_statement=None,
            reason="likes_food is multi-valued; dosa is a distinct liked food.",
        )

    fake = FakeLLM(embed_dim=16, json_responder=responder)
    ingest(
        "u1",
        "s1",
        [{"role": "user", "content": "I love biryani."}],
        store=store,
        vector_index=index,
        llm=fake,
    )
    res2 = ingest(
        "u1",
        "s2",
        [{"role": "user", "content": "I also love dosa."}],
        store=store,
        vector_index=index,
        llm=fake,
    )

    assert [a.action for a in res2.actions] == ["ADD"]
    active = store.find_by_slot("u1", "user", "likes_food", status="active")
    assert {m.value for m in active} == {"biryani", "dosa"}


def test_update_refinement_and_reembed(env: tuple[MemoryStore, NumpyIndex]) -> None:
    store, index = env
    t1 = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 11, 10, 0, tzinfo=UTC)

    def responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            if "Baner" in user:
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "home_city",
                            "Baner, Pune",
                            "The user lives in Baner, Pune.",
                            is_correction=False,
                            single_valued=True,
                        )
                    ]
                )
            return ExtractionOutput(
                facts=[
                    _fact(
                        "home_city",
                        "Pune",
                        "The user lives in Pune.",
                        is_correction=False,
                        single_valued=True,
                    )
                ]
            )
        # ReconcileDecision
        target_line = [ln for ln in user.splitlines() if "id=" in ln][0]
        target_id = target_line.split("id=")[1].split(" ")[0]
        return ReconcileDecision(
            action="UPDATE",
            target_id=target_id,
            updated_value="Baner, Pune",
            updated_statement="The user lives in Baner, Pune.",
            reason="Adds neighborhood detail to existing Pune residence.",
        )

    fake = FakeLLM(embed_dim=16, json_responder=responder)
    r1 = ingest(
        "u1",
        "s1",
        [{"role": "user", "content": "I live in Pune."}],
        timestamp=t1,
        store=store,
        vector_index=index,
        llm=fake,
    )
    mem_id = r1.actions[0].memory_id
    assert mem_id is not None

    r2 = ingest(
        "u1",
        "s2",
        [{"role": "user", "content": "Specifically, I'm in Baner, Pune."}],
        timestamp=t2,
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert [a.action for a in r2.actions] == ["UPDATE"]
    assert r2.actions[0].memory_id == mem_id

    updated = store.get_memory("u1", mem_id)
    assert updated.value == "Baner, Pune"
    assert updated.statement == "The user lives in Baner, Pune."
    expected_vec = fake.embed(["The user lives in Baner, Pune."])[0]
    assert updated.embedding is not None
    assert pytest.approx(expected_vec.tolist(), abs=1e-5) == updated.embedding

    history = store.get_history("u1", mem_id)
    assert [e.event for e in history] == ["ADD", "UPDATE"]
    assert history[1].old_value == "Pune"
    assert history[1].new_value == "Baner, Pune"


def test_delete_retraction_and_noop_when_absent(
    env: tuple[MemoryStore, NumpyIndex],
) -> None:
    store, index = env

    def responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            if "9876543210" in user:
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "phone_number",
                            "9876543210",
                            "The user's phone number is 9876543210.",
                            single_valued=True,
                        )
                    ]
                )
            if "passport" in user.lower():
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "passport_number",
                            "RETRACTED",
                            "The user wants their passport number forgotten.",
                            is_correction=True,
                            single_valued=True,
                        )
                    ]
                )
            return ExtractionOutput(
                facts=[
                    _fact(
                        "phone_number",
                        "RETRACTED",
                        "The user asked to forget their phone number.",
                        is_correction=True,
                        single_valued=True,
                    )
                ]
            )
        target_line = [ln for ln in user.splitlines() if "id=" in ln][0]
        target_id = target_line.split("id=")[1].split(" ")[0]
        return ReconcileDecision(
            action="DELETE",
            target_id=target_id,
            updated_value=None,
            updated_statement=None,
            reason="User explicitly asked to forget their phone number.",
        )

    fake = FakeLLM(embed_dim=16, json_responder=responder)
    r1 = ingest(
        "u1",
        "s1",
        [{"role": "user", "content": "My phone number is 9876543210."}],
        store=store,
        vector_index=index,
        llm=fake,
    )
    phone_id = r1.actions[0].memory_id
    assert phone_id is not None

    r2 = ingest(
        "u1",
        "s2",
        [{"role": "user", "content": "Forget my phone number."}],
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert [a.action for a in r2.actions] == ["DELETE"]
    deleted = store.get_memory("u1", phone_id)
    assert deleted.status == "deleted"
    assert [e.event for e in store.get_history("u1", phone_id)] == ["ADD", "DELETE"]
    assert index.search("u1", fake.embed(["phone number"])[0], k=5) == []

    # Retraction with no matching memory -> NOOP, never inserts a RETRACTED row
    r3 = ingest(
        "u1",
        "s3",
        [{"role": "user", "content": "Forget my passport number."}],
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert [a.action for a in r3.actions] == ["NOOP"]
    assert len(store.list_memories("u1")) == 1


def test_correction_chain_a_b_c(env: tuple[MemoryStore, NumpyIndex]) -> None:
    store, index = env
    t1 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)

    fake = FakeLLM(
        embed_dim=16,
        json_responses=[
            ExtractionOutput(
                facts=[
                    _fact(
                        "brother_name",
                        "Rohan",
                        "The user's brother is named Rohan.",
                        category="relationship",
                        single_valued=True,
                    )
                ]
            ),
            ExtractionOutput(
                facts=[
                    _fact(
                        "brother_name",
                        "Rahul",
                        "The user's brother is named Rahul.",
                        category="relationship",
                        is_correction=True,
                        single_valued=True,
                    )
                ]
            ),
            ExtractionOutput(
                facts=[
                    _fact(
                        "brother_name",
                        "Rahul Sharma",
                        "The user's brother's full name is Rahul Sharma.",
                        category="relationship",
                        is_correction=True,
                        single_valued=True,
                    )
                ]
            ),
        ],
    )

    r1 = ingest(
        "u1",
        "s1",
        [{"role": "user", "content": "My brother is Rohan."}],
        timestamp=t1,
        store=store,
        vector_index=index,
        llm=fake,
    )
    r2 = ingest(
        "u1",
        "s2",
        [{"role": "user", "content": "Actually it's Rahul, not Rohan."}],
        timestamp=t2,
        store=store,
        vector_index=index,
        llm=fake,
    )
    r3 = ingest(
        "u1",
        "s3",
        [{"role": "user", "content": "His full name is Rahul Sharma."}],
        timestamp=t3,
        store=store,
        vector_index=index,
        llm=fake,
    )

    id_a = r1.actions[0].memory_id
    id_b = r2.actions[0].memory_id
    id_c = r3.actions[0].memory_id
    assert id_a and id_b and id_c

    assert store.get_memory("u1", id_a).superseded_by == id_b
    assert store.get_memory("u1", id_b).superseded_by == id_c
    assert store.get_memory("u1", id_c).status == "active"

    chain = get_memory_chain(store, "u1", id_c)
    assert [link.memory.value for link in chain] == ["Rohan", "Rahul", "Rahul Sharma"]
    assert [link.memory.status for link in chain] == ["superseded", "superseded", "active"]

    printed = format_history_chain(store, "u1", id_a)
    assert "Rohan" in printed and "Rahul" in printed and "Rahul Sharma" in printed


def test_out_of_order_older_fact_does_not_supersede_newer(
    env: tuple[MemoryStore, NumpyIndex],
) -> None:
    store, index = env
    newer_ts = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    older_ts = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)

    fake = FakeLLM(
        embed_dim=16,
        json_responses=[
            ExtractionOutput(
                facts=[_fact("home_city", "Pune", "The user lives in Pune.", single_valued=True)]
            ),
            ExtractionOutput(
                facts=[
                    _fact("home_city", "Mumbai", "The user lives in Mumbai.", single_valued=True)
                ]
            ),
        ],
    )

    r_new = ingest(
        "u1",
        "s_feb",
        [{"role": "user", "content": "I live in Pune."}],
        timestamp=newer_ts,
        store=store,
        vector_index=index,
        llm=fake,
    )
    pune_id = r_new.actions[0].memory_id
    assert pune_id is not None

    r_old = ingest(
        "u1",
        "s_jan",
        [{"role": "user", "content": "I live in Mumbai."}],
        timestamp=older_ts,
        store=store,
        vector_index=index,
        llm=fake,
    )
    assert [a.action for a in r_old.actions] == ["NOOP"]

    # Newer fact (Pune) MUST remain active and un-superseded
    pune = store.get_memory("u1", pune_id)
    assert pune.status == "active"
    assert pune.valid_to is None
    assert pune.superseded_by is None

    active = store.list_memories("u1", status="active")
    assert [m.value for m in active] == ["Pune"]

    # Older fact is recorded in superseded history pointing to Pune
    superseded = store.list_memories("u1", status="superseded")
    assert len(superseded) == 1
    assert superseded[0].value == "Mumbai"
    assert superseded[0].valid_from == older_ts
    assert superseded[0].valid_to == newer_ts
    assert superseded[0].superseded_by == pune_id


def test_multi_exchange_ingest_and_namespace_isolation_and_bad_target_fallback(
    env: tuple[MemoryStore, NumpyIndex],
) -> None:
    store, index = env

    # Seed user_b with identical slot and vector
    def b_responder(_sys: str, _user: str, _schema: type[BaseModel]) -> BaseModel:
        return ExtractionOutput(
            facts=[_fact("home_city", "Chennai", "User B lives in Chennai.", single_valued=True)]
        )

    ingest(
        "user_b",
        "sb",
        [{"role": "user", "content": "I live in Chennai."}],
        store=store,
        vector_index=index,
        llm=FakeLLM(embed_dim=16, json_responder=b_responder),
    )
    user_b_mem = store.list_memories("user_b")[0]

    # Multi-turn session for user_a + hallucinated foreign target_id defense
    def a_responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            target = user.split("TARGET_TURNS", 1)[-1]
            if "Mumbai" in target:
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "home_city",
                            "Mumbai",
                            "User A lives in Mumbai.",
                            single_valued=True,
                        )
                    ]
                )
            if "biryani" in target:
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "likes_food",
                            "biryani",
                            "User A likes biryani.",
                            category="preference",
                            single_valued=False,
                        )
                    ]
                )
            return ExtractionOutput(
                facts=[
                    _fact(
                        "likes_food",
                        "dosa",
                        "User A likes dosa.",
                        category="preference",
                        single_valued=False,
                    )
                ]
            )
        # Attempt to return user_b's ID as target_id -> must be rejected safely!
        return ReconcileDecision(
            action="SUPERSEDE",
            target_id=user_b_mem.id,
            updated_value=None,
            updated_statement=None,
            reason="Invalid foreign target_id test",
        )

    fake_a = FakeLLM(embed_dim=16, json_responder=a_responder)
    res = ingest(
        "user_a",
        "sa",
        [
            {"role": "user", "content": "I live in Mumbai."},
            {"role": "assistant", "content": "Nice city!"},
            {"role": "user", "content": "I like biryani."},
            {"role": "assistant", "content": "Yum!"},
            {"role": "user", "content": "I also like dosa."},
        ],
        store=store,
        vector_index=index,
        llm=fake_a,
    )
    assert res.turns_stored == 5
    assert res.extracted_count == 3
    assert [a.action for a in res.actions] == ["ADD", "ADD", "ADD"]
    assert store.get_memory("user_b", user_b_mem.id).status == "active"
    assert store.get_memory("user_b", user_b_mem.id).value == "Chennai"


def test_update_guards_prevent_cross_slot_overwrite_and_shrink_and_allow_none_negation(
    env: tuple[MemoryStore, NumpyIndex],
) -> None:
    store, index = env

    def responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            target = user.split("TARGET_TURNS", 1)[-1].lower()
            if "8 km" in target:
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "commute_distance",
                            "8 km",
                            (
                                "The user cycles 8 km each way to the office "
                                "unless there is heavy ice."
                            ),
                            single_valued=True,
                        )
                    ]
                )
            if "cycling" in target:
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "commute_method",
                            "cycling",
                            "The user commutes by cycling.",
                            single_valued=True,
                        )
                    ]
                )
            if "pet" in target:
                return ExtractionOutput(
                    facts=[
                        _fact(
                            "pet",
                            "milo",
                            "The user has a pet named Milo.",
                            single_valued=True,
                        )
                    ]
                )
            return ExtractionOutput(
                facts=[
                    _fact(
                        "alcohol_consumption",
                        "none",
                        "The user quit alcohol completely.",
                        single_valued=True,
                    )
                ]
            )
        target_line = [ln for ln in user.splitlines() if "id=" in ln][0]
        target_id = target_line.split("id=")[1].split(" ")[0]
        if "commute_method" in user:
            return ReconcileDecision(
                action="UPDATE",
                target_id=target_id,
                updated_value="cycling",
                updated_statement="The user commutes by cycling.",
                reason="Bad cross-attribute update",
            )
        return ReconcileDecision(
            action="UPDATE",
            target_id=target_id,
            updated_value="milo",
            updated_statement="The user has a pet named Milo.",
            reason="Shrinking update",
        )

    fake = FakeLLM(embed_dim=16, json_responder=responder)
    ingest(
        "u1",
        "s1",
        [
            {"role": "user", "content": "I cycle 8 km each way unless icy."},
            {"role": "assistant", "content": "Nice commute!"},
            {"role": "user", "content": "Yes, cycling works well."},
            {"role": "assistant", "content": "Great!"},
            {"role": "user", "content": "I quit alcohol completely."},
        ],
        store=store,
        vector_index=index,
        llm=fake,
        similarity_threshold=-1.0,
    )
    by_attr = {m.attribute: m for m in store.list_memories("u1", status="active")}
    assert by_attr["commute_distance"].value == "8 km"
    assert by_attr["commute_method"].value == "cycling"
    assert by_attr["alcohol_consumption"].value == "none"

    # Seed richer pet memory directly, then verify non-correction subset becomes NOOP
    rich_pet = store.add_memory(
        "u1",
        MemoryCreate(
            subject="user",
            attribute="pet",
            value="retired racing greyhound named milo",
            statement="The user adopted a retired racing greyhound named Milo.",
            category="biographical",
            importance=0.8,
            confidence=0.9,
            embedding=fake.embed(
                ["The user adopted a retired racing greyhound named Milo."]
            )[0].tolist(),
        ),
    )
    assert rich_pet.value == "retired racing greyhound named milo"
    res_pet = ingest(
        "u1",
        "s2",
        [{"role": "user", "content": "Taking my pet Milo out."}],
        store=store,
        vector_index=index,
        llm=fake,
        similarity_threshold=-1.0,
    )
    assert [a.action for a in res_pet.actions] == ["NOOP"]
    assert store.get_memory("u1", rich_pet.id).value == "retired racing greyhound named milo"
