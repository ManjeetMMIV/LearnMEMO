"""Offline unit tests for fact extraction parsing, slot hints, windowing, and filtering."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from memlayer.extract import ExtractedFact, ExtractionOutput, extract_facts
from memlayer.models import Turn
from tests.fakes import FakeLLM


def _contains_key(node: object, target_keys: set[str]) -> bool:
    if isinstance(node, dict):
        if any(k in target_keys for k in node):
            return True
        return any(_contains_key(v, target_keys) for v in node.values())
    if isinstance(node, list):
        return any(_contains_key(item, target_keys) for item in node)
    return False


def test_extracted_fact_normalization_and_strict_schema() -> None:
    fact = ExtractedFact(
        subject="  The User ",
        attribute="Home City!!",
        value=" Pune ",
        statement=" The user lives in Pune. ",
        category="biographical",
        importance=0.85,
    )
    assert fact.subject == "user"
    assert fact.attribute == "home_city"
    assert fact.value == "Pune"
    assert fact.statement == "The user lives in Pune."
    assert fact.confidence == 0.9
    assert fact.durability == "durable"
    assert fact.single_valued is True

    person_fact = ExtractedFact(
        subject=" Rahul ",
        attribute="relationship",
        value="brother",
        statement="Rahul is the user's brother.",
        category="relationship",
        importance=0.8,
    )
    assert person_fact.subject == "Rahul"

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            attribute="home_city",
            value="Pune",
            statement="The user lives in Pune.",
            category="biographical",
            importance=1.2,
        )

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            attribute="!!!",
            value="Pune",
            statement="The user lives in Pune.",
            category="biographical",
            importance=0.5,
        )

    schema = ExtractionOutput.model_json_schema()
    assert not _contains_key(schema, {"default", "minimum", "maximum"})


def test_extract_facts_skips_empty_or_assistant_only_turns() -> None:
    fake = FakeLLM()
    assert extract_facts([], llm=fake) == []
    assert (
        extract_facts(
            [Turn(user_id="u1", session_id="s1", role="assistant", content="How can I help?")],
            llm=fake,
        )
        == []
    )
    assert fake.raw_chat_calls == 0


def test_extract_facts_windows_turns_and_includes_slot_hints() -> None:
    captured: dict[str, str] = {}

    def responder(system: str, user: str, _schema: type[object]) -> ExtractionOutput:
        captured["system"] = system
        captured["user"] = user
        return ExtractionOutput(
            facts=[
                ExtractedFact(
                    subject="user",
                    attribute="home_city",
                    value="pune",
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

    fake = FakeLLM(json_responder=responder)
    turns = [
        {"role": "user", "content": "Old turn 1 should drop"},
        {"role": "assistant", "content": "Old turn 2 should drop"},
        {"role": "user", "content": "Context turn 3"},
        {"role": "assistant", "content": "Context turn 4"},
        {"role": "user", "content": "I moved to Pune."},
    ]

    facts = extract_facts(
        turns,
        existing_slots_hint=["home_city", "diet", "home_city"],
        llm=fake,
        context_window=3,
    )

    assert len(facts) == 1
    assert facts[0].attribute == "home_city"
    assert facts[0].is_correction is True
    assert "EXISTING_SLOTS: home_city, diet" in captured["user"]
    assert "Old turn 1" not in captured["user"]
    assert "Old turn 2" not in captured["user"]
    assert "Context turn 3" in captured["user"]
    assert "TARGET_TURNS" in captured["user"]
    assert "I moved to Pune." in captured["user"]


def test_extract_facts_filters_transient_and_low_confidence() -> None:
    payload = ExtractionOutput(
        facts=[
            ExtractedFact(
                subject="user",
                attribute="diet",
                value="vegetarian",
                statement="The user is vegetarian.",
                category="preference",
                importance=0.8,
                confidence=0.9,
                durability="durable",
                single_valued=True,
            ),
            ExtractedFact(
                subject="user",
                attribute="mood",
                value="tired",
                statement="The user feels tired today.",
                category="other",
                importance=0.2,
                confidence=0.95,
                durability="transient",
                single_valued=True,
            ),
            ExtractedFact(
                subject="user",
                attribute="likes_music",
                value="jazz",
                statement="The user might like jazz.",
                category="preference",
                importance=0.4,
                confidence=0.45,
                durability="durable",
                single_valued=False,
            ),
            ExtractedFact(
                subject="user",
                attribute="favourite_language",
                value="python",
                statement="The user likes Python.",
                category="skill",
                importance=0.7,
                confidence=0.6,
                durability="durable",
                single_valued=True,
            ),
        ]
    )

    fake_default = FakeLLM(json_responses=[payload])
    kept_default = extract_facts(
        [{"role": "user", "content": "I'm vegetarian and tired today."}],
        llm=fake_default,
        confidence_threshold=0.6,
    )
    assert [f.attribute for f in kept_default] == ["diet", "favourite_language"]

    fake_strict = FakeLLM(json_responses=[payload])
    kept_strict = extract_facts(
        [{"role": "user", "content": "I'm vegetarian and tired today."}],
        llm=fake_strict,
        confidence_threshold=0.85,
    )
    assert [f.attribute for f in kept_strict] == ["diet"]


def test_extract_facts_deduplicates_and_uses_env_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXTRACT_CONFIDENCE_THRESHOLD", "0.8")
    payload = ExtractionOutput(
        facts=[
            ExtractedFact(
                subject="user",
                attribute="likes_drink",
                value="Coffee",
                statement="The user likes coffee.",
                category="preference",
                importance=0.6,
                confidence=0.82,
                single_valued=False,
            ),
            ExtractedFact(
                subject="user",
                attribute="likes_drink",
                value="coffee",
                statement="The user enjoys coffee.",
                category="preference",
                importance=0.6,
                confidence=0.94,
                single_valued=False,
            ),
            ExtractedFact(
                subject="user",
                attribute="hobby",
                value="cycling",
                statement="The user goes cycling.",
                category="preference",
                importance=0.5,
                confidence=0.75,
                single_valued=False,
            ),
        ]
    )
    fake = FakeLLM(json_responses=[payload])
    facts = extract_facts([{"role": "user", "content": "I love coffee."}], llm=fake)
    assert len(facts) == 1
    assert facts[0].attribute == "likes_drink"
    assert facts[0].confidence == 0.94
