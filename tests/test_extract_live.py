"""Live few-shot evaluation suite for Phase 2 fact extraction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from memlayer.config import get_settings
from memlayer.extract import ExtractedFact, extract_facts
from memlayer.llm import LLM


@dataclass(frozen=True)
class ExtractionCase:
    name: str
    turns: list[dict[str, str]]
    slots_hint: list[str]
    check: Callable[[list[ExtractedFact]], tuple[bool, str]]


def _check_preference(facts: list[ExtractedFact]) -> tuple[bool, str]:
    joined = " ".join(f"{f.attribute} {f.value} {f.statement}".lower() for f in facts)
    ok = len(facts) >= 2 and "coffee" in joined and "python" in joined
    return ok, f"got {len(facts)} facts: {joined}"


def _check_change_move(facts: list[ExtractedFact]) -> tuple[bool, str]:
    matches = [f for f in facts if f.attribute == "home_city" and "pune" in f.value.lower()]
    ok = bool(matches) and matches[0].is_correction and matches[0].single_valued
    return ok, f"facts={[(f.attribute, f.value, f.is_correction) for f in facts]}"


def _check_correction(facts: list[ExtractedFact]) -> tuple[bool, str]:
    matches = [
        f
        for f in facts
        if "rahul" in f.value.lower() or "rahul" in f.statement.lower()
    ]
    ok = bool(matches) and any(f.is_correction for f in matches)
    return ok, f"facts={[(f.attribute, f.value, f.is_correction) for f in facts]}"


def _check_negation(facts: list[ExtractedFact]) -> tuple[bool, str]:
    joined = " ".join(f"{f.attribute} {f.value} {f.statement}".lower() for f in facts)
    ok = (
        len(facts) >= 1
        and any(f.is_correction for f in facts)
        and ("diet" in joined or "meat" in joined or "vegetarian" in joined)
    )
    return ok, f"facts={[(f.attribute, f.value, f.is_correction) for f in facts]}"


def _check_empty(facts: list[ExtractedFact]) -> tuple[bool, str]:
    return len(facts) == 0, f"expected empty, got {[(f.attribute, f.value) for f in facts]}"


def _check_compound(facts: list[ExtractedFact]) -> tuple[bool, str]:
    joined = " ".join(f"{f.attribute} {f.value} {f.statement}".lower() for f in facts)
    ok = len(facts) >= 2 and "razorpay" in joined and "bengaluru" in joined
    return ok, f"got {len(facts)} facts: {[(f.attribute, f.value) for f in facts]}"


def _check_third_party(facts: list[ExtractedFact]) -> tuple[bool, str]:
    ok = any(
        f.subject.lower() != "user" and "priya" in (f.subject + " " + f.statement).lower()
        for f in facts
    )
    return ok, f"facts={[(f.subject, f.attribute, f.value) for f in facts]}"


LIVE_CASES: list[ExtractionCase] = [
    ExtractionCase(
        name="preference",
        turns=[
            {
                "role": "user",
                "content": "I love drinking black filter coffee and prefer Python over Java.",
            }
        ],
        slots_hint=["likes_drink", "favourite_language"],
        check=_check_preference,
    ),
    ExtractionCase(
        name="change_move",
        turns=[{"role": "user", "content": "I moved to Pune last week."}],
        slots_hint=["home_city", "employer"],
        check=_check_change_move,
    ),
    ExtractionCase(
        name="explicit_correction",
        turns=[
            {"role": "assistant", "content": "I noted that your brother's name is Rohan."},
            {"role": "user", "content": "Actually it's Rahul, not Rohan."},
        ],
        slots_hint=["brother_name"],
        check=_check_correction,
    ),
    ExtractionCase(
        name="negation",
        turns=[{"role": "user", "content": "I don't eat meat anymore."}],
        slots_hint=["diet"],
        check=_check_negation,
    ),
    ExtractionCase(
        name="small_talk",
        turns=[{"role": "user", "content": "Hey there! Nice weather today, how are you?"}],
        slots_hint=[],
        check=_check_empty,
    ),
    ExtractionCase(
        name="question_only",
        turns=[{"role": "user", "content": "How does SQLite indexing work under the hood?"}],
        slots_hint=[],
        check=_check_empty,
    ),
    ExtractionCase(
        name="rejected_assistant_proposal",
        turns=[
            {
                "role": "assistant",
                "content": "Should I add a weekly Sunday meal-prep session to your plan?",
            },
            {"role": "user", "content": "No thanks, don't add that."},
        ],
        slots_hint=["upcoming_plan"],
        check=_check_empty,
    ),
    ExtractionCase(
        name="transient_state",
        turns=[{"role": "user", "content": "Ugh, I'm so tired today and stuck in traffic."}],
        slots_hint=[],
        check=_check_empty,
    ),
    ExtractionCase(
        name="compound_split",
        turns=[
            {
                "role": "user",
                "content": "I work at Razorpay as a backend engineer and live in Bengaluru.",
            }
        ],
        slots_hint=["employer", "job_title", "home_city"],
        check=_check_compound,
    ),
    ExtractionCase(
        name="third_party_subject",
        turns=[
            {
                "role": "user",
                "content": "My sister Priya lives in Hyderabad and works as a pediatrician.",
            }
        ],
        slots_hint=["home_city"],
        check=_check_third_party,
    ),
]


@pytest.mark.live
def test_live_extraction_few_shot_suite(tmp_path: Path) -> None:
    cfg = get_settings()
    if not cfg.openai_api_key:
        pytest.fail("OPENAI_API_KEY must be set in .env to run live extraction tests.")
    if not cfg.openai_chat_model:
        pytest.fail("OPENAI_CHAT_MODEL must be set in .env to run live extraction tests.")

    llm = LLM(cfg, cache_dir=tmp_path)
    failures: list[str] = []
    passed = 0

    for case in LIVE_CASES:
        facts = extract_facts(case.turns, case.slots_hint, llm=llm)
        ok, detail = case.check(facts)
        if ok:
            passed += 1
        else:
            failures.append(f"{case.name}: {detail}")

    assert passed >= 9, (
        f"Live extraction passed {passed}/{len(LIVE_CASES)} cases (need >= 9). "
        f"Failures: {failures}"
    )
