"""Conversation fact extraction pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from memlayer.config import get_settings
from memlayer.llm import LLM, LLMProtocol
from memlayer.models import ExtractedFact, ExtractionOutput, Turn

__all__ = ["ExtractedFact", "ExtractionOutput", "extract_facts"]

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "extract.txt"
_MAX_SLOT_HINTS = 50


@dataclass(frozen=True)
class _TurnView:
    role: str
    content: str


@lru_cache(maxsize=1)
def load_extract_prompt() -> str:
    """Load the extraction system prompt from disk."""
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


def _coerce_turns(turns: Sequence[Turn | Mapping[str, Any]]) -> list[_TurnView]:
    normalized: list[_TurnView] = []
    for item in turns:
        if isinstance(item, Turn):
            role = item.role
            content = item.content
        elif isinstance(item, Mapping):
            role = str(item["role"]).strip().lower()
            content = str(item["content"])
        else:
            raise TypeError(
                f"Expected Turn or mapping with role/content, got {type(item).__name__}"
            )
        if content.strip():
            normalized.append(_TurnView(role=role, content=content.strip()))
    return normalized


def _split_context_and_target(turns: list[_TurnView]) -> tuple[list[_TurnView], list[_TurnView]]:
    last_user_idx = -1
    for idx in range(len(turns) - 1, -1, -1):
        if turns[idx].role == "user":
            last_user_idx = idx
            break

    if last_user_idx < 0:
        return [], []

    target_start = last_user_idx
    while target_start > 0 and turns[target_start - 1].role == "user":
        target_start -= 1

    return turns[:target_start], turns[target_start:]


def _format_turns(turns: Sequence[_TurnView]) -> str:
    if not turns:
        return "(none)"
    return "\n".join(f"{t.role}: {t.content}" for t in turns)


def _format_slot_hints(existing_slots_hint: Sequence[str] | None) -> str:
    if not existing_slots_hint:
        return "(none yet)"
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in existing_slots_hint:
        slot = str(raw).strip()
        if slot and slot not in seen:
            seen.add(slot)
            ordered.append(slot)
        if len(ordered) >= _MAX_SLOT_HINTS:
            break
    return ", ".join(ordered) if ordered else "(none yet)"


def _build_user_prompt(
    prior_turns: Sequence[_TurnView],
    target_turns: Sequence[_TurnView],
    existing_slots_hint: Sequence[str] | None,
) -> str:
    return (
        "PRIOR_CONTEXT (for reference only — NEVER extract facts solely from here):\n"
        f"{_format_turns(prior_turns)}\n\n"
        f"EXISTING_SLOTS: {_format_slot_hints(existing_slots_hint)}\n"
        "(Only reuse an existing slot if a NEW fact in TARGET_TURNS matches that exact concept; "
        "otherwise create a new descriptive snake_case slot.)\n\n"
        "TARGET_TURNS (extract durable facts stated or confirmed ONLY here):\n"
        f"{_format_turns(target_turns)}"
    )


def _filter_and_dedupe(
    facts: Sequence[ExtractedFact],
    *,
    confidence_threshold: float,
) -> list[ExtractedFact]:
    best_by_key: dict[tuple[str, str, str], ExtractedFact] = {}
    ordered_keys: list[tuple[str, str, str]] = []

    for fact in facts:
        if fact.durability != "durable":
            continue
        if fact.confidence < confidence_threshold:
            continue
        key = (fact.subject.lower(), fact.attribute, fact.value.lower())
        existing = best_by_key.get(key)
        if existing is None:
            best_by_key[key] = fact
            ordered_keys.append(key)
        elif fact.confidence > existing.confidence:
            best_by_key[key] = fact

    return [best_by_key[k] for k in ordered_keys]


def extract_facts(
    turns: Sequence[Turn | Mapping[str, Any]],
    existing_slots_hint: Sequence[str] | None = None,
    *,
    llm: LLMProtocol | None = None,
    confidence_threshold: float | None = None,
    context_window: int | None = None,
) -> list[ExtractedFact]:
    """Extract durable, atomic candidate facts from the newest user turn(s).

    Args:
        turns: Conversation history up to the latest exchange.
        existing_slots_hint: Existing attribute slot names so the LLM reuses canonical names.
        llm: Optional LLM instance (defaults to :class:`memlayer.llm.LLM`).
        confidence_threshold: Minimum confidence required to retain a fact (defaults to config).
        context_window: Maximum trailing turns included in the prompt (defaults to config).
    """
    settings = (
        get_settings()
        if (llm is None or confidence_threshold is None or context_window is None)
        else None
    )
    resolved_threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.extract_confidence_threshold  # type: ignore[union-attr]
    )
    resolved_window = (
        context_window
        if context_window is not None
        else settings.extract_context_window  # type: ignore[union-attr]
    )
    if resolved_window < 1:
        raise ValueError(f"context_window must be >= 1, got {resolved_window}")
    if not 0.0 <= resolved_threshold <= 1.0:
        raise ValueError(f"confidence_threshold must be in [0.0, 1.0], got {resolved_threshold}")

    coerced = _coerce_turns(turns)
    if not coerced:
        return []

    windowed = coerced[-resolved_window:]
    prior_turns, target_turns = _split_context_and_target(windowed)
    if not target_turns:
        return []

    active_llm: LLMProtocol = llm if llm is not None else LLM(settings)
    system_prompt = load_extract_prompt()
    user_prompt = _build_user_prompt(prior_turns, target_turns, existing_slots_hint)
    result = active_llm.chat_json(system_prompt, user_prompt, ExtractionOutput)
    return _filter_and_dedupe(result.facts, confidence_threshold=resolved_threshold)
