"""Conflict/staleness reconciliation and end-to-end turn ingestion pipeline."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from memlayer.config import get_settings
from memlayer.extract import extract_facts
from memlayer.llm import LLM, LLMProtocol
from memlayer.models import (
    ExtractedFact,
    IngestAction,
    IngestResult,
    Memory,
    MemoryCreate,
    MemoryEvent,
    ReconcileDecision,
    Turn,
    ensure_utc,
    utc_now,
)
from memlayer.store import MemoryNotFoundError, MemoryStore
from memlayer.vector import NumpyIndex, VectorIndex

__all__ = [
    "HistoryLink",
    "format_history_chain",
    "get_memory_chain",
    "ingest",
    "load_reconcile_prompt",
    "reconcile_fact",
]

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "reconcile.txt"
_RETRACTION_VALUES = frozenset({"retracted", "deleted", "forgotten", "removed"})
_RETRACTION_PHRASES = (
    "asked to forget",
    "wants to forget",
    "requested to forget",
    "forget their",
    "forget my",
    "delete their",
    "delete my",
    "remove from memory",
    "retracted",
)


@dataclass(frozen=True)
class HistoryLink:
    """One memory node in a supersession chain paired with its audit events."""

    memory: Memory
    events: list[MemoryEvent]


@lru_cache(maxsize=1)
def load_reconcile_prompt() -> str:
    """Load the reconciliation system prompt from disk."""
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


def _normalize_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower()).rstrip(".!?;:")


def _is_retraction(fact: ExtractedFact) -> bool:
    norm_val = _normalize_value(fact.value)
    if norm_val in _RETRACTION_VALUES:
        return True
    stmt_lower = fact.statement.lower()
    return any(phrase in stmt_lower for phrase in _RETRACTION_PHRASES)


def _is_refinement(old_value: str, new_value: str, fact: ExtractedFact) -> bool:
    if fact.is_correction:
        return False
    old_norm = _normalize_value(old_value)
    new_norm = _normalize_value(new_value)
    if not old_norm or not new_norm or old_norm == new_norm:
        return False
    return old_norm in new_norm or new_norm in old_norm


def _resolve_vector_index(store: MemoryStore, vector_index: VectorIndex | None) -> VectorIndex:
    if vector_index is not None:
        store.attach_vector_index(vector_index)
        return vector_index
    if store.vector_indexes:
        return store.vector_indexes[0]
    return NumpyIndex(store)


def _gather_candidates(
    user_id: str,
    fact: ExtractedFact,
    fact_vec: np.ndarray,
    *,
    store: MemoryStore,
    vector_index: VectorIndex,
    top_k: int,
    similarity_threshold: float,
) -> tuple[list[Memory], list[Memory], dict[str, float]]:
    slot_matches = store.find_by_slot(user_id, fact.subject, fact.attribute, status="active")
    seen_ids: set[str] = {m.id for m in slot_matches}
    candidates = list(slot_matches)
    sim_by_id: dict[str, float] = {}

    hits = vector_index.search(user_id, fact_vec, k=top_k)
    for hit in hits:
        sim_by_id[hit.memory_id] = hit.score
        if hit.score < similarity_threshold or hit.memory_id in seen_ids:
            continue
        try:
            mem = store.get_memory(user_id, hit.memory_id)
        except MemoryNotFoundError:
            continue
        if mem.status != "active":
            continue
        seen_ids.add(mem.id)
        candidates.append(mem)

    return candidates, slot_matches, sim_by_id


def _format_reconcile_prompt(
    fact: ExtractedFact,
    candidates: Sequence[Memory],
    sim_by_id: Mapping[str, float],
) -> tuple[str, dict[str, str]]:
    lines = [
        "CANDIDATE_FACT:",
        f"  subject: {fact.subject}",
        f"  attribute: {fact.attribute}",
        f"  value: {fact.value}",
        f"  statement: {fact.statement}",
        f"  category: {fact.category}",
        f"  is_correction: {fact.is_correction}",
        f"  single_valued: {fact.single_valued}",
        "",
        "EXISTING_CANDIDATES:",
    ]
    # Use deterministic ordinal IDs (c1, c2, ...) in the prompt so identical inputs across fresh
    # runs produce identical prompt hashes and hit the LLM disk cache reliably.
    alias_to_id: dict[str, str] = {}
    for idx, mem in enumerate(candidates, start=1):
        alias = f"c{idx}"
        alias_to_id[alias] = mem.id
        sim = sim_by_id.get(mem.id)
        sim_str = f"{sim:.3f}" if sim is not None else "slot_match"
        lines.append(
            f"  - id={alias} | slot={mem.subject}.{mem.attribute} | "
            f"value={mem.value!r} | valid_from={mem.valid_from.isoformat()} | "
            f"similarity={sim_str} | statement={mem.statement!r}"
        )
    return "\n".join(lines), alias_to_id


def _decide_action(
    fact: ExtractedFact,
    candidates: Sequence[Memory],
    slot_matches: Sequence[Memory],
    sim_by_id: Mapping[str, float],
    *,
    llm: LLMProtocol,
) -> ReconcileDecision:
    retraction = _is_retraction(fact)
    fact_norm = _normalize_value(fact.value)

    if not candidates:
        if retraction:
            return ReconcileDecision(
                action="NOOP",
                reason="Retraction requested, but no matching active memory exists.",
            )
        return ReconcileDecision(
            action="ADD",
            reason="New fact with no matching active slot or vector candidates.",
        )

    # Fast path 1: matching slot value -> NOOP unless new statement adds significant detail
    new_stmt_tokens = set(_normalize_value(fact.statement).split())
    for mem in slot_matches:
        if _normalize_value(mem.value) == fact_norm:
            old_stmt_tokens = set(_normalize_value(mem.statement).split())
            if len(new_stmt_tokens - old_stmt_tokens) < 4:
                return ReconcileDecision(
                    action="NOOP",
                    target_id=mem.id,
                    reason=f"Same slot {fact.subject}.{fact.attribute} with matching value.",
                )

    # Fast path 2: single-valued slot conflict on a different value (skip retractions/refinements)
    if slot_matches and fact.single_valued and not retraction:
        newest = max(slot_matches, key=lambda m: (m.valid_from, m.updated_at))
        if (
            _normalize_value(newest.value) != fact_norm
            and not _is_refinement(newest.value, fact.value, fact)
        ):
            return ReconcileDecision(
                action="SUPERSEDE",
                target_id=newest.id,
                reason=(
                    f"Single-valued slot {fact.subject}.{fact.attribute} updated "
                    f"from {newest.value!r} to {fact.value!r}."
                ),
            )

    user_prompt, alias_to_id = _format_reconcile_prompt(fact, candidates, sim_by_id)
    decision = llm.chat_json(load_reconcile_prompt(), user_prompt, ReconcileDecision)
    if decision.target_id is not None and decision.target_id in alias_to_id:
        decision = decision.model_copy(update={"target_id": alias_to_id[decision.target_id]})
    return _validate_decision(decision, candidates, retraction=retraction, fact=fact)


def _validate_decision(
    decision: ReconcileDecision,
    candidates: Sequence[Memory],
    *,
    retraction: bool,
    fact: ExtractedFact | None = None,
) -> ReconcileDecision:
    candidate_ids = {c.id for c in candidates}
    action = decision.action
    target_id = decision.target_id

    if action == "ADD":
        if retraction:
            return ReconcileDecision(
                action="NOOP",
                reason="Retraction cannot be stored as a new active memory.",
            )
        return ReconcileDecision(action="ADD", target_id=None, reason=decision.reason)

    if target_id is None and len(candidates) == 1:
        target_id = candidates[0].id

    if target_id not in candidate_ids:
        if action in {"UPDATE", "SUPERSEDE"} and not retraction:
            return ReconcileDecision(
                action="ADD",
                target_id=None,
                reason=f"{decision.reason} (fallback ADD: invalid target_id)",
            )
        return ReconcileDecision(
            action="NOOP",
            target_id=None,
            reason=f"{decision.reason} (fallback NOOP: invalid target_id)",
        )

    target = next((c for c in candidates if c.id == target_id), None)
    if action == "UPDATE" and target is not None and fact is not None:
        old_val_norm = _normalize_value(target.value)
        cand_val_norm = _normalize_value(fact.value)
        upd_stmt_norm = _normalize_value(decision.updated_statement or fact.statement)
        old_stmt_norm = _normalize_value(target.statement)

        # Prevent cross-attribute UPDATE overwriting unrelated values (e.g. employer vs job_title)
        if (
            fact.attribute != target.attribute
            and old_val_norm not in cand_val_norm
            and cand_val_norm not in old_val_norm
            and old_val_norm not in upd_stmt_norm
        ):
            return ReconcileDecision(
                action="ADD",
                target_id=None,
                reason=(
                    f"{decision.reason} (converted UPDATE->ADD: "
                    f"distinct attributes {target.attribute} vs {fact.attribute})"
                ),
            )

        # Prevent non-correction UPDATE from shrinking an already richer existing memory
        if (
            not fact.is_correction
            and cand_val_norm
            and cand_val_norm in old_val_norm
            and len(upd_stmt_norm) < len(old_stmt_norm)
        ):
            return ReconcileDecision(
                action="NOOP",
                target_id=target.id,
                reason=f"{decision.reason} (NOOP: existing memory already holds fuller detail)",
            )

    return ReconcileDecision(
        action=action,
        target_id=target_id,
        updated_value=decision.updated_value,
        updated_statement=decision.updated_statement,
        reason=decision.reason,
    )


def _apply_decision(
    user_id: str,
    fact: ExtractedFact,
    fact_vec: np.ndarray,
    decision: ReconcileDecision,
    candidates_by_id: Mapping[str, Memory],
    *,
    ts: datetime,
    source_turn_id: str | None,
    store: MemoryStore,
    llm: LLMProtocol,
) -> IngestAction:
    action = decision.action

    if action == "ADD":
        created = store.add_memory(
            user_id,
            MemoryCreate(
                subject=fact.subject,
                attribute=fact.attribute,
                value=fact.value,
                statement=fact.statement,
                category=fact.category,
                importance=fact.importance,
                confidence=fact.confidence,
                embedding=fact_vec.tolist(),
                status="active",
                valid_from=ts,
                source_turn_id=source_turn_id,
                created_at=ts,
                updated_at=ts,
                last_accessed_at=ts,
            ),
            actor="llm",
            reason=decision.reason,
        )
        return IngestAction(
            action="ADD",
            fact=fact,
            memory_id=created.id,
            reason=decision.reason,
        )

    target = candidates_by_id.get(decision.target_id) if decision.target_id else None

    if action == "SUPERSEDE":
        assert target is not None
        if ts < target.valid_from:
            historical = store.add_memory(
                user_id,
                MemoryCreate(
                    subject=fact.subject,
                    attribute=fact.attribute,
                    value=fact.value,
                    statement=fact.statement,
                    category=fact.category,
                    importance=fact.importance,
                    confidence=fact.confidence,
                    embedding=fact_vec.tolist(),
                    status="superseded",
                    valid_from=ts,
                    valid_to=target.valid_from,
                    superseded_by=target.id,
                    source_turn_id=source_turn_id,
                    created_at=ts,
                    updated_at=target.valid_from,
                    last_accessed_at=ts,
                ),
                actor="llm",
                reason="Historical fact ingested out of order",
            )
            store.log_event(
                user_id,
                historical.id,
                "SUPERSEDE",
                old_value=fact.value,
                new_value=target.value,
                reason="Already superseded by newer active memory",
                actor="system",
                created_at=target.valid_from,
            )
            return IngestAction(
                action="NOOP",
                fact=fact,
                memory_id=historical.id,
                target_id=target.id,
                reason="Out-of-order older fact did not supersede newer active memory.",
            )

        new_mem = store.add_memory(
            user_id,
            MemoryCreate(
                subject=fact.subject,
                attribute=fact.attribute,
                value=fact.value,
                statement=fact.statement,
                category=fact.category,
                importance=fact.importance,
                confidence=fact.confidence,
                embedding=fact_vec.tolist(),
                status="active",
                valid_from=ts,
                source_turn_id=source_turn_id,
                created_at=ts,
                updated_at=ts,
                last_accessed_at=ts,
            ),
            actor="llm",
            reason=decision.reason,
        )
        store.set_status(
            user_id,
            target.id,
            "superseded",
            valid_to=ts,
            superseded_by=new_mem.id,
            updated_at=ts,
        )
        store.log_event(
            user_id,
            target.id,
            "SUPERSEDE",
            old_value=target.value,
            new_value=new_mem.value,
            reason=decision.reason,
            actor="llm",
            created_at=ts,
        )
        return IngestAction(
            action="SUPERSEDE",
            fact=fact,
            memory_id=new_mem.id,
            target_id=target.id,
            reason=decision.reason,
        )

    if action == "UPDATE":
        assert target is not None
        if ts < target.valid_from:
            return IngestAction(
                action="NOOP",
                fact=fact,
                target_id=target.id,
                reason="Out-of-order older fact did not update newer active memory.",
            )

        new_val = (decision.updated_value or fact.value).strip()
        new_stmt = (decision.updated_statement or fact.statement).strip()
        new_vec = fact_vec if new_stmt == fact.statement else llm.embed([new_stmt])[0]
        store.update_memory_fields(
            user_id,
            target.id,
            value=new_val,
            statement=new_stmt,
            embedding=new_vec.tolist(),
            confidence=max(target.confidence, fact.confidence),
            importance=max(target.importance, fact.importance),
            last_accessed_at=max(target.last_accessed_at, ts),
            updated_at=ts,
        )
        store.log_event(
            user_id,
            target.id,
            "UPDATE",
            old_value=target.value,
            new_value=new_val,
            reason=decision.reason,
            actor="llm",
            created_at=ts,
        )
        return IngestAction(
            action="UPDATE",
            fact=fact,
            memory_id=target.id,
            target_id=target.id,
            reason=decision.reason,
        )

    if action == "DELETE":
        assert target is not None
        if ts < target.valid_from:
            return IngestAction(
                action="NOOP",
                fact=fact,
                target_id=target.id,
                reason="Out-of-order older retraction did not delete newer active memory.",
            )
        store.set_status(
            user_id,
            target.id,
            "deleted",
            valid_to=ts,
            updated_at=ts,
        )
        store.log_event(
            user_id,
            target.id,
            "DELETE",
            old_value=target.value,
            new_value=None,
            reason=decision.reason,
            actor="llm",
            created_at=ts,
        )
        return IngestAction(
            action="DELETE",
            fact=fact,
            memory_id=target.id,
            target_id=target.id,
            reason=decision.reason,
        )

    # NOOP
    if target is not None:
        bumped_conf = min(1.0, max(target.confidence, fact.confidence) + 0.05)
        store.update_memory_fields(
            user_id,
            target.id,
            confidence=bumped_conf,
            last_accessed_at=max(target.last_accessed_at, ts),
            updated_at=max(target.updated_at, ts),
        )
        return IngestAction(
            action="NOOP",
            fact=fact,
            memory_id=target.id,
            target_id=target.id,
            reason=decision.reason,
        )

    return IngestAction(action="NOOP", fact=fact, reason=decision.reason)


def reconcile_fact(
    user_id: str,
    fact: ExtractedFact,
    *,
    store: MemoryStore,
    vector_index: VectorIndex | None = None,
    llm: LLMProtocol | None = None,
    timestamp: datetime | None = None,
    source_turn_id: str | None = None,
    fact_embedding: np.ndarray | None = None,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
) -> IngestAction:
    """Reconcile one `ExtractedFact` against `user_id`'s active memories atomically."""
    settings = (
        get_settings()
        if (llm is None or top_k is None or similarity_threshold is None)
        else None
    )
    active_llm: LLMProtocol = llm if llm is not None else LLM(settings)
    resolved_k = top_k if top_k is not None else settings.reconcile_top_k  # type: ignore[union-attr]
    resolved_sim = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.reconcile_similarity_threshold  # type: ignore[union-attr]
    )
    index = _resolve_vector_index(store, vector_index)
    ts = ensure_utc(timestamp) if timestamp is not None else utc_now()
    vec = fact_embedding if fact_embedding is not None else active_llm.embed([fact.statement])[0]

    candidates, slot_matches, sim_by_id = _gather_candidates(
        user_id,
        fact,
        vec,
        store=store,
        vector_index=index,
        top_k=resolved_k,
        similarity_threshold=resolved_sim,
    )
    decision = _decide_action(
        fact,
        candidates,
        slot_matches,
        sim_by_id,
        llm=active_llm,
    )
    candidates_by_id = {c.id: c for c in candidates}

    with store.transaction():
        return _apply_decision(
            user_id,
            fact,
            vec,
            decision,
            candidates_by_id,
            ts=ts,
            source_turn_id=source_turn_id,
            store=store,
            llm=active_llm,
        )


def _split_user_exchange_slices(
    prior_turns: Sequence[Turn],
    new_turns: Sequence[Turn],
) -> list[tuple[list[Turn], Turn]]:
    """Produce `(window_turns, source_user_turn)` for each user exchange in `new_turns`."""
    exchanges: list[tuple[list[Turn], Turn]] = []
    history = list(prior_turns)
    idx = 0
    while idx < len(new_turns):
        turn = new_turns[idx]
        history.append(turn)
        if turn.role != "user":
            idx += 1
            continue
        while idx + 1 < len(new_turns) and new_turns[idx + 1].role == "user":
            idx += 1
            turn = new_turns[idx]
            history.append(turn)
        exchanges.append((list(history), turn))
        idx += 1
    return exchanges


def ingest(
    user_id: str,
    session_id: str,
    turns: Sequence[Turn | Mapping[str, Any]],
    timestamp: datetime | None = None,
    *,
    store: MemoryStore,
    vector_index: VectorIndex | None = None,
    llm: LLMProtocol | None = None,
    confidence_threshold: float | None = None,
    context_window: int | None = None,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
) -> IngestResult:
    """Store turns, extract facts per user exchange, and reconcile into memory."""
    settings = (
        get_settings()
        if (
            llm is None
            or confidence_threshold is None
            or context_window is None
            or top_k is None
            or similarity_threshold is None
        )
        else None
    )
    active_llm: LLMProtocol = llm if llm is not None else LLM(settings)
    index = _resolve_vector_index(store, vector_index)
    ts = ensure_utc(timestamp) if timestamp is not None else utc_now()

    resolved_conf = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.extract_confidence_threshold  # type: ignore[union-attr]
    )
    resolved_win = (
        context_window
        if context_window is not None
        else settings.extract_context_window  # type: ignore[union-attr]
    )
    resolved_k = top_k if top_k is not None else settings.reconcile_top_k  # type: ignore[union-attr]
    resolved_sim = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.reconcile_similarity_threshold  # type: ignore[union-attr]
    )

    prior_turns = store.list_turns(user_id, session_id=session_id)
    stored_turns: list[Turn] = []
    with store.transaction():
        for item in turns:
            if isinstance(item, Turn):
                role = item.role
                content = item.content
                turn_ts = ensure_utc(timestamp) if timestamp is not None else item.created_at
            else:
                role = str(item["role"]).strip().lower()  # type: ignore[assignment]
                content = str(item["content"])
                turn_ts = ts
            stored_turns.append(
                store.add_turn(
                    user_id,
                    session_id,
                    role,  # type: ignore[arg-type]
                    content,
                    created_at=turn_ts,
                )
            )

    exchanges = _split_user_exchange_slices(prior_turns, stored_turns)
    all_actions: list[IngestAction] = []
    extracted_count = 0

    for window_turns, source_turn in exchanges:
        active_memories = store.list_memories(user_id, status="active")
        slots_hint = sorted({m.attribute for m in active_memories})
        facts = extract_facts(
            window_turns,
            slots_hint,
            llm=active_llm,
            confidence_threshold=resolved_conf,
            context_window=resolved_win,
        )
        if not facts:
            continue

        extracted_count += len(facts)
        effective_ts = ts if timestamp is not None else source_turn.created_at
        embeddings = active_llm.embed([f.statement for f in facts])
        for fact, vec in zip(facts, embeddings, strict=True):
            action = reconcile_fact(
                user_id,
                fact,
                store=store,
                vector_index=index,
                llm=active_llm,
                timestamp=effective_ts,
                source_turn_id=source_turn.id,
                fact_embedding=vec,
                top_k=resolved_k,
                similarity_threshold=resolved_sim,
            )
            all_actions.append(action)

    return IngestResult(
        user_id=user_id,
        session_id=session_id,
        turns_stored=len(stored_turns),
        extracted_count=extracted_count,
        actions=all_actions,
    )


def get_memory_chain(
    store: MemoryStore,
    user_id: str,
    memory_id: str,
) -> list[HistoryLink]:
    """Return the full chronological supersession chain containing `memory_id`."""
    anchor = store.get_memory(user_id, memory_id)
    all_user_memories = store.list_memories(user_id)
    by_id = {m.id: m for m in all_user_memories}

    predecessors: dict[str, list[Memory]] = {}
    for mem in all_user_memories:
        if mem.superseded_by:
            predecessors.setdefault(mem.superseded_by, []).append(mem)

    # Walk backwards from anchor to collect all ancestor roots
    visited: set[str] = set()
    stack = [anchor.id]
    component: dict[str, Memory] = {}
    while stack:
        curr_id = stack.pop()
        if curr_id in visited:
            continue
        visited.add(curr_id)
        curr_mem = by_id.get(curr_id)
        if curr_mem is None:
            continue
        component[curr_id] = curr_mem
        for prev in predecessors.get(curr_id, ()):
            if prev.id not in visited:
                stack.append(prev.id)
        if curr_mem.superseded_by and curr_mem.superseded_by not in visited:
            stack.append(curr_mem.superseded_by)

    ordered = sorted(
        component.values(),
        key=lambda m: (m.valid_from, m.created_at, m.id),
    )
    return [
        HistoryLink(memory=mem, events=store.get_history(user_id, mem.id))
        for mem in ordered
    ]


def format_history_chain(
    store: MemoryStore,
    user_id: str,
    memory_id: str,
) -> str:
    """Format a memory's full supersession chain and events for display."""
    chain = get_memory_chain(store, user_id, memory_id)
    lines: list[str] = []
    for idx, link in enumerate(chain, start=1):
        mem = link.memory
        valid_to = mem.valid_to.isoformat() if mem.valid_to else "present"
        lines.append(
            f"{idx}. [{mem.status.upper()}] {mem.subject}.{mem.attribute} = {mem.value!r} "
            f"({mem.valid_from.isoformat()} -> {valid_to}) | {mem.statement}"
        )
        for ev in link.events:
            lines.append(
                f"   - {ev.created_at.isoformat()} [{ev.event}] "
                f"{ev.old_value!r} -> {ev.new_value!r} ({ev.actor}: {ev.reason})"
            )
    return "\n".join(lines)
