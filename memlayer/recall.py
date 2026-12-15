"""Hybrid ranked memory recall with optional query rewriting and history mode."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from memlayer.config import Settings, get_settings
from memlayer.llm import LLM, LLMProtocol, normalize_l2
from memlayer.models import (
    Memory,
    MemoryStatus,
    QueryRewriteOutput,
    RecalledMemory,
    ScoreBreakdown,
    ensure_utc,
    utc_now,
)
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex, VectorIndex

__all__ = [
    "format_recall_context",
    "recall",
    "should_include_history",
]

_REWRITE_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "rewrite_query.txt"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HISTORY_PATTERN = re.compile(
    r"\b(before|previously|used\s+to|originally|formerly|earlier|prior\s+to|in\s+the\s+past|"
    r"mistakenly|initially)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "originally",
        "previously",
        "s",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "used",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)


@lru_cache(maxsize=1)
def load_rewrite_prompt() -> str:
    """Load the query-rewriting system prompt from disk."""
    return _REWRITE_PROMPT_PATH.read_text(encoding="utf-8").strip()


def should_include_history(query: str, include_history: bool | None) -> bool:
    """Determine whether superseded memories should be included in recall."""
    if include_history is not None:
        return include_history
    return bool(_HISTORY_PATTERN.search(query))


def _stem_token(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    raw = [_stem_token(tok) for tok in _TOKEN_RE.findall(text.lower())]
    if not drop_stopwords:
        return raw
    filtered = [tok for tok in raw if tok not in _STOPWORDS]
    return filtered if filtered else raw


def _keyword_score(
    query_tokens: frozenset[str],
    *,
    subject: str,
    attribute: str,
    value: str,
    statement: str,
) -> float:
    if not query_tokens:
        return 0.0
    stmt_tokens = set(_tokenize(statement))
    slot_tokens = set(_tokenize(f"{subject} {attribute.replace('_', ' ')} {value}"))
    doc_tokens = stmt_tokens | slot_tokens
    matched = query_tokens & doc_tokens
    if not matched:
        return 0.0
    base = len(matched) / len(query_tokens)
    slot_overlap = len(query_tokens & slot_tokens) / len(query_tokens)
    return min(1.0, base + 0.2 * slot_overlap)


def _rewrite_query(query: str, llm: LLMProtocol) -> list[str]:
    result = llm.chat_json(load_rewrite_prompt(), query, QueryRewriteOutput)
    phrases = [query.strip()]
    seen = {query.strip().lower()}
    for phrase in result.phrases:
        cleaned = phrase.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            phrases.append(cleaned)
        if len(phrases) >= 4:
            break
    return phrases


def _resolve_vector_index(store: MemoryStore, vector_index: VectorIndex | None) -> VectorIndex:
    if vector_index is not None:
        store.attach_vector_index(vector_index)
        return vector_index
    if store.vector_indexes:
        return store.vector_indexes[0]
    return NumpyIndex(store)


def recall(
    user_id: str,
    query: str,
    k: int = 8,
    include_history: bool | None = None,
    now: datetime | None = None,
    *,
    store: MemoryStore,
    vector_index: VectorIndex | None = None,
    llm: LLMProtocol | None = None,
    rewrite: bool | None = None,
    settings: Settings | None = None,
) -> list[RecalledMemory]:
    """Retrieve and rank top-`k` memories for `user_id` with explainable score breakdown."""
    if k <= 0 or not query.strip():
        return []

    cfg = settings if settings is not None else get_settings()
    active_llm: LLMProtocol = llm if llm is not None else LLM(cfg)
    index = _resolve_vector_index(store, vector_index)
    effective_now = ensure_utc(now) if now is not None else utc_now()
    history_mode = should_include_history(query, include_history)
    use_rewrite = cfg.recall_query_rewrite if rewrite is None else rewrite

    phrases = _rewrite_query(query, active_llm) if use_rewrite else [query.strip()]
    query_vecs = active_llm.embed(phrases)
    query_tokens = frozenset(_tokenize(" ".join(phrases)))

    candidate_k = max(k * 4, 24)
    sim_by_id: dict[str, float] = {}
    for q_vec in query_vecs:
        for hit in index.search(user_id, q_vec, k=candidate_k):
            prev = sim_by_id.get(hit.memory_id)
            if prev is None or hit.score > prev:
                sim_by_id[hit.memory_id] = hit.score

    statuses: tuple[MemoryStatus, ...] = (
        ("active", "superseded") if history_mode else ("active",)
    )
    kw_candidate_ids = store.find_keyword_candidate_ids(
        user_id,
        sorted(query_tokens),
        statuses=statuses,
        limit=candidate_k * 2,
    )
    superseded_ids = (
        store.list_memory_ids_by_status(user_id, "superseded") if history_mode else []
    )
    sup_id_set = set(superseded_ids)

    active_candidate_ids = [
        mid
        for mid in dict.fromkeys([*sim_by_id.keys(), *kw_candidate_ids])
        if mid not in sup_id_set
    ]
    if not active_candidate_ids and not superseded_ids:
        return []

    # Fill exact cosine scores for active keyword-only candidates without decoding DB BLOBs
    missing_sim_ids = [mid for mid in active_candidate_ids if mid not in sim_by_id]
    if missing_sim_ids:
        score_ids_fn = getattr(index, "score_ids", None)
        if callable(score_ids_fn):
            for q_vec in query_vecs:
                scored = score_ids_fn(user_id, missing_sim_ids, q_vec)
                for mid, score in scored.items():
                    prev = sim_by_id.get(mid)
                    if prev is None or score > prev:
                        sim_by_id[mid] = score

    candidates: list[Memory] = []
    if active_candidate_ids:
        active_map = store.get_memories_by_ids(
            user_id, active_candidate_ids, include_embedding=False
        )
        candidates.extend(active_map.values())

    if superseded_ids:
        sup_map = store.get_memories_by_ids(user_id, superseded_ids, include_embedding=True)
        for mem in sup_map.values():
            if mem.embedding is not None:
                mat = normalize_l2(np.asarray([mem.embedding], dtype=np.float32))
                cos_scores = (mat @ query_vecs.T).reshape(-1)
                sim_by_id[mem.id] = float(np.max(cos_scores))
                mem.embedding = None
            candidates.append(mem)

    w_sim = cfg.recall_w_sim
    w_rec = cfg.recall_w_rec
    w_imp = cfg.recall_w_imp
    w_kw = cfg.recall_w_kw
    half_life_days = cfg.recall_recency_half_life_days

    scored_results: list[RecalledMemory] = []
    for mem in candidates:
        if mem.status not in statuses:
            continue
        sim = max(0.0, sim_by_id.get(mem.id, 0.0))
        age_days = max(0.0, (effective_now - ensure_utc(mem.updated_at)).total_seconds() / 86400.0)
        recency = 0.5 ** (age_days / half_life_days)
        importance = float(mem.importance)
        keyword = _keyword_score(
            query_tokens,
            subject=mem.subject,
            attribute=mem.attribute,
            value=mem.value,
            statement=mem.statement,
        )
        total = w_sim * sim + w_rec * recency + w_imp * importance + w_kw * keyword
        breakdown = ScoreBreakdown(
            similarity=sim,
            recency=recency,
            importance=importance,
            keyword=keyword,
            total=total,
        )
        scored_results.append(RecalledMemory(memory=mem, score=total, scores=breakdown))

    scored_results.sort(
        key=lambda item: (
            item.score,
            item.scores.similarity,
            item.scores.keyword,
            item.scores.importance,
            item.memory.updated_at,
            item.memory.id,
        ),
        reverse=True,
    )
    top_results = scored_results[:k]

    if top_results:
        returned_ids = [item.memory.id for item in top_results]
        accessed_ts = store.record_access(user_id, returned_ids, accessed_at=effective_now)
        for item in top_results:
            item.memory.last_accessed_at = accessed_ts
            item.memory.access_count += 1

    return top_results


def format_recall_context(memories: Sequence[RecalledMemory | Memory]) -> str:
    """Format recalled memories into a prompt-ready bullet block."""
    if not memories:
        return ""
    lines: list[str] = []
    for item in memories:
        mem = item.memory if isinstance(item, RecalledMemory) else item
        valid_from_s = mem.valid_from.strftime("%Y-%m-%d")
        if mem.status == "superseded":
            valid_to_s = mem.valid_to.strftime("%Y-%m-%d") if mem.valid_to else "unknown"
            lines.append(
                f"- [{mem.category}] {mem.statement} "
                f"(historical: {valid_from_s} to {valid_to_s})"
            )
        else:
            lines.append(f"- [{mem.category}] {mem.statement} (as of {valid_from_s})")
    return "\n".join(lines)
