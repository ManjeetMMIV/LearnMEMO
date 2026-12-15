"""Deterministic and LLM-judge grading, retrieval hit@k, and token cost estimation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from memlayer.llm import LLMProtocol
from memlayer.models import StrictSchemaModel

GradeVerdict = Literal["CORRECT", "INCORRECT", "STALE"]

_JUDGE_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "memlayer" / "prompts" / "bench_judge.txt"
)

_ABSTENTION_PHRASES = (
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "unknown",
    "not mentioned",
    "never mentioned",
    "no mention",
    "not provided",
    "no information",
    "don't have that",
    "do not have that",
    "don't have any information",
    "do not have any information",
    "not stored",
    "no record",
    "cannot determine",
    "can't determine",
    "cannot answer",
    "can't answer",
    "not specified",
    "not stated",
    "no details",
    "unable to tell",
    "not aware",
    "not sure",
    "no context",
)

# USD per 1M tokens (approximate list prices; prefix-matched for dated snapshots)
_CHAT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
}

_EMBED_PRICING_PER_1M: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}


class JudgeVerdict(StrictSchemaModel):
    """Structured LLM-judge verdict for one benchmark answer."""

    verdict: GradeVerdict = Field(description="CORRECT, INCORRECT, or STALE.")
    reason: str = Field(description="Concise one-line explanation for the verdict.")


@lru_cache(maxsize=1)
def load_judge_prompt() -> str:
    """Load the LLM judge system prompt from disk."""
    return _JUDGE_PROMPT_PATH.read_text(encoding="utf-8").strip()


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for deterministic grading."""
    return re.sub(r"\s+", " ", text.strip().lower())


def is_abstention_response(answer: str) -> bool:
    """Return True if the predicted answer clearly expresses unknown / missing information."""
    norm = normalize_text(answer)
    return any(phrase in norm for phrase in _ABSTENTION_PHRASES)


def grade_deterministic(question: Mapping[str, Any], predicted_answer: str) -> GradeVerdict:
    """Grade an answer deterministically against `accept`, `reject`, and question type."""
    norm_ans = normalize_text(predicted_answer)
    reject_terms = [str(r).strip().lower() for r in question.get("reject", []) if str(r).strip()]
    accept_terms = [str(a).strip().lower() for a in question.get("accept", []) if str(a).strip()]
    qtype = str(question.get("type", ""))

    if any(rej in norm_ans for rej in reject_terms):
        return "STALE"

    if qtype == "abstention":
        return "CORRECT" if is_abstention_response(norm_ans) else "INCORRECT"

    if any(acc in norm_ans for acc in accept_terms):
        return "CORRECT"
    return "INCORRECT"


def grade_llm_judge(
    question: Mapping[str, Any],
    predicted_answer: str,
    llm: LLMProtocol,
) -> JudgeVerdict:
    """Grade a predicted answer using a cached temperature-0 LLM judge."""
    user_prompt = "\n".join(
        [
            f"QUESTION_TYPE: {question.get('type', '')}",
            f"QUESTION: {question.get('question', '')}",
            f"GROUND_TRUTH: {question.get('answer', '')}",
            f"ACCEPT_HINTS: {question.get('accept', [])}",
            f"STALE_REJECT_HINTS: {question.get('reject', [])}",
            f"PREDICTED_ANSWER: {predicted_answer}",
        ]
    )
    return llm.chat_json(load_judge_prompt(), user_prompt, JudgeVerdict)


def compute_hit_at_k(
    question: Mapping[str, Any],
    retrieved_texts: Sequence[str],
) -> bool | None:
    """Return True if any retrieved item contains an `accept` term (`None` for abstention)."""
    if question.get("type") == "abstention":
        return None
    accept_terms = [str(a).strip().lower() for a in question.get("accept", []) if str(a).strip()]
    if not accept_terms:
        return None
    lowered = [t.lower() for t in retrieved_texts]
    return any(acc in text for text in lowered for acc in accept_terms)


def _lookup_chat_rates(model: str) -> tuple[float, float]:
    lower = model.lower()
    for prefix in sorted(_CHAT_PRICING_PER_1M, key=len, reverse=True):
        if lower.startswith(prefix):
            return _CHAT_PRICING_PER_1M[prefix]
    return (0.15, 0.60)


def _lookup_embed_rate(model: str) -> float:
    lower = model.lower()
    for prefix in sorted(_EMBED_PRICING_PER_1M, key=len, reverse=True):
        if lower.startswith(prefix):
            return _EMBED_PRICING_PER_1M[prefix]
    return 0.02


def estimate_cost_usd(
    *,
    chat_model: str,
    embed_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    embedding_tokens: int,
) -> float:
    """Estimate API cost in USD from token counters and model names."""
    in_rate, out_rate = _lookup_chat_rates(chat_model)
    emb_rate = _lookup_embed_rate(embed_model)
    return (
        (prompt_tokens / 1_000_000.0) * in_rate
        + (completion_tokens / 1_000_000.0) * out_rate
        + (embedding_tokens / 1_000_000.0) * emb_rate
    )
