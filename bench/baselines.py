"""Benchmark systems: full MemLayer, no-supersession ablation, raw-turn RAG, full history, none."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from memlayer.config import Settings
from memlayer.extract import extract_facts
from memlayer.llm import LLMProtocol, normalize_l2
from memlayer.models import MemoryCreate, Turn, ensure_utc
from memlayer.recall import format_recall_context, recall
from memlayer.reconcile import ingest
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex

_ANSWER_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "memlayer" / "prompts" / "bench_answer.txt"
)

ALL_SYSTEM_NAMES = (
    "memlayer",
    "no_supersession",
    "raw_rag",
    "full_history",
    "no_memory",
)


@lru_cache(maxsize=1)
def load_answer_prompt() -> str:
    """Load the shared fixed answer prompt template from disk."""
    return _ANSWER_PROMPT_PATH.read_text(encoding="utf-8").strip()


def answer_from_context(question: str, context: str, llm: LLMProtocol) -> str:
    """Generate a benchmark answer using the fixed shared prompt."""
    sys_prompt = load_answer_prompt().format(context=context or "(no context available)")
    return llm.chat_text(sys_prompt, question).strip()


@dataclass
class SystemAnswer:
    """Output produced by a benchmark system for one question."""

    answer: str
    retrieved_texts: list[str] = field(default_factory=list)
    context: str = ""
    latency_ms: float = 0.0


class BenchmarkSystem(Protocol):
    """Protocol implemented by every compared memory system/baseline."""

    name: str

    def prepare(
        self,
        conversation: Mapping[str, Any],
        *,
        llm: LLMProtocol,
        settings: Settings,
    ) -> Any: ...

    def answer(
        self,
        state: Any,
        question_text: str,
        *,
        k: int,
        llm: LLMProtocol,
        settings: Settings,
    ) -> SystemAnswer: ...

    def cleanup(self, state: Any) -> None: ...


@dataclass
class _MemLayerState:
    tmp_dir: tempfile.TemporaryDirectory[str]
    store: MemoryStore
    index: NumpyIndex
    user_id: str
    eval_now: datetime


class MemLayerSystem:
    """Full MemLayer pipeline (extraction + slot/LLM reconciliation + hybrid recall)."""

    name = "memlayer"

    def prepare(
        self,
        conversation: Mapping[str, Any],
        *,
        llm: LLMProtocol,
        settings: Settings,
    ) -> _MemLayerState:
        tmp_dir = tempfile.TemporaryDirectory()
        store = MemoryStore(Path(tmp_dir.name) / "memlayer.db")
        try:
            index = NumpyIndex(store)
            user_id = f"{conversation['user_id']}_{self.name}"
            last_ts = ensure_utc(datetime.fromisoformat(conversation["sessions"][0]["timestamp"]))

            for sess in conversation["sessions"]:
                ts = ensure_utc(datetime.fromisoformat(sess["timestamp"]))
                last_ts = max(last_ts, ts)
                ingest(
                    user_id,
                    sess["session_id"],
                    sess["turns"],
                    timestamp=ts,
                    store=store,
                    vector_index=index,
                    llm=llm,
                    confidence_threshold=settings.extract_confidence_threshold,
                    context_window=settings.extract_context_window,
                    top_k=settings.reconcile_top_k,
                    similarity_threshold=settings.reconcile_similarity_threshold,
                )

            return _MemLayerState(
                tmp_dir=tmp_dir,
                store=store,
                index=index,
                user_id=user_id,
                eval_now=last_ts + timedelta(days=1),
            )
        except BaseException:
            store.close()
            tmp_dir.cleanup()
            raise

    def answer(
        self,
        state: _MemLayerState,
        question_text: str,
        *,
        k: int,
        llm: LLMProtocol,
        settings: Settings,
    ) -> SystemAnswer:
        t0 = time.perf_counter()
        recalled = recall(
            state.user_id,
            question_text,
            k=k,
            now=state.eval_now,
            store=state.store,
            vector_index=state.index,
            llm=llm,
            settings=settings,
        )
        context = format_recall_context(recalled)
        reply = answer_from_context(question_text, context, llm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        retrieved = [f"{r.memory.statement} ({r.memory.value})" for r in recalled]
        return SystemAnswer(
            answer=reply,
            retrieved_texts=retrieved,
            context=context,
            latency_ms=elapsed_ms,
        )

    def cleanup(self, state: _MemLayerState) -> None:
        state.store.close()
        state.tmp_dir.cleanup()


class NoSupersessionSystem:
    """Ablation keeping all extracted memories active without supersession or deletion."""

    name = "no_supersession"

    def prepare(
        self,
        conversation: Mapping[str, Any],
        *,
        llm: LLMProtocol,
        settings: Settings,
    ) -> _MemLayerState:
        tmp_dir = tempfile.TemporaryDirectory()
        store = MemoryStore(Path(tmp_dir.name) / "no_supersession.db")
        try:
            index = NumpyIndex(store)
            user_id = f"{conversation['user_id']}_{self.name}"
            last_ts = ensure_utc(datetime.fromisoformat(conversation["sessions"][0]["timestamp"]))

            for sess in conversation["sessions"]:
                ts = ensure_utc(datetime.fromisoformat(sess["timestamp"]))
                last_ts = max(last_ts, ts)
                prior_turns = store.list_turns(user_id, session_id=sess["session_id"])
                stored_turns: list[Turn] = []
                with store.transaction():
                    for turn in sess["turns"]:
                        stored_turns.append(
                            store.add_turn(
                                user_id,
                                sess["session_id"],
                                turn["role"],
                                turn["content"],
                                created_at=ts,
                            )
                        )

                history = list(prior_turns)
                idx = 0
                while idx < len(stored_turns):
                    turn = stored_turns[idx]
                    history.append(turn)
                    if turn.role != "user":
                        idx += 1
                        continue
                    while idx + 1 < len(stored_turns) and stored_turns[idx + 1].role == "user":
                        idx += 1
                        turn = stored_turns[idx]
                        history.append(turn)

                    active = store.list_memories(user_id, status="active")
                    slots_hint = sorted({m.attribute for m in active})
                    facts = extract_facts(
                        history,
                        slots_hint,
                        llm=llm,
                        confidence_threshold=settings.extract_confidence_threshold,
                        context_window=settings.extract_context_window,
                    )
                    if facts:
                        vecs = llm.embed([f.statement for f in facts])
                        for fact, vec in zip(facts, vecs, strict=True):
                            # Keep every fact active without superseding or deleting prior facts
                            store.add_memory(
                                user_id,
                                MemoryCreate(
                                    subject=fact.subject,
                                    attribute=fact.attribute,
                                    value=fact.value,
                                    statement=fact.statement,
                                    category=fact.category,
                                    importance=fact.importance,
                                    confidence=fact.confidence,
                                    embedding=vec.tolist(),
                                    status="active",
                                    valid_from=ts,
                                    source_turn_id=turn.id,
                                    created_at=ts,
                                    updated_at=ts,
                                    last_accessed_at=ts,
                                ),
                                actor="llm",
                                reason="no-supersession ablation insert",
                            )
                    idx += 1

            return _MemLayerState(
                tmp_dir=tmp_dir,
                store=store,
                index=index,
                user_id=user_id,
                eval_now=last_ts + timedelta(days=1),
            )
        except BaseException:
            store.close()
            tmp_dir.cleanup()
            raise

    def answer(
        self,
        state: _MemLayerState,
        question_text: str,
        *,
        k: int,
        llm: LLMProtocol,
        settings: Settings,
    ) -> SystemAnswer:
        t0 = time.perf_counter()
        recalled = recall(
            state.user_id,
            question_text,
            k=k,
            now=state.eval_now,
            store=state.store,
            vector_index=state.index,
            llm=llm,
            settings=settings,
        )
        context = format_recall_context(recalled)
        reply = answer_from_context(question_text, context, llm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        retrieved = [f"{r.memory.statement} ({r.memory.value})" for r in recalled]
        return SystemAnswer(
            answer=reply,
            retrieved_texts=retrieved,
            context=context,
            latency_ms=elapsed_ms,
        )

    def cleanup(self, state: _MemLayerState) -> None:
        state.store.close()
        state.tmp_dir.cleanup()


@dataclass
class _RawRagState:
    chunks: list[str]
    matrix: np.ndarray | None


class RawTurnRagSystem:
    """Baseline embedding raw conversation turns and retrieving top-k by cosine."""

    name = "raw_rag"

    def prepare(
        self,
        conversation: Mapping[str, Any],
        *,
        llm: LLMProtocol,
        settings: Settings,
    ) -> _RawRagState:
        chunks: list[str] = []
        for sess in conversation["sessions"]:
            date_s = ensure_utc(datetime.fromisoformat(sess["timestamp"])).strftime("%Y-%m-%d")
            for turn in sess["turns"]:
                content = str(turn["content"]).strip()
                if content:
                    chunks.append(f"[{date_s}] {turn['role']}: {content}")
        if not chunks:
            return _RawRagState(chunks=[], matrix=None)
        matrix = normalize_l2(llm.embed(chunks))
        return _RawRagState(chunks=chunks, matrix=matrix)

    def answer(
        self,
        state: _RawRagState,
        question_text: str,
        *,
        k: int,
        llm: LLMProtocol,
        settings: Settings,
    ) -> SystemAnswer:
        t0 = time.perf_counter()
        if state.matrix is None or not state.chunks or k <= 0:
            reply = answer_from_context(question_text, "", llm)
            return SystemAnswer(
                answer=reply,
                retrieved_texts=[],
                context="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        q_vec = normalize_l2(llm.embed([question_text]))[0]
        scores = state.matrix @ q_vec
        top_idx = np.argsort(-scores)[:k]
        selected = [state.chunks[int(i)] for i in top_idx]
        context = "\n".join(f"- {line}" for line in selected)
        reply = answer_from_context(question_text, context, llm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SystemAnswer(
            answer=reply,
            retrieved_texts=selected,
            context=context,
            latency_ms=elapsed_ms,
        )

    def cleanup(self, state: _RawRagState) -> None:
        return None


@dataclass
class _FullHistoryState:
    lines: list[str]
    context: str


class FullHistorySystem:
    """Baseline passing the entire timestamped conversation history in context."""

    name = "full_history"

    def prepare(
        self,
        conversation: Mapping[str, Any],
        *,
        llm: LLMProtocol,
        settings: Settings,
    ) -> _FullHistoryState:
        lines: list[str] = []
        for sess in conversation["sessions"]:
            date_s = ensure_utc(datetime.fromisoformat(sess["timestamp"])).strftime("%Y-%m-%d")
            for turn in sess["turns"]:
                lines.append(f"[{date_s}] {turn['role']}: {turn['content']}")
        return _FullHistoryState(lines=lines, context="\n".join(lines))

    def answer(
        self,
        state: _FullHistoryState,
        question_text: str,
        *,
        k: int,
        llm: LLMProtocol,
        settings: Settings,
    ) -> SystemAnswer:
        t0 = time.perf_counter()
        reply = answer_from_context(question_text, state.context, llm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SystemAnswer(
            answer=reply,
            retrieved_texts=state.lines,
            context=state.context,
            latency_ms=elapsed_ms,
        )

    def cleanup(self, state: _FullHistoryState) -> None:
        return None


class NoMemorySystem:
    """Baseline answering questions with zero memory context."""

    name = "no_memory"

    def prepare(
        self,
        conversation: Mapping[str, Any],
        *,
        llm: LLMProtocol,
        settings: Settings,
    ) -> None:
        return None

    def answer(
        self,
        state: None,
        question_text: str,
        *,
        k: int,
        llm: LLMProtocol,
        settings: Settings,
    ) -> SystemAnswer:
        t0 = time.perf_counter()
        reply = answer_from_context(question_text, "", llm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SystemAnswer(
            answer=reply,
            retrieved_texts=[],
            context="",
            latency_ms=elapsed_ms,
        )

    def cleanup(self, state: None) -> None:
        return None


def get_systems(names: Sequence[str] | None = None) -> list[BenchmarkSystem]:
    """Instantiate the requested benchmark systems in canonical order."""
    factories: dict[str, type[Any]] = {
        "memlayer": MemLayerSystem,
        "no_supersession": NoSupersessionSystem,
        "raw_rag": RawTurnRagSystem,
        "full_history": FullHistorySystem,
        "no_memory": NoMemorySystem,
    }
    selected = list(ALL_SYSTEM_NAMES) if not names else list(names)
    unknown = [n for n in selected if n not in factories]
    if unknown:
        raise ValueError(f"Unknown benchmark system(s): {unknown}. Valid: {list(ALL_SYSTEM_NAMES)}")
    return [factories[name]() for name in selected]
