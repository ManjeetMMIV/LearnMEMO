"""Demo conversational agent wired into MemLayer recall and background ingestion."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from memlayer.config import Settings, get_settings
from memlayer.llm import LLM, LLMProtocol
from memlayer.models import IngestAction, IngestResult, RecalledMemory, Turn
from memlayer.recall import format_recall_context, recall
from memlayer.reconcile import ingest
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex, VectorIndex

__all__ = ["AgentChatResult", "MemoryAgent", "load_agent_prompt"]

_AGENT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "agent.txt"


@lru_cache(maxsize=1)
def load_agent_prompt() -> str:
    """Load the agent system prompt template from disk."""
    return _AGENT_PROMPT_PATH.read_text(encoding="utf-8").strip()


@dataclass
class AgentChatResult:
    """Result returned by :meth:`MemoryAgent.chat`."""

    reply: str
    memories_used: list[RecalledMemory] = field(default_factory=list)
    ingest_actions: list[IngestAction] = field(default_factory=list)
    ingest_pending: bool = False
    ingest_future: Future[IngestResult] | None = None


def _format_chat_prompt(recent_turns: Sequence[Turn], message: str) -> str:
    if not recent_turns:
        return message
    lines = ["RECENT_CONVERSATION:"]
    for turn in recent_turns:
        lines.append(f"{turn.role}: {turn.content}")
    lines.append("")
    lines.append(f"CURRENT_USER_MESSAGE:\n{message}")
    return "\n".join(lines)


class MemoryAgent:
    """Conversational agent that recalls user memory, answers strictly from context, and ingests."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        vector_index: VectorIndex | None = None,
        llm: LLMProtocol | None = None,
        settings: Settings | None = None,
        max_workers: int = 1,
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        self.store = store
        if vector_index is not None:
            self.vector_index = vector_index
        elif store.vector_indexes:
            self.vector_index = store.vector_indexes[0]
        else:
            self.vector_index = NumpyIndex(store)
        self.store.attach_vector_index(self.vector_index)
        self.llm: LLMProtocol = llm if llm is not None else LLM(self.settings)

        # Single worker preserves chronological ingestion order across background turns
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="memlayer-ingest",
        )
        self._pending: list[Future[IngestResult]] = []
        self._pending_lock = threading.Lock()

    def build_system_prompt(self, recalled: Sequence[RecalledMemory]) -> str:
        """Build the grounded system prompt embedding recalled memories."""
        memory_block = format_recall_context(recalled) or "(no stored memories matched this query)"
        return load_agent_prompt().format(memory_context=memory_block)

    def _run_ingest(
        self,
        user_id: str,
        session_id: str,
        message: str,
        reply: str,
        timestamp: datetime | None,
    ) -> IngestResult:
        return ingest(
            user_id,
            session_id,
            [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ],
            timestamp=timestamp,
            store=self.store,
            vector_index=self.vector_index,
            llm=self.llm,
            confidence_threshold=self.settings.extract_confidence_threshold,
            context_window=self.settings.extract_context_window,
            top_k=self.settings.reconcile_top_k,
            similarity_threshold=self.settings.reconcile_similarity_threshold,
        )

    def chat(
        self,
        user_id: str,
        session_id: str,
        message: str,
        *,
        k: int = 8,
        include_history: bool | None = None,
        timestamp: datetime | None = None,
        background: bool = True,
    ) -> AgentChatResult:
        """Recall memories, generate a grounded reply, and ingest the turn afterward."""
        recalled = recall(
            user_id,
            message,
            k=k,
            include_history=include_history,
            now=timestamp,
            store=self.store,
            vector_index=self.vector_index,
            llm=self.llm,
            settings=self.settings,
        )
        recent_turns = self.store.list_turns(user_id, session_id=session_id)[-6:]
        system_prompt = self.build_system_prompt(recalled)
        user_prompt = _format_chat_prompt(recent_turns, message)
        reply = self.llm.chat_text(system_prompt, user_prompt)

        if background:
            future = self._executor.submit(
                self._run_ingest,
                user_id,
                session_id,
                message,
                reply,
                timestamp,
            )
            with self._pending_lock:
                self._pending = [f for f in self._pending if not f.done()]
                self._pending.append(future)
            return AgentChatResult(
                reply=reply,
                memories_used=recalled,
                ingest_actions=[],
                ingest_pending=True,
                ingest_future=future,
            )

        ingest_result = self._run_ingest(user_id, session_id, message, reply, timestamp)
        return AgentChatResult(
            reply=reply,
            memories_used=recalled,
            ingest_actions=ingest_result.actions,
            ingest_pending=False,
            ingest_future=None,
        )

    def wait_pending(self, timeout: float | None = None) -> list[IngestResult]:
        """Block until all scheduled background ingest tasks finish and return their results."""
        with self._pending_lock:
            futures = list(self._pending)
            self._pending.clear()
        return [f.result(timeout=timeout) for f in futures]

    def close(self, *, wait: bool = True) -> None:
        """Shut down the background ingestion executor."""
        self._executor.shutdown(wait=wait)

    def __enter__(self) -> MemoryAgent:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close(wait=True)
