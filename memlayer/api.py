"""FastAPI HTTP service exposing MemLayer ingest, recall, memory CRUD, and chat agent."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from memlayer.agent import MemoryAgent
from memlayer.config import Settings, get_settings
from memlayer.llm import LLM, LLMProtocol
from memlayer.models import (
    IngestAction,
    IngestResult,
    Memory,
    MemoryCategory,
    MemoryEvent,
    MemoryStatus,
    RecalledMemory,
    ScoreBreakdown,
    TurnRole,
)
from memlayer.recall import recall
from memlayer.reconcile import ingest
from memlayer.store import MemoryNotFoundError, MemoryStore, NamespaceError
from memlayer.vector import NumpyIndex, VectorIndex

__all__ = ["app", "create_app"]


class TurnInput(BaseModel):
    """Single conversation turn accepted by the ingest endpoint."""

    role: TurnRole
    content: str = Field(min_length=1)


class IngestRequest(BaseModel):
    """Request payload for `POST /users/{user_id}/ingest`."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "s1",
                    "turns": [
                        {"role": "user", "content": "I live in Mumbai."},
                        {"role": "assistant", "content": "Got it, Mumbai!"},
                    ],
                    "timestamp": "2026-01-10T10:00:00Z",
                }
            ]
        }
    )

    session_id: str = Field(min_length=1)
    turns: list[TurnInput] = Field(min_length=1)
    timestamp: datetime | None = None


class RecallRequest(BaseModel):
    """Request payload for `POST /users/{user_id}/recall`."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": "Where do I live?",
                    "k": 5,
                    "include_history": False,
                }
            ]
        }
    )

    query: str = Field(min_length=1)
    k: int = Field(default=8, ge=1, le=100)
    include_history: bool | None = None


class MemoryOut(BaseModel):
    """Public memory representation omitting raw embedding vectors."""

    id: str
    user_id: str
    subject: str
    attribute: str
    value: str
    statement: str
    category: MemoryCategory
    importance: float
    confidence: float
    status: MemoryStatus
    valid_from: datetime
    valid_to: datetime | None = None
    superseded_by: str | None = None
    source_turn_id: str | None = None
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime
    access_count: int

    @classmethod
    def from_memory(cls, memory: Memory) -> MemoryOut:
        """Convert an internal :class:`Memory` into a lightweight API payload."""
        return cls.model_validate(memory.model_dump(exclude={"embedding"}))


class RecalledMemoryOut(BaseModel):
    """Recalled memory paired with total score and component breakdown."""

    memory: MemoryOut
    score: float
    scores: ScoreBreakdown

    @classmethod
    def from_recalled(cls, item: RecalledMemory) -> RecalledMemoryOut:
        """Convert :class:`RecalledMemory` to an API response entry."""
        return cls(
            memory=MemoryOut.from_memory(item.memory),
            score=item.score,
            scores=item.scores,
        )


class RecallResponse(BaseModel):
    """Response payload for `POST /users/{user_id}/recall`."""

    query: str
    memories: list[RecalledMemoryOut]


class MemoryListResponse(BaseModel):
    """Response payload for `GET /users/{user_id}/memories`."""

    memories: list[MemoryOut]


class MemoryDetailResponse(BaseModel):
    """Response payload for `GET` and `PATCH` on `/users/{user_id}/memories/{memory_id}`."""

    memory: MemoryOut
    history: list[MemoryEvent]


class MemoryPatchRequest(BaseModel):
    """Request payload for user-initiated edits on a memory."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "value": "Baner, Pune",
                    "statement": "The user lives in Baner, Pune.",
                    "reason": "clarified neighborhood",
                }
            ]
        }
    )

    value: str | None = Field(default=None, min_length=1)
    statement: str | None = Field(default=None, min_length=1)
    category: MemoryCategory | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    subject: str | None = Field(default=None, min_length=1)
    attribute: str | None = Field(default=None, min_length=1)
    reason: str = "edited by user"


class DeleteMemoryResponse(BaseModel):
    """Response payload for `DELETE /users/{user_id}/memories/{memory_id}`."""

    memory_id: str
    hard: bool
    status: str


class ChatRequest(BaseModel):
    """Request payload for `POST /users/{user_id}/chat`."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "demo-session",
                    "message": "I moved to Pune last week.",
                    "k": 8,
                }
            ]
        }
    )

    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    k: int = Field(default=8, ge=1, le=100)
    include_history: bool | None = None
    timestamp: datetime | None = None


class ChatResponse(BaseModel):
    """Response payload for `POST /users/{user_id}/chat`."""

    reply: str
    memories_used: list[RecalledMemoryOut]
    ingest_actions: list[IngestAction]
    ingest_pending: bool = False


class UsersResponse(BaseModel):
    """Response payload for `GET /users`."""

    users: list[str]


class HealthResponse(BaseModel):
    """Response payload for `GET /health`."""

    status: str = "ok"


@dataclass
class _Runtime:
    settings: Settings
    store: MemoryStore
    vector_index: VectorIndex
    llm: LLMProtocol
    agent: MemoryAgent
    owns_store: bool


def _get_runtime(request: Request) -> _Runtime:
    return request.app.state.ensure_runtime(request.app)


RuntimeDep = Annotated[_Runtime, Depends(_get_runtime)]


def create_app(
    settings: Settings | None = None,
    *,
    store: MemoryStore | None = None,
    vector_index: VectorIndex | None = None,
    llm: LLMProtocol | None = None,
) -> FastAPI:
    """Create and configure the MemLayer FastAPI application."""
    init_lock = threading.Lock()

    def _build_runtime() -> _Runtime:
        cfg = settings if settings is not None else get_settings()
        owns_store = store is None
        active_store = store if store is not None else MemoryStore(cfg.db_path)
        if vector_index is not None:
            active_index: VectorIndex = vector_index
        elif active_store.vector_indexes:
            active_index = active_store.vector_indexes[0]
        else:
            active_index = NumpyIndex(active_store)
        active_store.attach_vector_index(active_index)
        active_llm: LLMProtocol = llm if llm is not None else LLM(cfg)
        agent = MemoryAgent(
            active_store,
            vector_index=active_index,
            llm=active_llm,
            settings=cfg,
        )
        return _Runtime(
            settings=cfg,
            store=active_store,
            vector_index=active_index,
            llm=active_llm,
            agent=agent,
            owns_store=owns_store,
        )

    def _ensure_runtime(fastapi_app: FastAPI) -> _Runtime:
        runtime: _Runtime | None = getattr(fastapi_app.state, "runtime", None)
        if runtime is not None:
            return runtime
        with init_lock:
            runtime = getattr(fastapi_app.state, "runtime", None)
            if runtime is None:
                runtime = _build_runtime()
                fastapi_app.state.runtime = runtime
        return runtime

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        runtime = _ensure_runtime(fastapi_app)
        try:
            yield
        finally:
            runtime.agent.close(wait=True)
            if runtime.owns_store:
                runtime.store.close()
            fastapi_app.state.runtime = None

    fastapi_app = FastAPI(
        title="MemLayer API",
        version="0.1.0",
        description="Plug-in long-term memory service for AI agents with supersession & recall.",
        lifespan=lifespan,
    )
    fastapi_app.state.ensure_runtime = _ensure_runtime

    @fastapi_app.exception_handler(MemoryNotFoundError)
    @fastapi_app.exception_handler(NamespaceError)
    async def _not_found_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Memory not found."})

    @fastapi_app.exception_handler(ValueError)
    async def _value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Liveness check endpoint."""
        return HealthResponse(status="ok")

    @fastapi_app.get("/users", response_model=UsersResponse, tags=["users"])
    def list_users(runtime: RuntimeDep) -> UsersResponse:
        """List distinct user namespaces present in the store."""
        return UsersResponse(users=runtime.store.list_users())

    @fastapi_app.post(
        "/users/{user_id}/ingest",
        response_model=IngestResult,
        tags=["memory"],
    )
    def ingest_turns(user_id: str, body: IngestRequest, runtime: RuntimeDep) -> IngestResult:
        """Persist turns, extract durable facts, and reconcile them into user memory."""
        return ingest(
            user_id,
            body.session_id,
            [t.model_dump() for t in body.turns],
            timestamp=body.timestamp,
            store=runtime.store,
            vector_index=runtime.vector_index,
            llm=runtime.llm,
            confidence_threshold=runtime.settings.extract_confidence_threshold,
            context_window=runtime.settings.extract_context_window,
            top_k=runtime.settings.reconcile_top_k,
            similarity_threshold=runtime.settings.reconcile_similarity_threshold,
        )

    @fastapi_app.post(
        "/users/{user_id}/recall",
        response_model=RecallResponse,
        tags=["memory"],
    )
    def recall_memories(
        user_id: str, body: RecallRequest, runtime: RuntimeDep
    ) -> RecallResponse:
        """Recall ranked memories and score breakdowns for a query."""
        hits = recall(
            user_id,
            body.query,
            k=body.k,
            include_history=body.include_history,
            store=runtime.store,
            vector_index=runtime.vector_index,
            llm=runtime.llm,
            settings=runtime.settings,
        )
        return RecallResponse(
            query=body.query,
            memories=[RecalledMemoryOut.from_recalled(item) for item in hits],
        )

    @fastapi_app.get(
        "/users/{user_id}/memories",
        response_model=MemoryListResponse,
        tags=["memory"],
    )
    def get_memories(
        user_id: str,
        runtime: RuntimeDep,
        status: Annotated[MemoryStatus | None, Query()] = None,
        category: Annotated[MemoryCategory | None, Query()] = None,
        q: Annotated[str | None, Query()] = None,
    ) -> MemoryListResponse:
        """List memories in `user_id`'s namespace with optional filters."""
        items = runtime.store.list_memories(
            user_id,
            status=status,
            category=category,
            search=q,
        )
        return MemoryListResponse(memories=[MemoryOut.from_memory(m) for m in items])

    @fastapi_app.get(
        "/users/{user_id}/memories/{memory_id}",
        response_model=MemoryDetailResponse,
        tags=["memory"],
    )
    def get_memory_detail(
        user_id: str, memory_id: str, runtime: RuntimeDep
    ) -> MemoryDetailResponse:
        """Fetch one memory along with its full event history."""
        mem = runtime.store.get_memory(user_id, memory_id)
        history = runtime.store.get_history(user_id, memory_id)
        return MemoryDetailResponse(memory=MemoryOut.from_memory(mem), history=history)

    @fastapi_app.patch(
        "/users/{user_id}/memories/{memory_id}",
        response_model=MemoryDetailResponse,
        tags=["memory"],
    )
    def patch_memory(
        user_id: str,
        memory_id: str,
        body: MemoryPatchRequest,
        runtime: RuntimeDep,
    ) -> MemoryDetailResponse:
        """Edit memory fields, re-embed when text changed, and log an `EDIT` event."""
        updates = body.model_dump(exclude_none=True, exclude={"reason"})
        if not updates:
            raise ValueError("At least one editable field must be provided.")

        with runtime.store.transaction():
            current = runtime.store.get_memory(user_id, memory_id)
            if "value" in updates or "statement" in updates:
                new_statement = updates.get("statement", current.statement)
                new_vec = runtime.llm.embed([new_statement])[0]
                updates["embedding"] = new_vec.tolist()

            updated = runtime.store.update_memory_fields(user_id, memory_id, **updates)
            runtime.store.log_event(
                user_id,
                memory_id,
                "EDIT",
                old_value=current.value,
                new_value=updated.value,
                reason=body.reason,
                actor="user",
            )
            history = runtime.store.get_history(user_id, memory_id)
        return MemoryDetailResponse(memory=MemoryOut.from_memory(updated), history=history)

    @fastapi_app.delete(
        "/users/{user_id}/memories/{memory_id}",
        response_model=DeleteMemoryResponse,
        tags=["memory"],
    )
    def delete_memory(
        user_id: str,
        memory_id: str,
        runtime: RuntimeDep,
        hard: Annotated[bool, Query()] = False,
    ) -> DeleteMemoryResponse:
        """Soft-delete a memory (`status='deleted'`), or permanently remove if `hard=true`."""
        runtime.store.delete_memory(user_id, memory_id, hard=hard, actor="user")
        return DeleteMemoryResponse(
            memory_id=memory_id,
            hard=hard,
            status="purged" if hard else "deleted",
        )

    @fastapi_app.post(
        "/users/{user_id}/chat",
        response_model=ChatResponse,
        tags=["chat"],
    )
    def chat(
        user_id: str,
        body: ChatRequest,
        runtime: RuntimeDep,
        background: Annotated[bool, Query()] = False,
    ) -> ChatResponse:
        """Recall user memory, reply with the demo agent, and ingest the exchange."""
        res = runtime.agent.chat(
            user_id,
            body.session_id,
            body.message,
            k=body.k,
            include_history=body.include_history,
            timestamp=body.timestamp,
            background=background,
        )
        return ChatResponse(
            reply=res.reply,
            memories_used=[RecalledMemoryOut.from_recalled(item) for item in res.memories_used],
            ingest_actions=res.ingest_actions,
            ingest_pending=res.ingest_pending,
        )

    return fastapi_app


app = create_app()
