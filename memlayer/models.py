"""Core Pydantic domain models for MemLayer storage, history, turns, and vector matches."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

MemoryCategory = Literal[
    "preference",
    "biographical",
    "relationship",
    "plan",
    "skill",
    "trivia",
    "other",
]
MemoryStatus = Literal["active", "superseded", "deleted", "archived"]
EventType = Literal[
    "ADD",
    "UPDATE",
    "SUPERSEDE",
    "DELETE",
    "EDIT",
    "ARCHIVE",
    "RESTORE",
]
ActorType = Literal["llm", "user", "system"]
TurnRole = Literal["user", "assistant", "system"]
Durability = Literal["durable", "transient"]
ReconcileAction = Literal["ADD", "UPDATE", "SUPERSEDE", "DELETE", "NOOP"]


def new_id() -> str:
    """Return a unique hex UUID identifier."""
    return uuid4().hex


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _normalize_optional_dt(value: datetime | None) -> datetime | None:
    return ensure_utc(value) if value is not None else None


class Turn(BaseModel):
    """A single conversation message persisted in a user session."""

    id: str = Field(default_factory=new_id)
    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    role: TurnRole
    content: str
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at", mode="after")
    @classmethod
    def _utc_created_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class MemoryCreate(BaseModel):
    """Input payload for creating a new memory record in the store."""

    id: str = Field(default_factory=new_id)
    subject: str = Field(min_length=1)
    attribute: str = Field(min_length=1)
    value: str
    statement: str = Field(min_length=1)
    category: MemoryCategory = "other"
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    embedding: list[float] | None = None
    status: MemoryStatus = "active"
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: datetime | None = None
    superseded_by: str | None = None
    source_turn_id: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_accessed_at: datetime | None = None
    access_count: int = Field(default=0, ge=0)

    @field_validator("valid_from", mode="after")
    @classmethod
    def _utc_valid_from(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("valid_to", "created_at", "updated_at", "last_accessed_at", mode="after")
    @classmethod
    def _utc_optional_dts(cls, value: datetime | None) -> datetime | None:
        return _normalize_optional_dt(value)


class Memory(BaseModel):
    """Canonical stored memory record."""

    id: str = Field(default_factory=new_id)
    user_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    attribute: str = Field(min_length=1)
    value: str
    statement: str = Field(min_length=1)
    category: MemoryCategory = "other"
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    embedding: list[float] | None = None
    status: MemoryStatus = "active"
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: datetime | None = None
    superseded_by: str | None = None
    source_turn_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    last_accessed_at: datetime = Field(default_factory=utc_now)
    access_count: int = Field(default=0, ge=0)

    @field_validator("valid_from", "created_at", "updated_at", "last_accessed_at", mode="after")
    @classmethod
    def _utc_required_dts(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("valid_to", mode="after")
    @classmethod
    def _utc_valid_to(cls, value: datetime | None) -> datetime | None:
        return _normalize_optional_dt(value)


class MemoryEvent(BaseModel):
    """Audit-trail event recording a lifecycle change to a memory."""

    id: str = Field(default_factory=new_id)
    memory_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    event: EventType
    old_value: str | None = None
    new_value: str | None = None
    reason: str = ""
    actor: ActorType = "system"
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at", mode="after")
    @classmethod
    def _utc_created_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class VectorMatch(BaseModel):
    """A candidate memory returned by a vector similarity search."""

    memory_id: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


def _strip_strict_schema_unsupported(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            k: _strip_strict_schema_unsupported(v)
            for k, v in node.items()
            if k not in {"default", "minimum", "maximum"}
        }
    if isinstance(node, list):
        return [_strip_strict_schema_unsupported(item) for item in node]
    return node


class StrictSchemaModel(BaseModel):
    """BaseModel whose JSON schema strips keywords disallowed by OpenAI strict mode."""

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Return JSON schema compatible with OpenAI strict structured outputs."""
        return _strip_strict_schema_unsupported(super().model_json_schema(*args, **kwargs))


class ExtractedFact(StrictSchemaModel):
    """Structured candidate fact extracted from a conversation turn."""

    subject: str = Field(description="Entity the fact is about: 'user' or a named person/thing.")
    attribute: str = Field(description="Canonical snake_case slot name (e.g. home_city, diet).")
    value: str = Field(description="Concise normalized value (lowercase where safe).")
    statement: str = Field(description="One standalone third-person sentence stating the fact.")
    category: MemoryCategory
    importance: float = Field(description="Importance score between 0.0 and 1.0.")
    confidence: float = Field(default=0.9, description="Confidence score between 0.0 and 1.0.")
    is_correction: bool = Field(
        default=False,
        description="True if the user is correcting, changing, or negating an earlier fact.",
    )
    durability: Durability = Field(
        default="durable",
        description="'durable' for lasting facts; 'transient' for temporary states.",
    )
    single_valued: bool = Field(
        default=True,
        description="True if this slot normally holds one active value at a time.",
    )

    @field_validator("importance", "confidence", mode="after")
    @classmethod
    def _validate_unit_interval(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Score must be in [0.0, 1.0], got {value}")
        return float(value)

    @field_validator("subject", mode="after")
    @classmethod
    def _normalize_subject(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("subject must not be empty.")
        if cleaned.lower() in {"user", "the user", "me", "i", "myself"}:
            return "user"
        return cleaned

    @field_validator("attribute", mode="after")
    @classmethod
    def _normalize_attribute(cls, value: str) -> str:
        cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
        if not cleaned:
            raise ValueError("attribute must contain at least one alphanumeric character.")
        return cleaned

    @field_validator("value", "statement", mode="after")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("value and statement must not be empty.")
        return cleaned


class ExtractionOutput(StrictSchemaModel):
    """Structured LLM wrapper containing extracted candidate facts."""

    facts: list[ExtractedFact] = Field(default_factory=list)


class ReconcileDecision(StrictSchemaModel):
    """Structured LLM decision for reconciling a candidate fact against active memories."""

    action: ReconcileAction = Field(
        description="Action to apply: ADD, UPDATE, SUPERSEDE, DELETE, or NOOP."
    )
    target_id: str | None = Field(
        default=None,
        description="Existing memory ID for UPDATE, SUPERSEDE, DELETE, or NOOP; else null.",
    )
    updated_value: str | None = Field(
        default=None,
        description="Refined concise value when action is UPDATE; otherwise null.",
    )
    updated_statement: str | None = Field(
        default=None,
        description="Refined standalone sentence when action is UPDATE; otherwise null.",
    )
    reason: str = Field(description="Short explanation for the chosen reconciliation action.")


class IngestAction(BaseModel):
    """Single reconciliation outcome produced during ingestion."""

    action: ReconcileAction
    fact: ExtractedFact
    memory_id: str | None = None
    target_id: str | None = None
    reason: str = ""


class IngestResult(BaseModel):
    """Summary of turns stored, facts extracted, and memory actions applied during ingest."""

    user_id: str
    session_id: str
    turns_stored: int = 0
    extracted_count: int = 0
    actions: list[IngestAction] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    """Component scores explaining why a memory was recalled."""

    similarity: float
    recency: float
    importance: float
    keyword: float
    total: float


class RecalledMemory(BaseModel):
    """A recalled memory paired with its overall score and score breakdown."""

    memory: Memory
    score: float
    scores: ScoreBreakdown


class QueryRewriteOutput(StrictSchemaModel):
    """Structured LLM output containing 1-3 search phrases for recall."""

    phrases: list[str] = Field(
        description="1 to 3 concise search phrases or declarative statements to match memories."
    )


class DecayItem(BaseModel):
    """Decay evaluation of one active memory."""

    memory_id: str
    statement: str
    category: MemoryCategory
    importance: float
    access_count: int
    age_days: float
    half_life_days: float | None = None
    strength: float
    archived: bool = False


class DecayReport(BaseModel):
    """Outcome of one `run_decay` pass over a user's active memories."""

    user_id: str
    now: datetime
    threshold: float
    dry_run: bool = False
    evaluated: int = 0
    archived_count: int = 0
    items: list[DecayItem] = Field(default_factory=list)


class UserStats(BaseModel):
    """Per-namespace counts for memories, history events, turns, and sessions."""

    user_id: str
    total_memories: int = 0
    by_status: dict[str, int] = Field(default_factory=dict)
    active_by_category: dict[str, int] = Field(default_factory=dict)
    events: int = 0
    turns: int = 0
    sessions: int = 0
    first_activity: datetime | None = None
    last_activity: datetime | None = None
