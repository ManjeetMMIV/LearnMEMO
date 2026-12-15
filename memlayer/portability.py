"""Versioned JSON export/import of one user namespace (memories, history, optional turns).

Embeddings are not exported: they are model-specific and large. Import re-embeds every memory
statement with the current embedding model, so moving data between embedding models just works.
Imported records get fresh IDs (so importing into a namespace never collides with existing
rows), and `superseded_by`, `source_turn_id`, and event `memory_id` links are remapped.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from memlayer.llm import LLMProtocol
from memlayer.models import (
    ActorType,
    EventType,
    Memory,
    MemoryCategory,
    MemoryStatus,
    TurnRole,
    ensure_utc,
    new_id,
    utc_now,
)
from memlayer.store import MemoryStore

__all__ = [
    "EXPORT_FORMAT",
    "EXPORT_VERSION",
    "ExportBundle",
    "ExportedEvent",
    "ExportedMemory",
    "ExportedTurn",
    "ImportMode",
    "ImportResult",
    "export_user",
    "import_user",
]

EXPORT_FORMAT = "memlayer.export"
EXPORT_VERSION = 1
ImportMode = Literal["merge", "replace"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExportedMemory(_Strict):
    """One memory as written to an export file (no user_id, no embedding)."""

    id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    attribute: str = Field(min_length=1)
    value: str
    statement: str = Field(min_length=1)
    category: MemoryCategory
    importance: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    status: MemoryStatus
    valid_from: datetime
    valid_to: datetime | None = None
    superseded_by: str | None = None
    source_turn_id: str | None = None
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime
    access_count: int = Field(ge=0)


class ExportedEvent(_Strict):
    """One history event as written to an export file."""

    id: str = Field(min_length=1)
    memory_id: str = Field(min_length=1)
    event: EventType
    old_value: str | None = None
    new_value: str | None = None
    reason: str = ""
    actor: ActorType
    created_at: datetime


class ExportedTurn(_Strict):
    """One conversation turn as written to an export file."""

    id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    role: TurnRole
    content: str
    created_at: datetime


class ExportBundle(_Strict):
    """Versioned export file for one user namespace."""

    format: Literal["memlayer.export"] = EXPORT_FORMAT
    version: Literal[1] = EXPORT_VERSION
    exported_at: datetime
    source_user_id: str = Field(min_length=1)
    embed_model: str = ""
    includes_turns: bool = False
    includes_deleted: bool = False
    memories: list[ExportedMemory] = Field(default_factory=list)
    events: list[ExportedEvent] = Field(default_factory=list)
    turns: list[ExportedTurn] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_references(self) -> ExportBundle:
        memory_ids = [m.id for m in self.memories]
        if len(set(memory_ids)) != len(memory_ids):
            raise ValueError("Duplicate memory ids in export.")
        known = set(memory_ids)
        for ev in self.events:
            if ev.memory_id not in known:
                raise ValueError(f"Event {ev.id!r} references unknown memory {ev.memory_id!r}.")
        for mem in self.memories:
            if mem.superseded_by is not None and mem.superseded_by not in known:
                raise ValueError(
                    f"Memory {mem.id!r} is superseded_by unknown memory {mem.superseded_by!r}."
                )
        turn_ids = [t.id for t in self.turns]
        if len(set(turn_ids)) != len(turn_ids):
            raise ValueError("Duplicate turn ids in export.")
        return self


class ImportResult(BaseModel):
    """Counts describing what an import changed."""

    user_id: str
    mode: ImportMode
    memories_imported: int = 0
    memories_skipped: int = 0
    events_imported: int = 0
    turns_imported: int = 0
    turns_skipped: int = 0
    reembedded: int = 0
    embed_model_changed: bool = False


def export_user(
    user_id: str,
    *,
    store: MemoryStore,
    embed_model: str = "",
    include_turns: bool = True,
    include_deleted: bool = False,
    now: datetime | None = None,
) -> ExportBundle:
    """Export `user_id`'s namespace as an :class:`ExportBundle`.

    Soft-deleted memories (and their events) are left out unless `include_deleted=True`, so
    data the user asked to forget does not leak into export files by default.
    """
    memories = store.list_memories(user_id)
    if not include_deleted:
        memories = [m for m in memories if m.status != "deleted"]
    memories.sort(key=lambda m: (m.created_at, m.id))
    kept_ids = {m.id for m in memories}

    exported_memories = [
        ExportedMemory.model_validate(
            {
                **m.model_dump(exclude={"embedding", "user_id"}),
                "superseded_by": m.superseded_by if m.superseded_by in kept_ids else None,
            }
        )
        for m in memories
    ]
    events = [
        ExportedEvent.model_validate(ev.model_dump(exclude={"user_id"}))
        for ev in store.list_events(user_id)
        if ev.memory_id in kept_ids
    ]
    turns = (
        [
            ExportedTurn.model_validate(t.model_dump(exclude={"user_id"}))
            for t in store.list_turns(user_id)
        ]
        if include_turns
        else []
    )
    return ExportBundle(
        exported_at=ensure_utc(now) if now is not None else utc_now(),
        source_user_id=user_id,
        embed_model=embed_model,
        includes_turns=include_turns,
        includes_deleted=include_deleted,
        memories=exported_memories,
        events=events,
        turns=turns,
    )


def _memory_key(subject: str, attribute: str, value: str, status: str) -> tuple[str, ...]:
    return (subject.strip().lower(), attribute.strip().lower(), value.strip().lower(), status)


def import_user(
    user_id: str,
    bundle: ExportBundle,
    *,
    mode: ImportMode = "merge",
    store: MemoryStore,
    llm: LLMProtocol,
    embed_model: str = "",
) -> ImportResult:
    """Import `bundle` into `user_id`'s namespace.

    - `replace`: delete the whole namespace first, then load the bundle.
    - `merge`: keep existing data; skip imported memories identical to an existing one
      (same subject, attribute, value, and status) and identical turns.
    Embeddings are computed before anything is written, so a failed embedding call leaves the
    namespace untouched. All writes happen in one transaction.
    """
    if mode not in ("merge", "replace"):
        raise ValueError(f"Invalid import mode: {mode!r}")

    existing_by_key: dict[tuple[str, ...], str] = {}
    existing_turns: set[tuple[str, str, str, datetime]] = set()
    if mode == "merge":
        for mem in store.list_memories(user_id):
            existing_by_key.setdefault(
                _memory_key(mem.subject, mem.attribute, mem.value, mem.status), mem.id
            )
        existing_turns = {
            (t.session_id, t.role, t.content, t.created_at) for t in store.list_turns(user_id)
        }

    id_map: dict[str, str] = {}
    to_insert: list[ExportedMemory] = []
    for mem in bundle.memories:
        match = existing_by_key.get(_memory_key(mem.subject, mem.attribute, mem.value, mem.status))
        if match is not None:
            id_map[mem.id] = match
        else:
            id_map[mem.id] = new_id()
            to_insert.append(mem)

    turn_map: dict[str, str] = {}
    turns_to_insert: list[ExportedTurn] = []
    for turn in bundle.turns:
        key = (turn.session_id, turn.role, turn.content, ensure_utc(turn.created_at))
        if key in existing_turns:
            continue
        turn_map[turn.id] = new_id()
        turns_to_insert.append(turn)

    vectors = llm.embed([m.statement for m in to_insert]) if to_insert else []
    inserted_ids = {id_map[m.id] for m in to_insert}

    result = ImportResult(
        user_id=user_id,
        mode=mode,
        memories_skipped=len(bundle.memories) - len(to_insert),
        turns_skipped=len(bundle.turns) - len(turns_to_insert),
        embed_model_changed=bool(bundle.embed_model and embed_model)
        and bundle.embed_model != embed_model,
    )

    with store.transaction():
        if mode == "replace":
            store.delete_user_namespace(user_id)

        for turn in turns_to_insert:
            store.add_turn(
                user_id,
                turn.session_id,
                turn.role,
                turn.content,
                turn_id=turn_map[turn.id],
                created_at=turn.created_at,
            )

        for mem, vec in zip(to_insert, vectors, strict=True):
            record = Memory.model_validate(
                {
                    **mem.model_dump(),
                    "id": id_map[mem.id],
                    "user_id": user_id,
                    "embedding": [float(x) for x in vec],
                    "superseded_by": id_map.get(mem.superseded_by) if mem.superseded_by else None,
                    "source_turn_id": turn_map.get(mem.source_turn_id)
                    if mem.source_turn_id
                    else None,
                }
            )
            store.add_memory(user_id, record, log_add_event=False)

        for ev in bundle.events:
            target = id_map[ev.memory_id]
            if target not in inserted_ids:
                continue  # merged into an existing memory that already has its own history
            store.log_event(
                user_id,
                target,
                ev.event,
                old_value=ev.old_value,
                new_value=ev.new_value,
                reason=ev.reason,
                actor=ev.actor,
                created_at=ev.created_at,
            )
            result.events_imported += 1

    result.memories_imported = len(to_insert)
    result.turns_imported = len(turns_to_insert)
    result.reembedded = len(to_insert)
    return result
