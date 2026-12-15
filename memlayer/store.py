"""SQLite repository for MemLayer turns, memories, and audit events."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

import numpy as np

from memlayer.models import (
    ActorType,
    EventType,
    Memory,
    MemoryCategory,
    MemoryCreate,
    MemoryEvent,
    MemoryStatus,
    Turn,
    TurnRole,
    UserStats,
    ensure_utc,
    new_id,
    utc_now,
)

if TYPE_CHECKING:
    from memlayer.vector import VectorIndex


class MemoryNotFoundError(LookupError):
    """Raised when a requested memory ID does not exist."""


class NamespaceError(PermissionError):
    """Raised when accessing or mutating a memory across user namespaces."""


_VALID_STATUSES = frozenset(get_args(MemoryStatus))
_MEMORY_TEXT_COLUMNS = (
    "id, user_id, subject, attribute, value, statement, category, "
    "importance, confidence, status, valid_from, valid_to, superseded_by, "
    "source_turn_id, created_at, updated_at, last_accessed_at, access_count"
)
_UPDATABLE_MEMORY_FIELDS = frozenset(
    {
        "subject",
        "attribute",
        "value",
        "statement",
        "category",
        "importance",
        "confidence",
        "embedding",
        "status",
        "valid_from",
        "valid_to",
        "superseded_by",
        "source_turn_id",
        "last_accessed_at",
        "access_count",
    }
)


def serialize_embedding(vec: np.ndarray | Sequence[float]) -> bytes:
    """Serialize a 1D embedding vector to a contiguous little-endian float32 BLOB."""
    arr = np.asarray(vec, dtype="<f4").reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector must not be empty.")
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def deserialize_embedding(blob: bytes) -> np.ndarray:
    """Deserialize a float32 BLOB back into a writable 1D `np.float32` array."""
    if not blob or len(blob) % 4 != 0:
        raise ValueError(f"Invalid float32 embedding BLOB length: {len(blob)}")
    return np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)


def _require_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string.")
    return user_id


def _dt_to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return ensure_utc(dt).isoformat()


def _iso_to_dt(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    return ensure_utc(datetime.fromisoformat(raw))


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _memory_metadata(memory: Memory) -> dict[str, Any]:
    return {
        "category": memory.category,
        "subject": memory.subject,
        "attribute": memory.attribute,
        "status": memory.status,
        "importance": memory.importance,
        "confidence": memory.confidence,
    }


def _row_to_memory(row: sqlite3.Row, *, include_embedding: bool = True) -> Memory:
    embedding: list[float] | None = None
    if include_embedding and "embedding" in row.keys():
        blob: bytes | None = row["embedding"]
        embedding = deserialize_embedding(blob).tolist() if blob is not None else None
    return Memory(
        id=row["id"],
        user_id=row["user_id"],
        subject=row["subject"],
        attribute=row["attribute"],
        value=row["value"],
        statement=row["statement"],
        category=row["category"],
        importance=row["importance"],
        confidence=row["confidence"],
        embedding=embedding,
        status=row["status"],
        valid_from=_iso_to_dt(row["valid_from"]),  # type: ignore[arg-type]
        valid_to=_iso_to_dt(row["valid_to"]),
        superseded_by=row["superseded_by"],
        source_turn_id=row["source_turn_id"],
        created_at=_iso_to_dt(row["created_at"]),  # type: ignore[arg-type]
        updated_at=_iso_to_dt(row["updated_at"]),  # type: ignore[arg-type]
        last_accessed_at=_iso_to_dt(row["last_accessed_at"]),  # type: ignore[arg-type]
        access_count=row["access_count"],
    )


def _row_to_event(row: sqlite3.Row) -> MemoryEvent:
    return MemoryEvent(
        id=row["id"],
        memory_id=row["memory_id"],
        user_id=row["user_id"],
        event=row["event"],
        old_value=row["old_value"],
        new_value=row["new_value"],
        reason=row["reason"],
        actor=row["actor"],
        created_at=_iso_to_dt(row["created_at"]),  # type: ignore[arg-type]
    )


def _row_to_turn(row: sqlite3.Row) -> Turn:
    return Turn(
        id=row["id"],
        user_id=row["user_id"],
        session_id=row["session_id"],
        role=row["role"],
        content=row["content"],
        created_at=_iso_to_dt(row["created_at"]),  # type: ignore[arg-type]
    )


class MemoryStore:
    """SQLite persistence repository with strict per-user namespace enforcement."""

    def __init__(
        self,
        db_path: Path | str = Path("memlayer.db"),
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            self.db_path,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._pending_index_ops: list[Callable[[], None]] = []
        self._vector_indexes: list[VectorIndex] = []

        if vector_index is not None:
            self.attach_vector_index(vector_index)

        self._init_schema()

    def attach_vector_index(self, index: VectorIndex) -> None:
        """Register a vector index to receive transactional sync updates."""
        if index not in self._vector_indexes:
            self._vector_indexes.append(index)

    @property
    def vector_indexes(self) -> tuple[VectorIndex, ...]:
        """Return currently attached vector indexes."""
        return tuple(self._vector_indexes)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA temp_store = MEMORY;")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")
                self._conn.execute("PRAGMA cache_size = -32768;")
                self._conn.execute("PRAGMA mmap_size = 134217728;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turns_user_id
                    ON turns(user_id);
                CREATE INDEX IF NOT EXISTS idx_turns_user_session
                    ON turns(user_id, session_id);

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    attribute TEXT NOT NULL,
                    value TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    category TEXT NOT NULL,
                    importance REAL NOT NULL,
                    confidence REAL NOT NULL,
                    embedding BLOB,
                    status TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    superseded_by TEXT,
                    source_turn_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_memories_user_id
                    ON memories(user_id);
                CREATE INDEX IF NOT EXISTS idx_memories_status
                    ON memories(status);
                CREATE INDEX IF NOT EXISTS idx_memories_user_status
                    ON memories(user_id, status);
                CREATE INDEX IF NOT EXISTS idx_memories_slot
                    ON memories(user_id, subject, attribute);
                CREATE INDEX IF NOT EXISTS idx_memories_text_cover
                    ON memories(
                        user_id, status, id, subject, attribute, value, statement, updated_at
                    );

                CREATE TABLE IF NOT EXISTS memory_events (
                    id TEXT PRIMARY KEY,
                    memory_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    old_value TEXT,
                    new_value TEXT,
                    reason TEXT NOT NULL DEFAULT '',
                    actor TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(memory_id) REFERENCES memories(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_events_memory_id
                    ON memory_events(memory_id);
                CREATE INDEX IF NOT EXISTS idx_events_user_id
                    ON memory_events(user_id);
                """
            )

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Run operations atomically; flush vector sync hooks only on outer commit."""
        with self._lock:
            is_outer = self._tx_depth == 0
            savepoint = f"sp_{self._tx_depth}"
            if is_outer:
                self._conn.execute("BEGIN IMMEDIATE;")
            else:
                self._conn.execute(f"SAVEPOINT {savepoint};")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                self._tx_depth -= 1
                if is_outer:
                    self._conn.execute("ROLLBACK;")
                    self._pending_index_ops.clear()
                else:
                    self._conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint};")
                    self._conn.execute(f"RELEASE SAVEPOINT {savepoint};")
                raise
            else:
                self._tx_depth -= 1
                if is_outer:
                    self._conn.execute("COMMIT;")
                    ops = self._pending_index_ops.copy()
                    self._pending_index_ops.clear()
                    for op in ops:
                        op()
                else:
                    self._conn.execute(f"RELEASE SAVEPOINT {savepoint};")

    def _enqueue_index_op(self, op: Callable[[], None]) -> None:
        if not self._vector_indexes:
            return
        if self._tx_depth > 0:
            self._pending_index_ops.append(op)
        else:
            op()

    def _sync_memory_index(self, memory: Memory) -> None:
        if not self._vector_indexes:
            return

        def _apply() -> None:
            for index in self._vector_indexes:
                is_loaded = getattr(index, "is_user_loaded", None)
                if callable(is_loaded) and not is_loaded(memory.user_id):
                    continue
                if memory.status == "active" and memory.embedding is not None:
                    index.upsert(
                        memory.user_id,
                        memory.id,
                        np.asarray(memory.embedding, dtype=np.float32),
                        _memory_metadata(memory),
                    )
                else:
                    index.remove(memory.user_id, memory.id)

        self._enqueue_index_op(_apply)

    def _invalidate_user_indexes(self, user_id: str) -> None:
        if not self._vector_indexes:
            return

        def _apply() -> None:
            for index in self._vector_indexes:
                index.invalidate_user(user_id)

        self._enqueue_index_op(_apply)

    def _assert_memory_owner(self, user_id: str, memory_id: str) -> sqlite3.Row:
        _require_user_id(user_id)
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ? AND user_id = ?",
            (memory_id, user_id),
        ).fetchone()
        if row is not None:
            return row

        exists = self._conn.execute(
            "SELECT 1 FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if exists is not None:
            raise NamespaceError(
                f"Memory {memory_id!r} belongs to another user namespace, not {user_id!r}."
            )
        raise MemoryNotFoundError(f"Memory {memory_id!r} does not exist.")

    def add_turn(
        self,
        user_id: str,
        session_id: str,
        role: TurnRole,
        content: str,
        *,
        turn_id: str | None = None,
        created_at: datetime | None = None,
    ) -> Turn:
        """Persist a conversation turn scoped to `(user_id, session_id)`."""
        _require_user_id(user_id)
        turn = Turn(
            id=turn_id or new_id(),
            user_id=user_id,
            session_id=session_id,
            role=role,
            content=content,
            created_at=ensure_utc(created_at) if created_at is not None else utc_now(),
        )
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO turns (id, user_id, session_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    turn.id,
                    turn.user_id,
                    turn.session_id,
                    turn.role,
                    turn.content,
                    _dt_to_iso(turn.created_at),
                ),
            )
        return turn

    def list_turns(self, user_id: str, session_id: str | None = None) -> list[Turn]:
        """List conversation turns for `user_id`, optionally filtered by `session_id`."""
        _require_user_id(user_id)
        sql = "SELECT * FROM turns WHERE user_id = ?"
        params: list[Any] = [user_id]
        if session_id is not None:
            sql += " AND session_id = ?"
            params.append(session_id)
        sql += " ORDER BY created_at ASC, rowid ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_turn(row) for row in rows]

    def add_memory(
        self,
        user_id: str,
        memory: MemoryCreate | Memory,
        *,
        actor: ActorType = "system",
        reason: str = "created",
        log_add_event: bool = True,
    ) -> Memory:
        """Insert a memory for `user_id` and optionally log an `ADD` history event."""
        _require_user_id(user_id)
        if isinstance(memory, Memory):
            if memory.user_id != user_id:
                raise NamespaceError(
                    f"Memory.user_id {memory.user_id!r} does not match target user {user_id!r}."
                )
            record = memory
        else:
            created = memory.created_at or memory.valid_from
            updated = memory.updated_at or created
            accessed = memory.last_accessed_at or created
            record = Memory(
                id=memory.id,
                user_id=user_id,
                subject=memory.subject,
                attribute=memory.attribute,
                value=memory.value,
                statement=memory.statement,
                category=memory.category,
                importance=memory.importance,
                confidence=memory.confidence,
                embedding=memory.embedding,
                status=memory.status,
                valid_from=memory.valid_from,
                valid_to=memory.valid_to,
                superseded_by=memory.superseded_by,
                source_turn_id=memory.source_turn_id,
                created_at=created,
                updated_at=updated,
                last_accessed_at=accessed,
                access_count=memory.access_count,
            )

        blob = serialize_embedding(record.embedding) if record.embedding is not None else None
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO memories (
                    id, user_id, subject, attribute, value, statement, category,
                    importance, confidence, embedding, status, valid_from, valid_to,
                    superseded_by, source_turn_id, created_at, updated_at,
                    last_accessed_at, access_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.user_id,
                    record.subject,
                    record.attribute,
                    record.value,
                    record.statement,
                    record.category,
                    record.importance,
                    record.confidence,
                    blob,
                    record.status,
                    _dt_to_iso(record.valid_from),
                    _dt_to_iso(record.valid_to),
                    record.superseded_by,
                    record.source_turn_id,
                    _dt_to_iso(record.created_at),
                    _dt_to_iso(record.updated_at),
                    _dt_to_iso(record.last_accessed_at),
                    record.access_count,
                ),
            )
            if log_add_event:
                self.log_event(
                    user_id,
                    record.id,
                    "ADD",
                    old_value=None,
                    new_value=record.value,
                    reason=reason,
                    actor=actor,
                    created_at=record.created_at,
                )
            self._sync_memory_index(record)
        return record

    def get_memory(self, user_id: str, memory_id: str) -> Memory:
        """Fetch one memory scoped strictly to `user_id`."""
        with self._lock:
            row = self._assert_memory_owner(user_id, memory_id)
            return _row_to_memory(row)

    def list_memories(
        self,
        user_id: str,
        status: MemoryStatus | Sequence[MemoryStatus] | None = None,
        category: MemoryCategory | None = None,
        search: str | None = None,
    ) -> list[Memory]:
        """List memories for `user_id` with optional status, category, and text filters."""
        _require_user_id(user_id)
        sql = "SELECT * FROM memories WHERE user_id = ?"
        params: list[Any] = [user_id]

        if status is not None:
            if isinstance(status, str):
                if status not in _VALID_STATUSES:
                    raise ValueError(f"Invalid memory status: {status!r}")
                sql += " AND status = ?"
                params.append(status)
            else:
                statuses = list(status)
                if not statuses:
                    return []
                for s in statuses:
                    if s not in _VALID_STATUSES:
                        raise ValueError(f"Invalid memory status: {s!r}")
                placeholders = ", ".join("?" for _ in statuses)
                sql += f" AND status IN ({placeholders})"
                params.extend(statuses)

        if category is not None:
            sql += " AND category = ?"
            params.append(category)

        if search is not None and search.strip():
            pattern = f"%{_escape_like(search.strip())}%"
            sql += (
                " AND (subject LIKE ? ESCAPE '\\'"
                " OR attribute LIKE ? ESCAPE '\\'"
                " OR value LIKE ? ESCAPE '\\'"
                " OR statement LIKE ? ESCAPE '\\')"
            )
            params.extend([pattern, pattern, pattern, pattern])

        sql += " ORDER BY updated_at DESC, created_at DESC, rowid DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_memory(row) for row in rows]

    def update_memory_fields(
        self,
        user_id: str,
        memory_id: str,
        *,
        updated_at: datetime | None = None,
        **fields: Any,
    ) -> Memory:
        """Update whitelisted fields on a memory owned by `user_id`."""
        unknown = set(fields) - _UPDATABLE_MEMORY_FIELDS
        if unknown:
            raise ValueError(f"Cannot update non-updatable memory fields: {sorted(unknown)}")

        with self.transaction():
            row = self._assert_memory_owner(user_id, memory_id)
            current = _row_to_memory(row)
            if not fields and updated_at is None:
                return current

            merged = current.model_dump()
            for key, val in fields.items():
                if key == "embedding" and isinstance(val, np.ndarray):
                    merged[key] = val.astype(np.float32).tolist()
                else:
                    merged[key] = val
            merged["updated_at"] = (
                ensure_utc(updated_at) if updated_at is not None else utc_now()
            )
            updated = Memory.model_validate(merged)

            blob = serialize_embedding(updated.embedding) if updated.embedding is not None else None
            self._conn.execute(
                """
                UPDATE memories SET
                    subject = ?,
                    attribute = ?,
                    value = ?,
                    statement = ?,
                    category = ?,
                    importance = ?,
                    confidence = ?,
                    embedding = ?,
                    status = ?,
                    valid_from = ?,
                    valid_to = ?,
                    superseded_by = ?,
                    source_turn_id = ?,
                    updated_at = ?,
                    last_accessed_at = ?,
                    access_count = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    updated.subject,
                    updated.attribute,
                    updated.value,
                    updated.statement,
                    updated.category,
                    updated.importance,
                    updated.confidence,
                    blob,
                    updated.status,
                    _dt_to_iso(updated.valid_from),
                    _dt_to_iso(updated.valid_to),
                    updated.superseded_by,
                    updated.source_turn_id,
                    _dt_to_iso(updated.updated_at),
                    _dt_to_iso(updated.last_accessed_at),
                    updated.access_count,
                    memory_id,
                    user_id,
                ),
            )
            self._sync_memory_index(updated)
        return updated

    def set_status(
        self,
        user_id: str,
        memory_id: str,
        status: MemoryStatus,
        *,
        valid_to: datetime | None = None,
        superseded_by: str | None = None,
        updated_at: datetime | None = None,
    ) -> Memory:
        """Transition a memory's lifecycle status and synchronize vector indexes."""
        if status not in _VALID_STATUSES:
            raise ValueError(f"Invalid memory status: {status!r}")

        ts = ensure_utc(updated_at) if updated_at is not None else utc_now()
        updates: dict[str, Any] = {"status": status}
        if status == "superseded":
            updates["valid_to"] = ensure_utc(valid_to) if valid_to is not None else ts
            updates["superseded_by"] = superseded_by
        elif status == "active":
            updates["valid_to"] = ensure_utc(valid_to) if valid_to is not None else None
            updates["superseded_by"] = superseded_by
        else:
            if valid_to is not None:
                updates["valid_to"] = ensure_utc(valid_to)
            if superseded_by is not None:
                updates["superseded_by"] = superseded_by

        return self.update_memory_fields(user_id, memory_id, updated_at=ts, **updates)

    def delete_memory(
        self,
        user_id: str,
        memory_id: str,
        *,
        hard: bool = False,
        reason: str = "deleted by user",
        actor: ActorType = "user",
        deleted_at: datetime | None = None,
    ) -> Memory | None:
        """Soft-delete (`status='deleted'`) or permanently remove a memory owned by `user_id`."""
        ts = ensure_utc(deleted_at) if deleted_at is not None else utc_now()
        with self.transaction():
            row = self._assert_memory_owner(user_id, memory_id)
            current = _row_to_memory(row, include_embedding=False)
            if not hard:
                updated = self.set_status(
                    user_id,
                    memory_id,
                    "deleted",
                    valid_to=ts,
                    updated_at=ts,
                )
                self.log_event(
                    user_id,
                    memory_id,
                    "DELETE",
                    old_value=current.value,
                    new_value=None,
                    reason=reason,
                    actor=actor,
                    created_at=ts,
                )
                return updated

            self._conn.execute(
                "DELETE FROM memory_events WHERE memory_id = ? AND user_id = ?",
                (memory_id, user_id),
            )
            self._conn.execute(
                "DELETE FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            )

            def _remove_from_indexes() -> None:
                for index in self._vector_indexes:
                    index.remove(user_id, memory_id)

            self._enqueue_index_op(_remove_from_indexes)
            return None

    def log_event(
        self,
        user_id: str,
        memory_id: str,
        event: EventType,
        *,
        old_value: str | None = None,
        new_value: str | None = None,
        reason: str = "",
        actor: ActorType = "system",
        created_at: datetime | None = None,
    ) -> MemoryEvent:
        """Append a lifecycle audit event for `memory_id` owned by `user_id`."""
        with self.transaction():
            self._assert_memory_owner(user_id, memory_id)
            record = MemoryEvent(
                id=new_id(),
                memory_id=memory_id,
                user_id=user_id,
                event=event,
                old_value=old_value,
                new_value=new_value,
                reason=reason,
                actor=actor,
                created_at=ensure_utc(created_at) if created_at is not None else utc_now(),
            )
            self._conn.execute(
                """
                INSERT INTO memory_events (
                    id, memory_id, user_id, event, old_value, new_value,
                    reason, actor, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.memory_id,
                    record.user_id,
                    record.event,
                    record.old_value,
                    record.new_value,
                    record.reason,
                    record.actor,
                    _dt_to_iso(record.created_at),
                ),
            )
        return record

    def get_history(self, user_id: str, memory_id: str) -> list[MemoryEvent]:
        """Return chronological history events for `memory_id` owned by `user_id`."""
        with self._lock:
            self._assert_memory_owner(user_id, memory_id)
            rows = self._conn.execute(
                """
                SELECT * FROM memory_events
                WHERE memory_id = ? AND user_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (memory_id, user_id),
            ).fetchall()
        return [_row_to_event(row) for row in rows]

    def list_events(self, user_id: str) -> list[MemoryEvent]:
        """Return every history event in `user_id`'s namespace, oldest first."""
        _require_user_id(user_id)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memory_events WHERE user_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (user_id,),
            ).fetchall()
        return [_row_to_event(row) for row in rows]

    def get_user_stats(self, user_id: str) -> UserStats:
        """Return memory/event/turn counts and activity range for `user_id` only."""
        _require_user_id(user_id)
        with self._lock:
            status_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM memories WHERE user_id = ? GROUP BY status",
                (user_id,),
            ).fetchall()
            category_rows = self._conn.execute(
                """
                SELECT category, COUNT(*) AS n FROM memories
                WHERE user_id = ? AND status = 'active' GROUP BY category
                """,
                (user_id,),
            ).fetchall()
            events = self._conn.execute(
                "SELECT COUNT(*) FROM memory_events WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            turn_row = self._conn.execute(
                """
                SELECT COUNT(*) AS n, COUNT(DISTINCT session_id) AS sessions
                FROM turns WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            span = self._conn.execute(
                """
                SELECT MIN(ts) AS first_ts, MAX(ts) AS last_ts FROM (
                    SELECT created_at AS ts FROM memories WHERE user_id = ?
                    UNION ALL SELECT updated_at FROM memories WHERE user_id = ?
                    UNION ALL SELECT created_at FROM turns WHERE user_id = ?
                    UNION ALL SELECT created_at FROM memory_events WHERE user_id = ?
                )
                """,
                (user_id, user_id, user_id, user_id),
            ).fetchone()
        by_status = {row["status"]: row["n"] for row in status_rows}
        return UserStats(
            user_id=user_id,
            total_memories=sum(by_status.values()),
            by_status=by_status,
            active_by_category={row["category"]: row["n"] for row in category_rows},
            events=events,
            turns=turn_row["n"],
            sessions=turn_row["sessions"],
            first_activity=_iso_to_dt(span["first_ts"]),
            last_activity=_iso_to_dt(span["last_ts"]),
        )

    def find_by_slot(
        self,
        user_id: str,
        subject: str,
        attribute: str,
        status: MemoryStatus | None = "active",
    ) -> list[Memory]:
        """Find memories matching `(user_id, subject, attribute)` (default `status='active'`)."""
        _require_user_id(user_id)
        sql = (
            "SELECT * FROM memories"
            " WHERE user_id = ? AND LOWER(subject) = LOWER(?) AND LOWER(attribute) = LOWER(?)"
        )
        params: list[Any] = [user_id, subject, attribute]
        if status is not None:
            if status not in _VALID_STATUSES:
                raise ValueError(f"Invalid memory status: {status!r}")
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY updated_at DESC, created_at DESC, rowid DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_memory(row) for row in rows]

    def list_users(self) -> list[str]:
        """Return sorted distinct `user_id` namespaces across memories and turns."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT DISTINCT user_id FROM memories
                UNION
                SELECT DISTINCT user_id FROM turns
                ORDER BY user_id ASC
                """
            ).fetchall()
        return [row["user_id"] for row in rows]

    def delete_user_namespace(self, user_id: str) -> int:
        """Delete all events, memories, and turns for `user_id`; return deleted memory count."""
        _require_user_id(user_id)
        with self.transaction():
            self._conn.execute("DELETE FROM memory_events WHERE user_id = ?", (user_id,))
            cur = self._conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            deleted_memories = cur.rowcount
            self._conn.execute("DELETE FROM turns WHERE user_id = ?", (user_id,))
            self._invalidate_user_indexes(user_id)
        return deleted_memories

    def get_memories_by_ids(
        self,
        user_id: str,
        memory_ids: Sequence[str],
        *,
        include_embedding: bool = False,
    ) -> dict[str, Memory]:
        """Fetch multiple memories owned by `user_id` keyed by ID."""
        _require_user_id(user_id)
        unique_ids = list(dict.fromkeys(memory_ids))
        if not unique_ids:
            return {}

        cols = "*" if include_embedding else _MEMORY_TEXT_COLUMNS
        found: dict[str, Memory] = {}
        with self._lock:
            for start in range(0, len(unique_ids), 500):
                chunk = unique_ids[start : start + 500]
                placeholders = ", ".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT {cols} FROM memories WHERE user_id = ? AND id IN ({placeholders})",
                    [user_id, *chunk],
                ).fetchall()
                for row in rows:
                    mem = _row_to_memory(row, include_embedding=include_embedding)
                    found[mem.id] = mem
        return found

    def find_keyword_candidate_ids(
        self,
        user_id: str,
        tokens: Sequence[str],
        *,
        statuses: Sequence[MemoryStatus] = ("active",),
        limit: int = 40,
    ) -> list[str]:
        """Return memory IDs matching any query token, ordered by token-hit count."""
        _require_user_id(user_id)
        if not tokens or not statuses or limit <= 0:
            return []
        for s in statuses:
            if s not in _VALID_STATUSES:
                raise ValueError(f"Invalid memory status: {s!r}")

        unique_tokens = list(dict.fromkeys(tok.strip() for tok in tokens if tok.strip()))
        if not unique_tokens:
            return []

        status_ph = ", ".join("?" for _ in statuses)
        combined_expr = "(subject || ' ' || attribute || ' ' || value || ' ' || statement)"
        like_clauses = [f"{combined_expr} LIKE ? ESCAPE '\\'" for _ in unique_tokens]
        score_expr = " + ".join(f"({clause})" for clause in like_clauses)
        where_or = " OR ".join(like_clauses)
        patterns = [f"%{_escape_like(tok)}%" for tok in unique_tokens]

        sql = (
            f"SELECT id FROM memories "
            f"WHERE user_id = ? AND status IN ({status_ph}) AND ({where_or}) "
            f"ORDER BY ({score_expr}) DESC, updated_at DESC LIMIT ?"
        )
        params: list[Any] = [user_id, *statuses, *patterns, *patterns, limit]
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [row["id"] for row in rows]

    def list_memory_ids_by_status(
        self,
        user_id: str,
        status: MemoryStatus,
    ) -> list[str]:
        """Return memory IDs for `user_id` matching `status` without loading BLOBs."""
        _require_user_id(user_id)
        if status not in _VALID_STATUSES:
            raise ValueError(f"Invalid memory status: {status!r}")
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM memories WHERE user_id = ? AND status = ?",
                (user_id, status),
            ).fetchall()
        return [row["id"] for row in rows]

    def record_access(
        self,
        user_id: str,
        memory_ids: Sequence[str],
        *,
        accessed_at: datetime | None = None,
    ) -> datetime:
        """Update `last_accessed_at` and increment `access_count` for recalled memories."""
        _require_user_id(user_id)
        ts = ensure_utc(accessed_at) if accessed_at is not None else utc_now()
        unique_ids = list(dict.fromkeys(memory_ids))
        if not unique_ids:
            return ts

        ts_iso = _dt_to_iso(ts)
        with self.transaction():
            for start in range(0, len(unique_ids), 500):
                chunk = unique_ids[start : start + 500]
                placeholders = ", ".join("?" for _ in chunk)
                self._conn.execute(
                    f"""
                    UPDATE memories
                    SET last_accessed_at = ?, access_count = access_count + 1
                    WHERE user_id = ? AND id IN ({placeholders})
                    """,
                    [ts_iso, user_id, *chunk],
                )
        return ts
