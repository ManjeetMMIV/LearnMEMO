"""Vector index protocol and lazy per-user NumPy cosine similarity index."""

from __future__ import annotations

import threading
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from memlayer.models import VectorMatch

if TYPE_CHECKING:
    from memlayer.store import MemoryStore

FilterSpec = dict[str, Any] | Callable[[dict[str, Any]], bool] | None


def _normalize_1d(vec: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Vector must not be empty.")
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        return (arr / norm).astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=True)


def _matches_filter(metadata: dict[str, Any], filter_spec: FilterSpec) -> bool:
    explicit_status = isinstance(filter_spec, dict) and "status" in filter_spec
    if not explicit_status and metadata.get("status", "active") != "active":
        return False

    if filter_spec is None:
        return True
    if callable(filter_spec):
        return bool(filter_spec(metadata))

    for key, expected in filter_spec.items():
        actual = metadata.get(key)
        if isinstance(expected, Collection) and not isinstance(expected, (str, bytes)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


@dataclass
class _UserBucket:
    vectors: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    ids: list[str] = field(default_factory=list)
    matrix: np.ndarray | None = None
    dirty: bool = True
    has_non_active: bool = False

    def ensure_matrix(self) -> tuple[list[str], np.ndarray | None]:
        if not self.dirty:
            return self.ids, self.matrix
        if not self.vectors:
            self.ids = []
            self.matrix = None
            self.dirty = False
            return self.ids, self.matrix

        self.ids = list(self.vectors.keys())
        self.matrix = np.vstack([self.vectors[mid] for mid in self.ids]).astype(
            np.float32, copy=False
        )
        self.dirty = False
        return self.ids, self.matrix


@runtime_checkable
class VectorIndex(Protocol):
    """Protocol for per-user vector similarity indexes."""

    def upsert(
        self,
        user_id: str,
        memory_id: str,
        vec: np.ndarray | Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None: ...

    def remove(self, user_id: str, memory_id: str) -> None: ...

    def invalidate_user(self, user_id: str) -> None: ...

    def search(
        self,
        user_id: str,
        vec: np.ndarray | Sequence[float],
        k: int = 8,
        filter: FilterSpec = None,
    ) -> list[VectorMatch]: ...


class NumpyIndex:
    """In-memory brute-force cosine similarity index loaded lazily per user."""

    def __init__(self, store: MemoryStore | None = None) -> None:
        self._store = store
        self._users: dict[str, _UserBucket] = {}
        self._lock = threading.RLock()
        if store is not None:
            store.attach_vector_index(self)

    def is_user_loaded(self, user_id: str) -> bool:
        """Return whether `user_id`'s active embeddings are currently cached in memory."""
        with self._lock:
            return user_id in self._users

    @property
    def loaded_users(self) -> set[str]:
        """Return the set of `user_id` namespaces currently loaded in memory."""
        with self._lock:
            return set(self._users.keys())

    def _load_user(self, user_id: str) -> _UserBucket:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        bucket = _UserBucket()
        if self._store is not None:
            memories = self._store.list_memories(user_id, status="active")
            for mem in memories:
                if mem.embedding is None:
                    continue
                bucket.vectors[mem.id] = _normalize_1d(mem.embedding)
                bucket.metadata[mem.id] = {
                    "category": mem.category,
                    "subject": mem.subject,
                    "attribute": mem.attribute,
                    "status": mem.status,
                    "importance": mem.importance,
                    "confidence": mem.confidence,
                }
        self._users[user_id] = bucket
        return bucket

    def upsert(
        self,
        user_id: str,
        memory_id: str,
        vec: np.ndarray | Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a normalized vector for `(user_id, memory_id)`."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id must be a non-empty string.")

        norm_vec = _normalize_1d(vec)
        with self._lock:
            bucket = self._users.get(user_id)
            if bucket is None:
                bucket = self._load_user(user_id)
            if bucket.vectors:
                first_vec = next(iter(bucket.vectors.values()))
                if first_vec.shape != norm_vec.shape:
                    raise ValueError(
                        f"Vector dimension mismatch: expected {first_vec.shape[0]}, "
                        f"got {norm_vec.shape[0]}"
                    )
            bucket.vectors[memory_id] = norm_vec
            meta = dict(metadata) if metadata is not None else {}
            bucket.metadata[memory_id] = meta
            if meta.get("status", "active") != "active":
                bucket.has_non_active = True
            bucket.dirty = True

    def remove(self, user_id: str, memory_id: str) -> None:
        """Remove `memory_id` from `user_id`'s cached vectors if loaded."""
        with self._lock:
            bucket = self._users.get(user_id)
            if bucket is None:
                return
            removed = bucket.vectors.pop(memory_id, None)
            bucket.metadata.pop(memory_id, None)
            if removed is not None:
                bucket.dirty = True

    def invalidate_user(self, user_id: str) -> None:
        """Evict `user_id` from the in-memory index so the next search reloads lazily."""
        with self._lock:
            self._users.pop(user_id, None)

    def search(
        self,
        user_id: str,
        vec: np.ndarray | Sequence[float],
        k: int = 8,
        filter: FilterSpec = None,
    ) -> list[VectorMatch]:
        """Return top-`k` cosine similarity matches strictly within `user_id`."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        if k <= 0:
            return []

        query = _normalize_1d(vec)
        with self._lock:
            bucket = self._users.get(user_id)
            if bucket is None:
                bucket = self._load_user(user_id)
            ids, matrix = bucket.ensure_matrix()
            if matrix is None or not ids:
                return []
            if matrix.shape[1] != query.shape[0]:
                raise ValueError(
                    f"Query dimension {query.shape[0]} does not match index dimension "
                    f"{matrix.shape[1]}."
                )

            scores = matrix @ query
            if filter is None and not bucket.has_non_active:
                if len(ids) <= k:
                    top_indices = np.argsort(-scores)
                else:
                    part = np.argpartition(scores, -k)[-k:]
                    top_indices = part[np.argsort(-scores[part])]
                return [
                    VectorMatch(
                        memory_id=ids[int(idx)],
                        score=float(scores[int(idx)]),
                        metadata=dict(bucket.metadata.get(ids[int(idx)], {})),
                    )
                    for idx in top_indices
                ]

            candidates: list[tuple[int, float]] = []
            for idx, mid in enumerate(ids):
                meta = bucket.metadata.get(mid, {})
                if _matches_filter(meta, filter):
                    candidates.append((idx, float(scores[idx])))

            if not candidates:
                return []

            candidates.sort(key=lambda item: item[1], reverse=True)
            top = candidates[:k]
            return [
                VectorMatch(
                    memory_id=ids[idx],
                    score=score,
                    metadata=dict(bucket.metadata.get(ids[idx], {})),
                )
                for idx, score in top
            ]

    def score_ids(
        self,
        user_id: str,
        memory_ids: Sequence[str],
        vec: np.ndarray | Sequence[float],
    ) -> dict[str, float]:
        """Compute exact cosine similarity for specific `memory_ids` owned by `user_id`."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        if not memory_ids:
            return {}

        query = _normalize_1d(vec)
        with self._lock:
            bucket = self._users.get(user_id)
            if bucket is None:
                bucket = self._load_user(user_id)
            scores: dict[str, float] = {}
            for mid in memory_ids:
                stored = bucket.vectors.get(mid)
                if stored is None or stored.shape != query.shape:
                    continue
                scores[mid] = float(np.dot(stored, query))
            return scores
