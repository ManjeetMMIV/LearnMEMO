"""Memory decay: archive low-strength memories (e.g. stale trivia) without deleting them.

strength = importance * 0.5 ** (days_since_last_access / half_life) * access_boost
access_boost = 1 + decay_access_boost * ln(1 + access_count), and strength is capped at 1.0.

Categories without a configured half-life never decay. Archived memories are excluded from
recall (only `active` memories are indexed) and can be restored with `restore_memory`.
"""

from __future__ import annotations

import math
from datetime import datetime

from memlayer.config import Settings, get_settings
from memlayer.models import ActorType, DecayItem, DecayReport, Memory, ensure_utc, utc_now
from memlayer.store import MemoryStore

__all__ = ["memory_strength", "restore_memory", "run_decay"]


def memory_strength(
    memory: Memory,
    now: datetime,
    half_life_days: float | None,
    *,
    access_boost: float = 0.25,
) -> tuple[float, float]:
    """Return `(strength, age_days)` for `memory` at time `now`.

    Without a half-life the memory does not decay, so its strength is its boosted importance.
    """
    age_days = max(0.0, (ensure_utc(now) - memory.last_accessed_at).total_seconds() / 86400.0)
    boost = 1.0 + access_boost * math.log1p(memory.access_count)
    retention = 1.0 if not half_life_days else 0.5 ** (age_days / half_life_days)
    return min(1.0, memory.importance * retention * boost), age_days


def run_decay(
    user_id: str,
    now: datetime | None = None,
    *,
    store: MemoryStore,
    settings: Settings | None = None,
    dry_run: bool = False,
) -> DecayReport:
    """Archive `user_id`'s active memories whose strength falls below the threshold.

    Each archive sets `status='archived'` and logs an `ARCHIVE` event; nothing is hard-deleted.
    With `dry_run=True` strengths are computed and reported but nothing changes.
    """
    cfg = settings if settings is not None else get_settings()
    ts = ensure_utc(now) if now is not None else utc_now()
    threshold = cfg.decay_archive_threshold
    report = DecayReport(user_id=user_id, now=ts, threshold=threshold, dry_run=dry_run)

    for mem in store.list_memories(user_id, status="active"):
        half_life = cfg.decay_half_life_days.get(mem.category)
        strength, age_days = memory_strength(
            mem, ts, half_life, access_boost=cfg.decay_access_boost
        )
        should_archive = half_life is not None and strength < threshold
        report.items.append(
            DecayItem(
                memory_id=mem.id,
                statement=mem.statement,
                category=mem.category,
                importance=mem.importance,
                access_count=mem.access_count,
                age_days=round(age_days, 2),
                half_life_days=half_life,
                strength=round(strength, 4),
                archived=should_archive,
            )
        )
        if should_archive and not dry_run:
            with store.transaction():
                store.set_status(user_id, mem.id, "archived", updated_at=ts)
                store.log_event(
                    user_id,
                    mem.id,
                    "ARCHIVE",
                    old_value=mem.value,
                    new_value=None,
                    reason=(
                        f"decay: strength {strength:.3f} < {threshold:.2f} "
                        f"({mem.category}, half-life {half_life:g}d, idle {age_days:.0f}d)"
                    ),
                    actor="system",
                    created_at=ts,
                )

    report.evaluated = len(report.items)
    report.archived_count = sum(1 for item in report.items if item.archived)
    report.items.sort(key=lambda item: item.strength)
    return report


def restore_memory(
    user_id: str,
    memory_id: str,
    *,
    store: MemoryStore,
    now: datetime | None = None,
    actor: ActorType = "user",
    reason: str = "restored from archive",
) -> Memory:
    """Return an archived memory to `active` and log a `RESTORE` event.

    `last_accessed_at` is reset to the restore time so the next decay pass does not re-archive
    it at once. The restore is never timestamped before the memory's last change: an archive
    made by a simulated (future-dated) decay pass is followed by its restore in the history.
    """
    requested = ensure_utc(now) if now is not None else utc_now()
    with store.transaction():
        current = store.get_memory(user_id, memory_id)
        if current.status != "archived":
            raise ValueError(
                f"Only archived memories can be restored; memory is {current.status!r}."
            )
        ts = max(requested, current.updated_at)
        store.set_status(user_id, memory_id, "active", updated_at=ts)
        restored = store.update_memory_fields(
            user_id, memory_id, last_accessed_at=ts, updated_at=ts
        )
        store.log_event(
            user_id,
            memory_id,
            "RESTORE",
            old_value=None,
            new_value=current.value,
            reason=reason,
            actor=actor,
            created_at=ts,
        )
    return restored
