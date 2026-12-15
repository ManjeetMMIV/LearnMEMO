"""Decay check: after simulated time, trivia is archived while durable memories survive.

Seeds a fresh store with dated memories (categories and importances in the ranges the
extractor assigns), runs `run_decay` at several simulated checkpoints, and checks each memory's
status against an expectation. No LLM calls; fully deterministic.

Usage: python -m bench.decay_check [--out reports/]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from memlayer.config import Settings, get_settings
from memlayer.decay import run_decay
from memlayer.models import MemoryCreate
from memlayer.store import MemoryStore

T0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
CHECKPOINT_DAYS = (7, 30, 90, 365)
USER_ID = "bench_decay"


@dataclass(frozen=True)
class SeedMemory:
    key: str
    statement: str
    category: str
    importance: float
    access_count: int = 0
    # Day by which the memory must be archived (None = must stay active through day 365).
    archived_by: int | None = None
    # Day on which it must still be active (checks it is not archived too early).
    active_on: int = 7


SEEDS: tuple[SeedMemory, ...] = (
    SeedMemory("trivia_weather", "The user mentioned it was raining heavily that morning.",
               "trivia", 0.3, archived_by=30),
    SeedMemory("trivia_film", "The user watched a documentary about octopuses.",
               "trivia", 0.4, archived_by=30),
    SeedMemory("trivia_cafe", "The user tried a new cafe near the station once.",
               "trivia", 0.45, archived_by=30),
    SeedMemory("trivia_recalled", "The user's favourite trivia fact is about honey never "
               "spoiling.", "trivia", 0.45, access_count=12, archived_by=90, active_on=30),
    SeedMemory("plan_trip", "The user is planning a weekend trip to the hills.",
               "plan", 0.6, archived_by=365, active_on=90),
    SeedMemory("pref_diet", "The user is vegetarian.", "preference", 0.8),
    SeedMemory("pref_editor", "The user prefers VS Code for Python work.", "preference", 0.6),
    SeedMemory("bio_city", "The user lives in Pune.", "biographical", 0.9),
    SeedMemory("rel_sister", "Meera is the user's sister.", "relationship", 0.8),
    SeedMemory("skill_guitar", "The user plays fingerstyle guitar.", "skill", 0.6),
)


def _expected_status(seed: SeedMemory, day: int) -> str | None:
    """Return the required status at `day`, or None when either status is acceptable."""
    if seed.archived_by is None or day <= seed.active_on:
        return "active"
    if day >= seed.archived_by:
        return "archived"
    return None


def run_check(settings: Settings | None = None) -> dict[str, Any]:
    """Run the decay simulation and return a JSON-serializable result."""
    cfg = settings if settings is not None else get_settings()
    statuses: dict[str, dict[int, str]] = {s.key: {} for s in SEEDS}
    strengths: dict[str, dict[int, float]] = {s.key: {} for s in SEEDS}

    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(Path(tmp) / "decay_check.db")
        try:
            ids: dict[str, str] = {}
            for seed in SEEDS:
                mem = store.add_memory(
                    USER_ID,
                    MemoryCreate(
                        subject="user",
                        attribute=seed.key,
                        value=seed.statement,
                        statement=seed.statement,
                        category=seed.category,  # type: ignore[arg-type]
                        importance=seed.importance,
                        valid_from=T0,
                        access_count=seed.access_count,
                    ),
                )
                ids[seed.key] = mem.id
            key_by_id = {v: k for k, v in ids.items()}

            for day in CHECKPOINT_DAYS:
                report = run_decay(
                    USER_ID, T0 + timedelta(days=day), store=store, settings=cfg
                )
                for item in report.items:
                    strengths[key_by_id[item.memory_id]][day] = item.strength
                for seed in SEEDS:
                    statuses[seed.key][day] = store.get_memory(USER_ID, ids[seed.key]).status
        finally:
            store.close()

    failures: list[str] = []
    for seed in SEEDS:
        for day in CHECKPOINT_DAYS:
            want = _expected_status(seed, day)
            got = statuses[seed.key][day]
            if want is not None and got != want:
                failures.append(f"{seed.key} on day {day}: expected {want}, got {got}")

    return {
        "passed": not failures,
        "failures": failures,
        "checkpoint_days": list(CHECKPOINT_DAYS),
        "threshold": cfg.decay_archive_threshold,
        "half_life_days": cfg.decay_half_life_days,
        "access_boost": cfg.decay_access_boost,
        "memories": [
            {
                "key": s.key,
                "statement": s.statement,
                "category": s.category,
                "importance": s.importance,
                "access_count": s.access_count,
                "statuses": {str(d): statuses[s.key][d] for d in CHECKPOINT_DAYS},
                "strengths": {str(d): strengths[s.key].get(d) for d in CHECKPOINT_DAYS},
            }
            for s in SEEDS
        ],
    }


def render_markdown(result: dict[str, Any]) -> str:
    """Render the decay check result as a markdown section."""
    days = result["checkpoint_days"]
    lines = [
        "# Decay Check",
        "",
        f"**Result:** {'PASS' if result['passed'] else 'FAIL'} | threshold "
        f"`{result['threshold']}` | half-lives (days) `{result['half_life_days']}` "
        "(categories not listed never decay) | access boost "
        f"`{result['access_boost']}`",
        "",
        "Each cell shows the status after the decay pass on that day, with the strength the pass "
        "computed (no strength once a memory was already archived).",
        "",
        "| Memory | Category | Importance | Accesses | "
        + " | ".join(f"Day {d}" for d in days)
        + " |",
        "|---|---|---:|---:|" + "|".join("---" for _ in days) + "|",
    ]
    for mem in result["memories"]:
        cells = []
        for d in days:
            status = mem["statuses"][str(d)]
            strength = mem["strengths"][str(d)]
            cells.append(f"{status} ({strength:.2f})" if strength is not None else status)
        lines.append(
            f"| {mem['statement']} | {mem['category']} | {mem['importance']:.2f} | "
            f"{mem['access_count']} | " + " | ".join(cells) + " |"
        )
    if result["failures"]:
        lines.extend(["", "**Failures:**", *[f"- {f}" for f in result["failures"]]])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m bench.decay_check`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="Write decay_check.md/.json here.")
    args = parser.parse_args(argv)

    result = run_check()
    markdown = render_markdown(result)
    print(markdown)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "decay_check.md").write_text(markdown, encoding="utf-8")
        (args.out / "decay_check.json").write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
