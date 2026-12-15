"""Canonical demo conversation story and reusable store seeding helpers."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

from memlayer.config import Settings
from memlayer.llm import LLMProtocol
from memlayer.reconcile import ingest
from memlayer.store import MemoryStore
from memlayer.vector import VectorIndex

DEFAULT_DEMO_USER = "demo_story"

DEMO_STORY: list[dict[str, Any]] = [
    {
        "session_id": "s1-intro",
        "timestamp": "2026-09-05T09:30:00Z",
        "turns": [
            ("user", "Hi! I'm Aarav. I live in Mumbai and work as a data analyst at Finlytics."),
            ("assistant", "Nice to meet you, Aarav! How do you like Mumbai?"),
            (
                "user",
                "Love it, though the commute is long. I'm vegetarian, and I can't start "
                "my day without a filter coffee.",
            ),
            ("assistant", "A filter coffee to start the day sounds perfect."),
            ("user", "My sister Priya lives in Bengaluru, I'm visiting her next month."),
            ("assistant", "That should be a fun trip!"),
        ],
    },
    {
        "session_id": "s2-tools",
        "timestamp": "2026-09-20T18:10:00Z",
        "turns": [
            (
                "user",
                "Can you help me speed up a pandas groupby? I mostly code in Python "
                "and use VS Code.",
            ),
            ("assistant", "Sure! Try categorical dtypes and avoid apply where you can."),
            (
                "user",
                "Thanks. Random fun fact: I once saw a blue whale off the coast of Sri Lanka.",
            ),
            ("assistant", "Wow, that must have been unforgettable!"),
        ],
    },
    {
        "session_id": "s3-correction",
        "timestamp": "2026-10-12T20:45:00Z",
        "turns": [
            ("user", "Sorry, I misspoke earlier: my sister's name is Riya, not Priya."),
            ("assistant", "Thanks for the correction, I'll remember Riya."),
        ],
    },
    {
        "session_id": "s4-big-news",
        "timestamp": "2026-11-02T11:00:00Z",
        "turns": [
            ("user", "Big news: I moved to Pune last week!"),
            ("assistant", "Congratulations on the move! What brought you to Pune?"),
            ("user", "A new job. I'm now a machine learning engineer at Quantiva."),
            ("assistant", "That's a great step, congratulations!"),
        ],
    },
]

# (description, attribute, value that should be active, value that should no longer be active)
DEMO_EXPECTATIONS: list[tuple[str, str, str, str]] = [
    ("home city updated", "home_city", "pune", "mumbai"),
    ("employer updated", "employer", "quantiva", "finlytics"),
    ("sister's name corrected", "sister", "riya", "priya"),
]


def seed_demo_store(
    store: MemoryStore,
    *,
    vector_index: VectorIndex | None = None,
    llm: LLMProtocol,
    settings: Settings,
    user_id: str = DEFAULT_DEMO_USER,
    reset: bool = False,
    stop_event: threading.Event | None = None,
) -> int:
    """Ingest `DEMO_STORY` directly into `store` if needed; return actions applied."""
    existing = store.list_users()
    if reset and user_id in existing:
        store.delete_user_namespace(user_id)
    elif not reset and user_id in existing:
        return 0

    total_actions = 0
    for session in DEMO_STORY:
        if stop_event is not None and stop_event.is_set():
            break
        ts = datetime.fromisoformat(str(session["timestamp"]))
        turns = [{"role": role, "content": content} for role, content in session["turns"]]
        res = ingest(
            user_id,
            str(session["session_id"]),
            turns,
            timestamp=ts,
            store=store,
            vector_index=vector_index,
            llm=llm,
            confidence_threshold=settings.extract_confidence_threshold,
            context_window=settings.extract_context_window,
            top_k=settings.reconcile_top_k,
            similarity_threshold=settings.reconcile_similarity_threshold,
        )
        total_actions += len(res.actions)
    return total_actions
