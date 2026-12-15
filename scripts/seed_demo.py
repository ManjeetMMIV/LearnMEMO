"""Seed a demo user with a short dated story so the Inspector has real history right away.

The story goes through the running API's `/ingest` endpoint, so every memory, supersession,
and history event is produced by the real extraction + reconciliation pipeline:
  - lives in Mumbai -> moves to Pune                 (SUPERSEDE)
  - data analyst at Finlytics -> ML engineer at Quantiva (SUPERSEDE)
  - "my sister Priya" -> "sorry, her name is Riya"   (correction)
  - stable preferences, plus one bit of trivia for the decay demo

Usage (API must be running):  python -m scripts.seed_demo [--api-url URL] [--user demo_story]
Re-running resets the namespace first. LLM calls are cached, so reruns are free.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from typing import Any

import httpx

DEFAULT_USER = "demo_story"

STORY: list[dict[str, Any]] = [
    {
        "session_id": "s1-intro",
        "timestamp": "2026-09-05T09:30:00Z",
        "turns": [
            ("user", "Hi! I'm Aarav. I live in Mumbai and work as a data analyst at Finlytics."),
            ("assistant", "Nice to meet you, Aarav! How do you like Mumbai?"),
            ("user", "Love it, though the commute is long. I'm vegetarian, and I can't start "
                     "my day without a filter coffee."),
            ("assistant", "A filter coffee to start the day sounds perfect."),
            ("user", "My sister Priya lives in Bengaluru, I'm visiting her next month."),
            ("assistant", "That should be a fun trip!"),
        ],
    },
    {
        "session_id": "s2-tools",
        "timestamp": "2026-09-20T18:10:00Z",
        "turns": [
            ("user", "Can you help me speed up a pandas groupby? I mostly code in Python "
                     "and use VS Code."),
            ("assistant", "Sure! Try categorical dtypes and avoid apply where you can."),
            ("user", "Thanks. Random fun fact: I once saw a blue whale off the coast of "
                     "Sri Lanka."),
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
EXPECTATIONS: list[tuple[str, str, str, str]] = [
    ("home city updated", "home_city", "pune", "mumbai"),
    ("employer updated", "employer", "quantiva", "finlytics"),
    ("sister's name corrected", "sister", "riya", "priya"),
]


def _check(client: httpx.Client, user_id: str) -> list[str]:
    memories = client.get(f"/users/{user_id}/memories", params={"status": "active"}).json()
    problems = []
    for label, attribute, want, stale in EXPECTATIONS:
        values = " ".join(
            m["value"].lower() for m in memories["memories"] if m["attribute"] == attribute
        )
        if want not in values:
            problems.append(f"{label}: no active {attribute!r} memory with {want!r}")
        if stale in values:
            problems.append(f"{label}: {attribute!r} is still {stale!r}")
    return problems


def seed(api_url: str, user_id: str, *, reset: bool = True) -> int:
    """Ingest the demo story for `user_id`; return a process exit code."""
    with httpx.Client(base_url=api_url, timeout=120.0, trust_env=False) as client:
        try:
            client.get("/health").raise_for_status()
        except httpx.HTTPError as exc:
            print(f"API not reachable at {api_url}: {exc}", file=sys.stderr)
            print("Start it with: uvicorn memlayer.api:app --port 8000", file=sys.stderr)
            return 2

        if reset and user_id in client.get("/users").json().get("users", []):
            client.delete(f"/users/{user_id}", params={"confirm": user_id}).raise_for_status()
            print(f"Reset namespace {user_id!r}.")

        for session in STORY:
            payload = {
                "session_id": session["session_id"],
                "timestamp": session["timestamp"],
                "turns": [{"role": r, "content": c} for r, c in session["turns"]],
            }
            res = client.post(f"/users/{user_id}/ingest", json=payload)
            if res.status_code >= 400:
                print(f"Ingest failed for {session['session_id']}: {res.text}", file=sys.stderr)
                return 1
            actions = res.json().get("actions", [])
            print(f"\n[{session['timestamp'][:10]}] {session['session_id']}")
            for act in actions:
                fact = act.get("fact", {})
                print(f"  {act['action']:<9} {fact.get('statement', '')}")

        stats = client.get(f"/users/{user_id}/stats").json()
        print(
            f"\nSeeded {user_id!r}: {stats['total_memories']} memories "
            f"({', '.join(f'{k}={v}' for k, v in sorted(stats['by_status'].items()))}), "
            f"{stats['events']} history events, {stats['sessions']} sessions."
        )
        problems = _check(client, user_id)
        if problems:
            print("\nNote: the LLM did not reconcile everything as scripted:")
            for p in problems:
                print(f"  - {p}")
        else:
            print("Story checks passed: city, employer, and sister's name are up to date.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m scripts.seed_demo`."""
    parser = argparse.ArgumentParser(description="Seed the MemLayer demo user.")
    parser.add_argument(
        "--api-url", default=os.getenv("MEMLAYER_API_URL", "http://127.0.0.1:8000")
    )
    parser.add_argument("--user", default=os.getenv("MEMLAYER_DEFAULT_USER", DEFAULT_USER))
    parser.add_argument("--no-reset", action="store_true", help="Keep existing data.")
    args = parser.parse_args(argv)
    return seed(args.api_url, args.user, reset=not args.no_reset)


if __name__ == "__main__":
    sys.exit(main())
