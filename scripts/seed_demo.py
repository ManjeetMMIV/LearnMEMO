"""Seed a demo user with a short dated story so the Inspector has real history right away.

The story goes through the running API's `/ingest` endpoint, so every memory, supersession,
and history event is produced by the real extraction + reconciliation pipeline:
  - lives in Mumbai -> moves to Pune                 (SUPERSEDE)
  - data analyst at Finlytics -> ML engineer at Quantiva (SUPERSEDE)
  - "my sister Priya" -> "sorry, her name is Riya"   (correction)
  - stable preferences, plus one bit of trivia for the decay demo

Usage (API must be running):
  python -m scripts.seed_demo [--api-url URL] [--user demo_story] [--api-key KEY]
Re-running resets the namespace first. LLM calls are cached, so reruns are free.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

import httpx

from memlayer.demo_data import DEFAULT_DEMO_USER as DEFAULT_USER
from memlayer.demo_data import DEMO_EXPECTATIONS as EXPECTATIONS
from memlayer.demo_data import DEMO_STORY as STORY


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


def seed(api_url: str, user_id: str, *, reset: bool = True, api_key: str = "") -> int:
    """Ingest the demo story for `user_id`; return a process exit code."""
    headers = {"X-API-Key": api_key.strip()} if api_key.strip() else {}
    with httpx.Client(
        base_url=api_url,
        headers=headers,
        timeout=120.0,
        trust_env=False,
    ) as client:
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
    parser.add_argument("--api-key", default=os.getenv("MEMLAYER_API_KEY", ""))
    parser.add_argument("--no-reset", action="store_true", help="Keep existing data.")
    args = parser.parse_args(argv)
    return seed(args.api_url, args.user, reset=not args.no_reset, api_key=args.api_key)


if __name__ == "__main__":
    sys.exit(main())
