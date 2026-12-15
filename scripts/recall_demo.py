"""Manual demo script exercising recall top-5 results across 10 hand-written queries."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path

from memlayer.config import Settings
from memlayer.models import MemoryCreate
from memlayer.recall import format_recall_context, recall
from memlayer.store import MemoryStore
from memlayer.vector import NumpyIndex
from tests.fakes import FakeLLM

QUERIES = [
    "What is my home city right now?",
    "Where did I live before Pune?",
    "Where do I work and what is my role?",
    "What is my diet?",
    "What foods do I enjoy?",
    "What programming language do I prefer?",
    "Who is my brother originally named?",
    "What are my weekend plans?",
    "Who is my sister and where does she live?",
    "What happened to my old phone number?",
]


def main() -> None:
    fake = FakeLLM(embed_dim=64)
    cfg = Settings(_env_file=None, embed_dim=64)  # type: ignore[call-arg]

    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(Path(tmp) / "demo_recall.db")
        index = NumpyIndex(store)
        try:
            t1 = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
            t2 = datetime(2026, 2, 10, 10, 0, tzinfo=UTC)
            now = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)

            records = [
                MemoryCreate(
                    subject="user",
                    attribute="home_city",
                    value="Mumbai",
                    statement="The user lived in Mumbai.",
                    category="biographical",
                    importance=0.9,
                    status="superseded",
                    valid_from=t1,
                    valid_to=t2,
                    created_at=t1,
                    updated_at=t2,
                    last_accessed_at=t1,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="home_city",
                    value="Pune",
                    statement="The user lives in Pune.",
                    category="biographical",
                    importance=0.95,
                    status="active",
                    valid_from=t2,
                    created_at=t2,
                    updated_at=t2,
                    last_accessed_at=t2,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="employer",
                    value="Razorpay",
                    statement="The user works at Razorpay as a backend engineer.",
                    category="biographical",
                    importance=0.9,
                    valid_from=t1,
                    created_at=t1,
                    updated_at=t2,
                    last_accessed_at=t2,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="diet",
                    value="vegetarian",
                    statement="The user follows a vegetarian diet.",
                    category="preference",
                    importance=0.85,
                    valid_from=t1,
                    created_at=t1,
                    updated_at=t1,
                    last_accessed_at=t1,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="likes_food",
                    value="masala dosa",
                    statement="The user enjoys eating masala dosa.",
                    category="preference",
                    importance=0.65,
                    valid_from=t1,
                    created_at=t1,
                    updated_at=t2,
                    last_accessed_at=t2,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="favourite_language",
                    value="Python",
                    statement="The user prefers Python as their favourite programming language.",
                    category="skill",
                    importance=0.8,
                    valid_from=t1,
                    created_at=t1,
                    updated_at=t2,
                    last_accessed_at=t2,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="brother_name",
                    value="Rohan",
                    statement="The user's brother was originally thought to be named Rohan.",
                    category="relationship",
                    importance=0.7,
                    status="superseded",
                    valid_from=t1,
                    valid_to=t2,
                    created_at=t1,
                    updated_at=t2,
                    last_accessed_at=t1,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="brother_name",
                    value="Rahul",
                    statement="The user's brother is named Rahul.",
                    category="relationship",
                    importance=0.85,
                    status="active",
                    valid_from=t2,
                    created_at=t2,
                    updated_at=t2,
                    last_accessed_at=t2,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="weekend_plan",
                    value="Sinhagad hike",
                    statement="The user plans to hike Sinhagad Fort this weekend.",
                    category="plan",
                    importance=0.6,
                    valid_from=t2,
                    created_at=t2,
                    updated_at=t2,
                    last_accessed_at=t2,
                ),
                MemoryCreate(
                    subject="Priya",
                    attribute="home_city",
                    value="Hyderabad",
                    statement="The user's sister Priya lives in Hyderabad.",
                    category="relationship",
                    importance=0.8,
                    valid_from=t1,
                    created_at=t1,
                    updated_at=t1,
                    last_accessed_at=t1,
                ),
                MemoryCreate(
                    subject="user",
                    attribute="phone_number",
                    value="9876543210",
                    statement="The user's phone number is 9876543210.",
                    category="biographical",
                    importance=0.7,
                    status="deleted",
                    valid_from=t1,
                    valid_to=t2,
                    created_at=t1,
                    updated_at=t2,
                    last_accessed_at=t1,
                ),
            ]
            vecs = fake.embed([r.statement for r in records])
            for rec, vec in zip(records, vecs, strict=True):
                rec.embedding = vec.tolist()
                store.add_memory("demo_user", rec)

            for idx, query in enumerate(QUERIES, start=1):
                hits = recall(
                    "demo_user",
                    query,
                    k=5,
                    now=now,
                    store=store,
                    vector_index=index,
                    llm=fake,
                    settings=cfg,
                )
                print(f"\n=== Q{idx}: {query} ===")
                for rank, item in enumerate(hits, start=1):
                    s = item.scores
                    print(
                        f"  #{rank} [{item.memory.status}] {item.memory.statement} "
                        f"(score={s.total:.3f}: sim={s.similarity:.2f}, rec={s.recency:.2f}, "
                        f"imp={s.importance:.2f}, kw={s.keyword:.2f})"
                    )
                print("Context block:")
                print(format_recall_context(hits))
        finally:
            store.close()


if __name__ == "__main__":
    main()
