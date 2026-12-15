"""Offline tests for benchmark grading, baseline systems, and CLI report generation."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from bench.baselines import get_systems
from bench.grade import (
    JudgeVerdict,
    compute_hit_at_k,
    estimate_cost_usd,
    grade_deterministic,
    grade_llm_judge,
)
from bench.run import main as bench_main
from bench.run import run_benchmark
from memlayer.config import Settings
from memlayer.models import ExtractedFact, ExtractionOutput
from tests.fakes import FakeLLM


def _fake_bench_llm(dim: int = 32) -> FakeLLM:
    def json_responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ExtractionOutput:
            target = user.split("TARGET_TURNS", 1)[-1].lower()
            facts: list[ExtractedFact] = []
            if "moved to pune" in target:
                facts.append(
                    ExtractedFact(
                        subject="user",
                        attribute="home_city",
                        value="Pune",
                        statement="The user lives in Pune.",
                        category="biographical",
                        importance=0.9,
                        confidence=0.95,
                        is_correction=True,
                        durability="durable",
                        single_valued=True,
                    )
                )
            elif "live in mumbai" in target:
                facts.append(
                    ExtractedFact(
                        subject="user",
                        attribute="home_city",
                        value="Mumbai",
                        statement="The user lives in Mumbai.",
                        category="biographical",
                        importance=0.9,
                        confidence=0.95,
                        is_correction=False,
                        durability="durable",
                        single_valued=True,
                    )
                )
            return ExtractionOutput(facts=facts)
        if schema is JudgeVerdict:
            return JudgeVerdict(verdict="CORRECT", reason="Matches expected answer.")
        return schema.model_validate({})

    def text_responder(system: str, question: str) -> str:
        ctx = system.split("CONTEXT:", 1)[-1].lower()
        if "(no context available)" in ctx or not ctx.strip():
            return "I don't know."
        if "pune" in ctx and "mumbai" in ctx and "which city" in question.lower():
            return "Mumbai"  # simulates confusion when stale fact stays active
        if "pune" in ctx and "which city" in question.lower():
            return "Pune"
        if "mumbai" in ctx and "before" in question.lower():
            return "Mumbai"
        return "I don't know."

    return FakeLLM(
        embed_dim=dim,
        json_responder=json_responder,
        text_responder=text_responder,
    )


def test_deterministic_and_llm_judge_grading_and_hit_at_k() -> None:
    q_upd = {
        "id": "c07_q1",
        "question": "Which city does the user live in now?",
        "answer": "Pune",
        "accept": ["pune", "baner"],
        "reject": ["mumbai", "bandra"],
        "type": "updated_fact",
    }
    assert grade_deterministic(q_upd, "The user currently lives in Pune.") == "CORRECT"
    assert grade_deterministic(q_upd, "The user lives in Mumbai.") == "STALE"
    assert grade_deterministic(q_upd, "I think Delhi.") == "INCORRECT"

    q_abs = {
        "id": "c22_q1",
        "question": "What is the user's phone number?",
        "answer": "UNKNOWN",
        "accept": [],
        "reject": ["9820112233"],
        "type": "abstention",
    }
    assert grade_deterministic(q_abs, "I don't know.") == "CORRECT"
    assert grade_deterministic(q_abs, "It is 9820112233.") == "STALE"
    assert grade_deterministic(q_abs, "Probably 12345.") == "INCORRECT"

    assert compute_hit_at_k(q_upd, ["The user lives in Pune."]) is True
    assert compute_hit_at_k(q_upd, ["The user likes coffee."]) is False
    assert compute_hit_at_k(q_abs, ["anything"]) is None

    fake = FakeLLM(json_responses=[JudgeVerdict(verdict="STALE", reason="Used old city.")])
    verdict = grade_llm_judge(q_upd, "Mumbai", fake)
    assert verdict.verdict == "STALE"

    cost = estimate_cost_usd(
        chat_model="gpt-4o-mini",
        embed_model="text-embedding-3-small",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        embedding_tokens=1_000_000,
    )
    assert abs(cost - 0.77) < 1e-6


def test_run_benchmark_all_5_systems_and_reports_offline(tmp_path: Path) -> None:
    data_dir = tmp_path / "convs"
    data_dir.mkdir()
    conv = {
        "id": "c07",
        "user_id": "bench_c07",
        "category": "changing_fact",
        "sessions": [
            {
                "session_id": "s1",
                "timestamp": "2026-01-10T10:00:00",
                "turns": [
                    {"role": "user", "content": "I live in Mumbai right now."},
                    {"role": "assistant", "content": "Nice city!"},
                    {"role": "user", "content": "Traffic is heavy today."},
                    {"role": "assistant", "content": "Hope it clears."},
                    {"role": "user", "content": "Enjoying coffee."},
                    {"role": "assistant", "content": "Sounds great."},
                ],
            },
            {
                "session_id": "s2",
                "timestamp": "2026-02-05T10:00:00",
                "turns": [
                    {"role": "user", "content": "I moved to Pune yesterday!"},
                    {"role": "assistant", "content": "Congrats on moving to Pune!"},
                    {"role": "user", "content": "It is much quieter here."},
                    {"role": "assistant", "content": "Glad to hear."},
                    {"role": "user", "content": "Settling in well."},
                    {"role": "assistant", "content": "Have a great week!"},
                ],
            },
        ],
        "questions": [
            {
                "id": "c07_q1",
                "question": "Which city does the user live in now?",
                "answer": "Pune",
                "accept": ["pune"],
                "reject": ["mumbai"],
                "type": "updated_fact",
            },
            {
                "id": "c07_q2",
                "question": "Where did the user live before moving to Pune?",
                "answer": "Mumbai",
                "accept": ["mumbai"],
                "reject": ["delhi"],
                "type": "history",
            },
            {
                "id": "c07_q3",
                "question": "What is the user's favorite sport?",
                "answer": "UNKNOWN",
                "accept": [],
                "reject": [],
                "type": "abstention",
            },
        ],
    }
    (data_dir / "c07.json").write_text(json.dumps(conv), encoding="utf-8")

    out_root = tmp_path / "reports"
    cfg = Settings(_env_file=None, embed_dim=32)  # type: ignore[call-arg]
    out_dir, summary = run_benchmark(
        data_dir=data_dir,
        out_root=out_root,
        use_judge=True,
        seed=7,
        k=5,
        llm=_fake_bench_llm(32),
        settings=cfg,
    )

    assert (out_dir / "results.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "overall_comparison.png").is_file()
    assert (out_dir / "accuracy_by_type.png").is_file()

    # MemLayer beats no_supersession on updated_fact & stale_rate
    assert summary["systems"]["memlayer"]["updated_fact_accuracy"] == 1.0
    assert summary["systems"]["no_supersession"]["stale_rate"] > 0.0
    assert summary["systems"]["memlayer"]["stale_rate"] == 0.0
    assert summary["systems"]["no_memory"]["abstention_accuracy"] == 1.0

    # 3 questions * 5 systems = 15 lines in results.jsonl
    lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 15
    assert "Worst Failures" in (out_dir / "report.md").read_text(encoding="utf-8")


def test_cli_flags_limit_systems_and_no_judge(tmp_path: Path) -> None:
    out_root = tmp_path / "cli_reports"
    rc = bench_main(
        [
            "--out",
            str(out_root),
            "--limit",
            "2",
            "--systems",
            "memlayer,no_memory",
            "--no-judge",
            "--seed",
            "99",
            "--offline",
        ]
    )
    assert rc == 0
    sub = next(out_root.iterdir())
    summary = json.loads((sub / "summary.json").read_text(encoding="utf-8"))
    assert summary["conversations"] == 2
    assert summary["judge_enabled"] is False
    assert summary["seed"] == 99
    assert list(summary["systems"].keys()) == ["memlayer", "no_memory"]
    assert summary["systems"]["memlayer"]["llm_accuracy"] is None
    assert len(get_systems()) == 5
