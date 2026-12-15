"""Benchmark runner comparing MemLayer against baselines and generating reports/charts."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench.baselines import ALL_SYSTEM_NAMES, BenchmarkSystem, get_systems
from bench.decay_check import render_markdown as render_decay_markdown
from bench.decay_check import run_check as run_decay_check
from bench.grade import (
    compute_hit_at_k,
    estimate_cost_usd,
    grade_deterministic,
    grade_llm_judge,
)
from memlayer.config import Settings, get_settings
from memlayer.llm import LLM, LLMProtocol, estimate_tokens

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BENCH_DIR / "data" / "conversations"
DEFAULT_OUT_DIR = Path("reports")


def load_conversations(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load sorted benchmark conversation JSON files, optionally capped to `limit`."""
    conv_dir = Path(data_dir)
    files = sorted(conv_dir.glob("c*.json"))
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        files = files[:limit]
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def _aggregate_group(rows: Sequence[dict[str, Any]], *, judge_enabled: bool) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "accuracy": 0.0,
            "llm_accuracy": None,
            "stale_rate": 0.0,
            "hit_at_k": None,
        }
    det_correct = sum(1 for r in rows if r["det_verdict"] == "CORRECT")
    det_stale = sum(1 for r in rows if r["det_verdict"] == "STALE")
    hits = [r["hit_at_k"] for r in rows if r["hit_at_k"] is not None]
    llm_acc: float | None = None
    if judge_enabled:
        judged = [r for r in rows if r["llm_verdict"] is not None]
        if judged:
            llm_acc = sum(1 for r in judged if r["llm_verdict"] == "CORRECT") / len(judged)

    return {
        "count": n,
        "accuracy": round(det_correct / n, 4),
        "llm_accuracy": round(llm_acc, 4) if llm_acc is not None else None,
        "stale_rate": round(det_stale / n, 4),
        "hit_at_k": round(sum(1 for h in hits if h) / len(hits), 4) if hits else None,
    }


def _summarize_system(
    system_name: str,
    rows: Sequence[dict[str, Any]],
    token_totals: dict[str, int],
    *,
    chat_model: str,
    embed_model: str,
    judge_enabled: bool,
) -> dict[str, Any]:
    overall = _aggregate_group(rows, judge_enabled=judge_enabled)
    updated_rows = [r for r in rows if r["question_type"] == "updated_fact"]
    abstention_rows = [r for r in rows if r["question_type"] == "abstention"]

    updated_acc = (
        sum(1 for r in updated_rows if r["det_verdict"] == "CORRECT") / len(updated_rows)
        if updated_rows
        else None
    )
    abst_acc = (
        sum(1 for r in abstention_rows if r["det_verdict"] == "CORRECT") / len(abstention_rows)
        if abstention_rows
        else None
    )
    llm_stale_rate: float | None = None
    if judge_enabled:
        judged = [r for r in rows if r["llm_verdict"] is not None]
        if judged:
            llm_stale_rate = sum(1 for r in judged if r["llm_verdict"] == "STALE") / len(judged)

    avg_latency = (
        sum(float(r["latency_ms"]) for r in rows) / len(rows) if rows else 0.0
    )
    updated_llm_acc: float | None = None
    if judge_enabled:
        judged_updated = [r for r in updated_rows if r["llm_verdict"] is not None]
        if judged_updated:
            updated_llm_acc = sum(
                1 for r in judged_updated if r["llm_verdict"] == "CORRECT"
            ) / len(judged_updated)
    avg_context_tokens = (
        sum(int(r.get("context_tokens", 0)) for r in rows) / len(rows) if rows else 0.0
    )

    by_type_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type_groups[row["question_type"]].append(row)
        by_cat_groups[row["category"]].append(row)

    prompt_tok = token_totals["prompt_tokens"]
    comp_tok = token_totals["completion_tokens"]
    embed_tok = token_totals["embedding_tokens"]
    total_tok = prompt_tok + comp_tok + embed_tok
    cost = estimate_cost_usd(
        chat_model=chat_model,
        embed_model=embed_model,
        prompt_tokens=prompt_tok,
        completion_tokens=comp_tok,
        embedding_tokens=embed_tok,
    )
    all_prompt = token_totals.get("all_prompt_tokens", 0)
    all_comp = token_totals.get("all_completion_tokens", 0)
    all_embed = token_totals.get("all_embedding_tokens", 0)
    cold_cost = estimate_cost_usd(
        chat_model=chat_model,
        embed_model=embed_model,
        prompt_tokens=all_prompt,
        completion_tokens=all_comp,
        embedding_tokens=all_embed,
    )

    return {
        "system": system_name,
        "total_questions": overall["count"],
        "accuracy": overall["accuracy"],
        "overall_accuracy": overall["accuracy"],
        "llm_accuracy": overall["llm_accuracy"],
        "updated_fact_accuracy": round(updated_acc, 4) if updated_acc is not None else None,
        "updated_fact_llm_accuracy": (
            round(updated_llm_acc, 4) if updated_llm_acc is not None else None
        ),
        "stale_rate": overall["stale_rate"],
        "llm_stale_rate": round(llm_stale_rate, 4) if llm_stale_rate is not None else None,
        "hit_at_k": overall["hit_at_k"],
        "abstention_accuracy": round(abst_acc, 4) if abst_acc is not None else None,
        "avg_latency_ms": round(avg_latency, 2),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "embedding_tokens": embed_tok,
        "total_tokens": total_tok,
        "cache_hits": token_totals["cache_hits"],
        "estimated_cost_usd": round(cost, 6),
        "all_prompt_tokens": all_prompt,
        "all_completion_tokens": all_comp,
        "all_embedding_tokens": all_embed,
        "all_tokens": all_prompt + all_comp + all_embed,
        "cold_run_cost_usd": round(cold_cost, 6),
        "avg_context_tokens": round(avg_context_tokens, 1),
        "by_type": {
            qt: _aggregate_group(group, judge_enabled=judge_enabled)
            for qt, group in sorted(by_type_groups.items())
        },
        "by_category": {
            cat: _aggregate_group(group, judge_enabled=judge_enabled)
            for cat, group in sorted(by_cat_groups.items())
        },
    }


def _plot_charts(
    out_dir: Path,
    system_order: Sequence[str],
    summaries: dict[str, dict[str, Any]],
) -> list[Path]:
    if not system_order:
        return []
    created: list[Path] = []

    # 1. Overall comparison chart
    metrics = [
        ("accuracy", "Overall Accuracy"),
        ("updated_fact_accuracy", "Updated Fact Acc"),
        ("hit_at_k", "Hit@k"),
        ("stale_rate", "Stale Rate (lower=better)"),
    ]
    x = np.arange(len(system_order))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset_idx, (key, label) in enumerate(metrics):
        vals = [float(summaries[s].get(key) or 0.0) * 100.0 for s in system_order]
        ax.bar(x + (offset_idx - 1.5) * width, vals, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(system_order)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.set_title("MemLayer Benchmark — Overall Comparison")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    overall_png = out_dir / "overall_comparison.png"
    fig.savefig(overall_png, dpi=150)
    plt.close(fig)
    created.append(overall_png)

    # 2. Accuracy by question type chart
    all_types = sorted(
        {qt for s in system_order for qt in summaries[s].get("by_type", {})}
    )
    if all_types:
        tx = np.arange(len(all_types))
        t_width = 0.8 / max(1, len(system_order))
        fig2, ax2 = plt.subplots(figsize=(11, 5))
        for s_idx, sys_name in enumerate(system_order):
            vals = [
                float(summaries[sys_name]["by_type"].get(qt, {}).get("accuracy") or 0.0) * 100.0
                for qt in all_types
            ]
            shift = (s_idx - (len(system_order) - 1) / 2.0) * t_width
            ax2.bar(tx + shift, vals, t_width, label=sys_name)
        ax2.set_xticks(tx)
        ax2.set_xticklabels(all_types, rotation=20, ha="right")
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_ylim(0, 108)
        ax2.set_title("Accuracy by Question Type")
        ax2.legend(loc="upper right")
        ax2.grid(axis="y", alpha=0.25)
        fig2.tight_layout()
        by_type_png = out_dir / "accuracy_by_type.png"
        fig2.savefig(by_type_png, dpi=150)
        plt.close(fig2)
        created.append(by_type_png)

    return created


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "n/a"


def _select_worst_failures(
    all_rows: Sequence[dict[str, Any]],
    *,
    preferred_system: str = "memlayer",
    limit: int = 10,
) -> list[dict[str, Any]]:
    target_rows = [r for r in all_rows if r["system"] == preferred_system]
    if not target_rows:
        target_rows = list(all_rows)
    failures = [
        r
        for r in target_rows
        if r["det_verdict"] != "CORRECT"
        or (r["llm_verdict"] is not None and r["llm_verdict"] != "CORRECT")
    ]
    failures.sort(
        key=lambda r: (
            0 if r["det_verdict"] == "STALE" else (1 if r["det_verdict"] == "INCORRECT" else 2),
            0 if r["llm_verdict"] == "STALE" else 1,
            r["question_id"],
        )
    )
    return failures[:limit]


def _render_report_md(
    summary: dict[str, Any],
    all_rows: Sequence[dict[str, Any]],
    system_order: Sequence[str],
    prior_runs: Sequence[dict[str, Any]] = (),
    run_note: str = "Measured run",
) -> str:
    systems = summary["systems"]
    lines: list[str] = [
        "# MemLayer Benchmark Report",
        "",
        f"- **Generated (UTC):** `{summary['timestamp']}`",
        f"- **Conversations:** `{summary['conversations']}` "
        f"(`{summary['questions_per_system']}` questions/system)",
        f"- **Chat model:** `{summary['chat_model']}` | "
        f"**Embed model:** `{summary['embed_model']}`",
        f"- **Judge enabled:** `{summary['judge_enabled']}` | "
        f"**Query rewrite:** `{summary['query_rewrite']}` | **Seed:** `{summary['seed']}`",
        "",
        "## Headline Comparison",
        "",
        "Headline accuracy is the LLM judge (`Judge Acc`); the deterministic substring grader",
        "(`Det Acc`) is kept as a stricter cross-check. `Updated Fact` and `Stale Rate` are",
        "deterministic; `Updated (judge)` is the judge's view of the same questions.",
        "",
        "| System | Judge Acc | Det Acc | Updated Fact | Updated (judge) | Stale Rate | "
        "Hit@k | Abstention |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in system_order:
        s = systems[name]
        lines.append(
            f"| `{name}` | {_fmt_pct(s['llm_accuracy'])} | {_fmt_pct(s['accuracy'])} | "
            f"{_fmt_pct(s['updated_fact_accuracy'])} | "
            f"{_fmt_pct(s.get('updated_fact_llm_accuracy'))} | {_fmt_pct(s['stale_rate'])} | "
            f"{_fmt_pct(s['hit_at_k'])} | {_fmt_pct(s['abstention_accuracy'])} |"
        )
    lines.extend(
        [
            "",
            "## Cost and Context Size",
            "",
            "`Context tok/answer` is the size of the memory context handed to the answer model.",
            "`Tokens (all calls)` and `Cold-run cost` count every call the system needs "
            "(ingestion + recall + answering, judge excluded), including calls served from the "
            "disk cache; older cache entries without recorded usage are estimated at ~4 "
            "chars/token. `Billed this run` counts only cache misses. Latency includes cache "
            "hits, so it is not comparable across systems.",
            "",
            "| System | Context tok/answer | Tokens (all calls) | Cold-run cost | "
            "Billed tokens this run | Avg latency |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in system_order:
        s = systems[name]
        lines.append(
            f"| `{name}` | {s.get('avg_context_tokens', 0):,.0f} | "
            f"{s.get('all_tokens', 0):,} | ${s.get('cold_run_cost_usd', 0.0):.4f} | "
            f"{s['total_tokens']:,} | {s['avg_latency_ms']:.1f} ms |"
        )

    lines.extend(["", "## Accuracy by Question Type", ""])
    qtypes = sorted({qt for name in system_order for qt in systems[name]["by_type"]})
    header = "| Question Type | Count | " + " | ".join(f"`{n}`" for n in system_order) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in system_order) + "|"
    lines.extend([header, sep])
    for qt in qtypes:
        count = systems[system_order[0]]["by_type"].get(qt, {}).get("count", 0)
        cells = [_fmt_pct(systems[n]["by_type"].get(qt, {}).get("accuracy")) for n in system_order]
        lines.append(f"| `{qt}` | {count} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Accuracy by Category", ""])
    cats = sorted({cat for name in system_order for cat in systems[name]["by_category"]})
    cat_header = "| Category | Count | " + " | ".join(f"`{n}`" for n in system_order) + " |"
    cat_sep = "|---|---:|" + "|".join("---:" for _ in system_order) + "|"
    lines.extend([cat_header, cat_sep])
    for cat in cats:
        count = systems[system_order[0]]["by_category"].get(cat, {}).get("count", 0)
        cells = [
            _fmt_pct(systems[n]["by_category"].get(cat, {}).get("accuracy")) for n in system_order
        ]
        lines.append(f"| `{cat}` | {count} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Charts",
            "",
            "![Overall Comparison](overall_comparison.png)",
            "",
            "![Accuracy by Question Type](accuracy_by_type.png)",
            "",
            "## Error Analysis — Worst Failures",
            "",
        ]
    )

    preferred = "memlayer" if "memlayer" in system_order else system_order[0]
    worst = _select_worst_failures(all_rows, preferred_system=preferred, limit=10)
    if not worst:
        lines.append(f"Zero failures recorded for `{preferred}`!")
    else:
        lines.append(f"Top {len(worst)} failure(s) for `{preferred}`:")
        lines.append("")
        for idx, row in enumerate(worst, start=1):
            lines.append(
                f"### {idx}. `{row['question_id']}` ({row['category']} / `{row['question_type']}`)"
            )
            lines.append(f"- **Question:** {row['question']}")
            lines.append(
                f"- **Expected:** `{row['expected_answer']}` "
                f"(accept={row['accept']}, reject={row['reject']})"
            )
            lines.append(f"- **Predicted:** {row['predicted_answer']}")
            lines.append(
                f"- **Verdicts:** deterministic=`{row['det_verdict']}` | "
                f"llm=`{row['llm_verdict']}` ({row['llm_reason'] or 'n/a'})"
            )
            retrieved = row.get("retrieved_texts") or []
            if retrieved:
                lines.append("- **Retrieved memories:**")
                for mem_text in retrieved[:5]:
                    lines.append(f"  - {mem_text}")
            else:
                lines.append("- **Retrieved memories:** *(none)*")
            lines.append("")

    lines.extend(
        [
            "## Iteration & Tuning Log",
            "",
            "| Run | Change | Overall Acc | LLM Acc | Updated Fact | Stale Rate | Notes |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for prev in prior_runs:
        prev_mem = prev.get("systems", {}).get(preferred)
        if not prev_mem:
            continue
        ts_val = prev.get("timestamp", "prior")
        lines.append(
            f"| `{ts_val}` | {prev.get('note', 'Baseline run')} | "
            f"{_fmt_pct(prev_mem.get('accuracy'))} | "
            f"{_fmt_pct(prev_mem.get('llm_accuracy'))} | "
            f"{_fmt_pct(prev_mem.get('updated_fact_accuracy'))} | "
            f"{_fmt_pct(prev_mem.get('stale_rate'))} | "
            f"Convs={prev.get('conversations')}, Qs={prev.get('questions_per_system')}, "
            f"Hit@k={_fmt_pct(prev_mem.get('hit_at_k'))} |"
        )
    lines.append(
        f"| `{summary['timestamp']}` | {run_note} | "
        f"{_fmt_pct(systems[preferred]['accuracy'])} | "
        f"{_fmt_pct(systems[preferred]['llm_accuracy'])} | "
        f"{_fmt_pct(systems[preferred]['updated_fact_accuracy'])} | "
        f"{_fmt_pct(systems[preferred]['stale_rate'])} | "
        f"Convs={summary['conversations']}, Qs={summary['questions_per_system']}, "
        f"Hit@k={_fmt_pct(systems[preferred]['hit_at_k'])} |"
    )
    return "\n".join(lines) + "\n"


def _load_prior_summaries(
    out_root: Path,
    *,
    current_ts: str,
    total_conversations: int,
    preferred_system: str,
) -> list[dict[str, Any]]:
    if not out_root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for child in sorted(out_root.iterdir()):
        if not child.is_dir() or child.name >= current_ts:
            continue
        summary_file = child / "summary.json"
        if not summary_file.is_file():
            continue
        try:
            data = json.loads(summary_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("conversations") == total_conversations and preferred_system in data.get(
            "systems", {}
        ):
            found.append(data)
    return found


def run_benchmark(
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    out_root: Path | str = DEFAULT_OUT_DIR,
    limit: int | None = None,
    system_names: Sequence[str] | None = None,
    use_judge: bool = True,
    seed: int = 42,
    k: int = 8,
    rewrite: bool | None = None,
    note: str = "Measured run",
    llm: LLMProtocol | None = None,
    settings: Settings | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Execute the benchmark and write `results.jsonl`, `summary.json`, `report.md`, and PNGs."""
    random.seed(seed)
    np.random.seed(seed)

    cfg = settings if settings is not None else get_settings()
    if rewrite is not None:
        cfg = cfg.model_copy(update={"recall_query_rewrite": rewrite})

    active_llm: LLMProtocol = llm if llm is not None else LLM(cfg)
    conversations = load_conversations(data_dir, limit=limit)
    systems: list[BenchmarkSystem] = get_systems(system_names)
    system_order = [s.name for s in systems]

    ts_label = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_root) / ts_label

    rows_by_system: dict[str, list[dict[str, Any]]] = {name: [] for name in system_order}
    tokens_by_system: dict[str, dict[str, int]] = {
        name: {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "embedding_tokens": 0,
            "all_prompt_tokens": 0,
            "all_completion_tokens": 0,
            "all_embedding_tokens": 0,
            "cache_hits": 0,
        }
        for name in system_order
    }
    all_rows: list[dict[str, Any]] = []

    for conv in conversations:
        for system in systems:
            p0 = active_llm.usage.prompt_tokens
            c0 = active_llm.usage.completion_tokens
            e0 = active_llm.usage.embedding_tokens
            h0 = active_llm.usage.cache_hits
            ap0 = active_llm.usage.all_prompt_tokens
            ac0 = active_llm.usage.all_completion_tokens
            ae0 = active_llm.usage.all_embedding_tokens

            state = system.prepare(conv, llm=active_llm, settings=cfg)
            conv_rows: list[dict[str, Any]] = []
            try:
                for q in conv["questions"]:
                    sys_ans = system.answer(
                        state,
                        q["question"],
                        k=k,
                        llm=active_llm,
                        settings=cfg,
                    )
                    det_verdict = grade_deterministic(q, sys_ans.answer)
                    hit = compute_hit_at_k(q, sys_ans.retrieved_texts)
                    conv_rows.append(
                        {
                            "conversation_id": conv["id"],
                            "category": conv["category"],
                            "question_id": q["id"],
                            "question_type": q["type"],
                            "question": q["question"],
                            "expected_answer": q["answer"],
                            "accept": q["accept"],
                            "reject": q["reject"],
                            "system": system.name,
                            "predicted_answer": sys_ans.answer,
                            "retrieved_texts": sys_ans.retrieved_texts,
                            "det_verdict": det_verdict,
                            "llm_verdict": None,
                            "llm_reason": None,
                            "hit_at_k": hit,
                            "latency_ms": round(sys_ans.latency_ms, 2),
                            "context_tokens": estimate_tokens(sys_ans.context),
                        }
                    )
            finally:
                system.cleanup(state)

            tokens_by_system[system.name]["prompt_tokens"] += active_llm.usage.prompt_tokens - p0
            tokens_by_system[system.name]["completion_tokens"] += (
                active_llm.usage.completion_tokens - c0
            )
            tokens_by_system[system.name]["embedding_tokens"] += (
                active_llm.usage.embedding_tokens - e0
            )
            tokens_by_system[system.name]["cache_hits"] += active_llm.usage.cache_hits - h0
            sys_tokens = tokens_by_system[system.name]
            sys_tokens["all_prompt_tokens"] += active_llm.usage.all_prompt_tokens - ap0
            sys_tokens["all_completion_tokens"] += active_llm.usage.all_completion_tokens - ac0
            sys_tokens["all_embedding_tokens"] += active_llm.usage.all_embedding_tokens - ae0

            if use_judge:
                q_by_id = {q["id"]: q for q in conv["questions"]}
                for row in conv_rows:
                    verdict = grade_llm_judge(
                        q_by_id[row["question_id"]],
                        row["predicted_answer"],
                        active_llm,
                    )
                    row["llm_verdict"] = verdict.verdict
                    row["llm_reason"] = verdict.reason

            rows_by_system[system.name].extend(conv_rows)
            all_rows.extend(conv_rows)

    chat_model = getattr(active_llm, "chat_model", cfg.openai_chat_model)
    embed_model = getattr(active_llm, "embed_model", cfg.openai_embed_model)

    system_summaries = {
        name: _summarize_system(
            name,
            rows_by_system[name],
            tokens_by_system[name],
            chat_model=chat_model,
            embed_model=embed_model,
            judge_enabled=use_judge,
        )
        for name in system_order
    }

    summary: dict[str, Any] = {
        "timestamp": ts_label,
        "note": note,
        "conversations": len(conversations),
        "questions_per_system": len(rows_by_system[system_order[0]]) if system_order else 0,
        "chat_model": chat_model,
        "embed_model": embed_model,
        "judge_enabled": use_judge,
        "query_rewrite": cfg.recall_query_rewrite,
        "seed": seed,
        "k": k,
        "systems": system_summaries,
    }

    preferred = "memlayer" if "memlayer" in system_order else system_order[0]
    prior_runs = _load_prior_summaries(
        Path(out_root),
        current_ts=ts_label,
        total_conversations=len(conversations),
        preferred_system=preferred,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    _plot_charts(out_dir, system_order, system_summaries)

    report_md = _render_report_md(
        summary,
        all_rows,
        system_order,
        prior_runs=prior_runs,
        run_note=note,
    )
    # Decay check is deterministic (no LLM calls), so it runs with every benchmark.
    decay_result = run_decay_check(cfg)
    summary["decay_check_passed"] = decay_result["passed"]
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "decay_check.json").write_text(
        json.dumps(decay_result, indent=2, default=str), encoding="utf-8"
    )
    decay_md = render_decay_markdown(decay_result).replace("# Decay Check", "## Decay Check", 1)
    report_md = report_md.rstrip("\n") + "\n\n" + decay_md
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    return out_dir, summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MemLayer memory benchmark.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output root directory.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="Conversations folder.")
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N conversations.")
    parser.add_argument(
        "--systems",
        type=str,
        default=None,
        help=f"Comma-separated systems (choices: {','.join(ALL_SYSTEM_NAMES)}).",
    )
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM-judge grading.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--k", type=int, default=8, help="Top-k memories/chunks retrieved.")
    parser.add_argument(
        "--rewrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override query rewriting on/off.",
    )
    parser.add_argument(
        "--note",
        type=str,
        default="Measured run",
        help="Short changelog label recorded in summary.json and report.md.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic FakeLLM instead of OpenAI (for smoke tests only).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m bench.run`."""
    args = _parse_args(argv)
    system_names = (
        [s.strip() for s in args.systems.split(",") if s.strip()] if args.systems else None
    )
    offline_llm: LLMProtocol | None = None
    cfg = get_settings()
    if args.offline:
        from tests.fakes import FakeLLM

        offline_llm = FakeLLM(embed_dim=cfg.embed_dim)

    out_dir, summary = run_benchmark(
        data_dir=args.data,
        out_root=args.out,
        limit=args.limit,
        system_names=system_names,
        use_judge=not args.no_judge,
        seed=args.seed,
        k=args.k,
        rewrite=args.rewrite,
        note=args.note,
        llm=offline_llm,
        settings=cfg,
    )
    print(f"Report written to: {out_dir}")
    for name, s in summary["systems"].items():
        print(
            f"  {name:<16} acc={_fmt_pct(s['accuracy']):>6} "
            f"upd={_fmt_pct(s['updated_fact_accuracy']):>6} "
            f"stale={_fmt_pct(s['stale_rate']):>6} "
            f"hit@k={_fmt_pct(s['hit_at_k']):>6} "
            f"tokens={s['total_tokens']:,} cost=${s['estimated_cost_usd']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
