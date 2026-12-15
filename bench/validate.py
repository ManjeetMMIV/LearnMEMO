"""Validate benchmark conversation files against bench/schema.json and semantic rules."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_SCHEMA_PATH = BENCH_DIR / "schema.json"
DEFAULT_DATA_DIR = BENCH_DIR / "data" / "conversations"

EXPECTED_CATEGORY_COUNTS: dict[str, int] = {
    "stable_preference": 6,
    "changing_fact": 7,
    "explicit_correction": 4,
    "contradiction_across_sessions": 4,
    "retraction": 2,
    "multi_valued_and_people": 3,
    "trivia_and_noise": 2,
    "long_multi_session": 2,
}

QUESTION_TYPES = (
    "single_fact",
    "updated_fact",
    "history",
    "preference",
    "multi_hop",
    "abstention",
    "negation",
)


@dataclass
class ValidationReport:
    """Summary and errors produced by :func:`validate_dataset`."""

    files_checked: int
    total_sessions: int
    total_turns: int
    total_questions: int
    category_counts: dict[str, int]
    question_type_counts: dict[str, int]
    errors: list[str]

    @property
    def ok(self) -> bool:
        """Return True if validation produced zero errors."""
        return len(self.errors) == 0


def validate_dataset(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    schema_path: Path | str = DEFAULT_SCHEMA_PATH,
) -> ValidationReport:
    """Validate all benchmark conversation JSON files and dataset-level requirements."""
    conv_dir = Path(data_dir)
    schema_file = Path(schema_path)
    errors: list[str] = []

    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)

    expected_names = [f"c{i:02d}.json" for i in range(1, 31)]
    actual_files = sorted(p.name for p in conv_dir.glob("*.json")) if conv_dir.exists() else []
    missing = sorted(set(expected_names) - set(actual_files))
    extra = sorted(set(actual_files) - set(expected_names))
    if missing:
        errors.append(f"Missing conversation files: {missing}")
    if extra:
        errors.append(f"Unexpected conversation JSON files: {extra}")

    category_counts: Counter[str] = Counter()
    qtype_counts: Counter[str] = Counter()
    seen_qids: set[str] = set()
    total_sessions = 0
    total_turns = 0
    total_questions = 0
    files_checked = 0

    for name in expected_names:
        path = conv_dir / name
        if not path.is_file():
            continue
        files_checked += 1

        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{name}: failed to parse JSON: {exc}")
            continue

        schema_errs = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
        for err in schema_errs:
            loc = ".".join(str(p) for p in err.path) or "<root>"
            errors.append(f"{name}: schema error at {loc}: {err.message}")
        if schema_errs:
            continue

        stem = path.stem
        if data["id"] != stem:
            errors.append(f"{name}: id {data['id']!r} != {stem!r}")
        if data["user_id"] != f"bench_{stem}":
            errors.append(f"{name}: user_id {data['user_id']!r} != {'bench_' + stem!r}")

        category = data["category"]
        category_counts[category] += 1

        sessions = data["sessions"]
        total_sessions += len(sessions)
        if category == "long_multi_session" and len(sessions) < 5:
            errors.append(f"{name}: long_multi_session needs >= 5 sessions, got {len(sessions)}")
        if category in {
            "changing_fact",
            "explicit_correction",
            "contradiction_across_sessions",
            "retraction",
        } and len(sessions) < 2:
            errors.append(f"{name}: {category} needs >= 2 sessions, got {len(sessions)}")

        seen_sessions: set[str] = set()
        prev_ts: datetime | None = None
        for sess in sessions:
            sid = sess["session_id"]
            if sid in seen_sessions:
                errors.append(f"{name}: duplicate session_id {sid!r}")
            seen_sessions.add(sid)

            try:
                ts = datetime.fromisoformat(sess["timestamp"])
            except ValueError as exc:
                errors.append(f"{name}: session {sid} invalid timestamp: {exc}")
                continue
            if prev_ts is not None and ts < prev_ts:
                errors.append(f"{name}: session {sid} timestamp goes backwards")
            prev_ts = ts

            turns = sess["turns"]
            total_turns += len(turns)
            user_turns = sum(1 for t in turns if t["role"] == "user")
            if user_turns < 2:
                errors.append(f"{name}: session {sid} has fewer than 2 user turns")

        questions = data["questions"]
        total_questions += len(questions)
        for q_idx, q in enumerate(questions, start=1):
            qid = q["id"]
            expected_qid = f"{stem}_q{q_idx}"
            if qid != expected_qid:
                errors.append(f"{name}: question id {qid!r} != {expected_qid!r}")
            if qid in seen_qids:
                errors.append(f"{name}: duplicate global question id {qid!r}")
            seen_qids.add(qid)

            qtype = q["type"]
            qtype_counts[qtype] += 1
            accept = q["accept"]
            reject = q["reject"]

            for term in [*accept, *reject]:
                if term != term.lower() or term != term.strip():
                    errors.append(f"{name}:{qid}: term {term!r} must be stripped lowercase")

            overlap = set(accept) & set(reject)
            if overlap:
                errors.append(f"{name}:{qid}: accept/reject overlap: {sorted(overlap)}")

            for acc in accept:
                for rej in reject:
                    if rej in acc:
                        errors.append(
                            f"{name}:{qid}: reject substring {rej!r} appears inside accept {acc!r}"
                        )

            q_lower = q["question"].lower()
            for rej in reject:
                if rej in q_lower:
                    errors.append(
                        f"{name}:{qid}: reject term {rej!r} appears inside the question text"
                    )

            if qtype == "abstention":
                if q["answer"] != "UNKNOWN":
                    errors.append(f"{name}:{qid}: abstention answer must be 'UNKNOWN'")
            else:
                if not accept:
                    errors.append(f"{name}:{qid}: non-abstention question needs non-empty accept")
                if q["answer"].upper() == "UNKNOWN":
                    errors.append(f"{name}:{qid}: non-abstention question has UNKNOWN answer")
                ans_lower = q["answer"].lower()
                if accept and not any(acc in ans_lower for acc in accept):
                    errors.append(
                        f"{name}:{qid}: canonical answer {q['answer']!r} matches no accept term"
                    )
                for rej in reject:
                    if rej in ans_lower:
                        errors.append(
                            f"{name}:{qid}: reject term {rej!r} matches canonical answer"
                        )

    if files_checked == 30:
        for cat, expected_count in EXPECTED_CATEGORY_COUNTS.items():
            actual_count = category_counts.get(cat, 0)
            if actual_count != expected_count:
                errors.append(
                    f"Category {cat!r}: expected {expected_count} conversations, got {actual_count}"
                )
        updated_count = qtype_counts.get("updated_fact", 0)
        if updated_count < 25:
            errors.append(
                f"Expected >= 25 'updated_fact' questions, got {updated_count}"
            )
        if qtype_counts.get("abstention", 0) < 10:
            errors.append(
                f"Expected >= 10 'abstention' questions, got {qtype_counts.get('abstention', 0)}"
            )
        missing_qtypes = [qt for qt in QUESTION_TYPES if qtype_counts.get(qt, 0) == 0]
        if missing_qtypes:
            errors.append(f"Missing question types: {missing_qtypes}")

    return ValidationReport(
        files_checked=files_checked,
        total_sessions=total_sessions,
        total_turns=total_turns,
        total_questions=total_questions,
        category_counts=dict(sorted(category_counts.items())),
        question_type_counts=dict(sorted(qtype_counts.items())),
        errors=errors,
    )


def print_report(report: ValidationReport) -> None:
    """Print validation summary tables to stdout."""
    print(
        f"Checked {report.files_checked} files | "
        f"{report.total_sessions} sessions | "
        f"{report.total_turns} turns | "
        f"{report.total_questions} questions"
    )
    print("\nBy category:")
    for cat in EXPECTED_CATEGORY_COUNTS:
        print(f"  {cat:<30} {report.category_counts.get(cat, 0)}")

    print("\nBy question type:")
    for qtype in QUESTION_TYPES:
        print(f"  {qtype:<30} {report.question_type_counts.get(qtype, 0)}")

    if report.errors:
        print(f"\nFAILED with {len(report.errors)} error(s):")
        for err in report.errors:
            print(f"  - {err}")
    else:
        print("\nVALIDATION PASSED.")


def main() -> int:
    """CLI entrypoint for `python -m bench.validate`."""
    report = validate_dataset()
    print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
