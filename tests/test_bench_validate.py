"""Unit tests ensuring the Phase 7 benchmark dataset remains valid."""

from __future__ import annotations

from bench.validate import validate_dataset


def test_benchmark_dataset_validates_cleanly() -> None:
    report = validate_dataset()
    assert report.ok, f"Validation errors: {report.errors}"
    assert report.files_checked == 30
    assert report.question_type_counts["updated_fact"] >= 25
    assert report.question_type_counts["abstention"] >= 10
