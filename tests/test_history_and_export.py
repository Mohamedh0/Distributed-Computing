"""Tests for Section 6: Experiment History storage and CSV / PDF report export."""

from __future__ import annotations

import csv
from pathlib import Path

from src.history.exporters import CSV_FIELDNAMES, export_to_csv, export_to_pdf_report
from src.history.store import ExperimentHistoryStore
from src.models import ExecutionMode, ExperimentRecord


def test_history_store_crud_and_filtering(
    history_store: ExperimentHistoryStore,
    sample_experiment_records: list[ExperimentRecord],
) -> None:
    assert history_store.count() == 0

    ids = history_store.save_many(sample_experiment_records)
    assert len(ids) == 3
    assert history_store.count() == 3

    fetched = history_store.get("exp-mc-002")
    assert fetched is not None
    assert fetched.config.mode == ExecutionMode.MULTICORE
    assert fetched.metrics.n_workers == 4
    assert len(fetched.metrics.worker_stats) == 4

    dist_only = history_store.list_all(mode=ExecutionMode.DISTRIBUTED)
    assert len(dist_only) == 1
    assert dist_only[0].experiment_id == "exp-dist-003"
    assert len(dist_only[0].metrics.fault_events) == 1

    limited = history_store.list_all(limit=2)
    assert len(limited) == 2

    comparison = history_store.compare(["exp-seq-001", "exp-mc-002", "exp-dist-003"])
    assert comparison["fastest_mode"] == "multicore"
    assert len(comparison["records"]) == 3

    assert history_store.delete("exp-seq-001") is True
    assert history_store.delete("non-existent") is False
    assert history_store.count() == 2

    removed = history_store.clear()
    assert removed == 2
    assert history_store.count() == 0


def test_export_to_csv(
    sample_experiment_records: list[ExperimentRecord],
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "reports" / "experiments.csv"
    result_path = export_to_csv(sample_experiment_records, csv_path)

    assert result_path == csv_path
    assert csv_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        rows = list(reader)

    assert len(rows) == 3
    modes = [r["mode"] for r in rows]
    assert modes == ["sequential", "multicore", "distributed"]
    assert float(rows[1]["speedup"]) > 1.0
    assert rows[2]["failed_tasks"] == "1"
    assert rows[2]["recovered_tasks"] == "1"


def test_export_to_csv_empty(tmp_path: Path) -> None:
    csv_path = tmp_path / "empty.csv"
    export_to_csv([], csv_path)
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        assert list(reader) == []


def test_export_to_pdf_report_with_charts(
    sample_experiment_records: list[ExperimentRecord],
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "reports" / "performance_report.pdf"
    result_path = export_to_pdf_report(
        sample_experiment_records,
        pdf_path,
        title="K-Means 3-Mode Performance Report",
        include_charts=True,
    )

    assert result_path == pdf_path
    assert pdf_path.exists()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 10_000


def test_export_to_pdf_report_empty(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty_report.pdf"
    export_to_pdf_report([], pdf_path, include_charts=False)
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF-")
