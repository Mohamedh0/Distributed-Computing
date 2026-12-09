"""Tests for performance metrics formulas and system resource monitoring."""

from __future__ import annotations

import time

import pytest

from src.models import ExperimentRecord, WorkerStats
from src.monitoring.metrics import (
    build_comparison_summary,
    compute_efficiency,
    compute_load_imbalance,
    compute_scalability,
    compute_speedup,
    compute_worker_utilization,
    enrich_records_with_speedup,
)
from src.monitoring.monitor import SystemMonitor, get_system_info


def test_speedup_and_efficiency_formulas() -> None:
    s = compute_speedup(10.0, 2.5)
    assert s == pytest.approx(4.0)
    assert compute_efficiency(s, 4) == pytest.approx(1.0)
    assert compute_efficiency(s, 8) == pytest.approx(0.5)

    with pytest.raises(ValueError):
        compute_speedup(0.0, 1.0)
    with pytest.raises(ValueError):
        compute_efficiency(2.0, 0)


def test_load_imbalance_and_worker_utilization() -> None:
    balanced = [
        WorkerStats("w1", tasks_completed=5, total_task_time_sec=2.0),
        WorkerStats("w2", tasks_completed=5, total_task_time_sec=2.0),
    ]
    assert compute_load_imbalance(balanced) == pytest.approx(1.0)
    assert compute_worker_utilization(balanced, total_wall_time_sec=2.5, n_workers=2) == pytest.approx(
        80.0
    )

    imbalanced = [
        WorkerStats("w1", tasks_completed=5, total_task_time_sec=3.0),
        WorkerStats("w2", tasks_completed=5, total_task_time_sec=1.0),
    ]
    assert compute_load_imbalance(imbalanced) == pytest.approx(1.5)


def test_enrich_records_and_comparison_summary(
    sample_experiment_records: list[ExperimentRecord],
) -> None:
    enriched = enrich_records_with_speedup(sample_experiment_records)
    seq, mc, dist = enriched

    assert seq.metrics.speedup == pytest.approx(1.0)
    assert seq.metrics.efficiency == pytest.approx(1.0)
    assert mc.metrics.speedup == pytest.approx(2.0 / 0.65)
    assert mc.metrics.efficiency == pytest.approx((2.0 / 0.65) / 4.0)
    assert dist.metrics.speedup == pytest.approx(2.0 / 0.90)

    summary = build_comparison_summary(enriched)
    assert summary["fastest_mode"] == "multicore"
    assert set(summary["modes"].keys()) == {"sequential", "multicore", "distributed"}

    scalability = compute_scalability(enriched, x_axis="dataset_size")
    assert scalability["sequential"] == [(10_000, 2.0)]
    assert scalability["multicore"] == [(10_000, 0.65)]


def test_system_monitor_and_info() -> None:
    info = get_system_info()
    assert info.logical_cores >= 1
    assert info.total_memory_gb > 0.0

    monitor = SystemMonitor(sample_interval_sec=0.02)
    monitor.start()
    time.sleep(0.06)
    cpu_now, mem_now = monitor.current_snapshot()
    stats = monitor.stop()

    assert cpu_now >= 0.0
    assert mem_now > 0.0
    assert stats["peak_memory_mb"] >= stats["avg_memory_mb"] > 0.0
    assert stats["peak_cpu_percent"] >= stats["avg_cpu_percent"] >= 0.0
