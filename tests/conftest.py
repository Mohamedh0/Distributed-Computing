"""Shared pytest fixtures for K-Means, charts, and experiment history tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import generate_synthetic_dataset
from src.history.store import ExperimentHistoryStore
from src.models import (
    ExecutionMode,
    ExperimentConfig,
    ExperimentRecord,
    FaultEvent,
    PerformanceMetrics,
    SchedulingStrategy,
    WorkerStats,
)


@pytest.fixture
def sample_dataset() -> np.ndarray:
    """Small well-separated clustered dataset for fast unit/integration tests."""
    return generate_synthetic_dataset(
        n_samples=600,
        n_features=3,
        n_clusters=4,
        cluster_std=0.8,
        random_seed=42,
    )


@pytest.fixture
def sample_experiment_records() -> list[ExperimentRecord]:
    """Synthetic 3-mode benchmark records for metrics, charts, and export tests."""
    group_id = "bench-sample01"

    seq_rec = ExperimentRecord(
        experiment_id="exp-seq-001",
        group_id=group_id,
        config=ExperimentConfig(
            algorithm="K-Means Clustering",
            mode=ExecutionMode.SEQUENTIAL,
            dataset_size=10_000,
            n_workers=1,
            chunk_size=10_000,
            scheduling=SchedulingStrategy.STATIC,
            algorithm_params={"n_clusters": 5, "n_features": 4, "max_iter": 30},
        ),
        metrics=PerformanceMetrics(
            execution_time_sec=2.0,
            compute_time_sec=1.95,
            communication_overhead_sec=0.0,
            task_creation_overhead_sec=0.0,
            avg_cpu_percent=28.0,
            peak_cpu_percent=35.0,
            avg_memory_mb=120.0,
            peak_memory_mb=140.0,
            n_workers=1,
            completed_tasks=10,
            failed_tasks=0,
            recovered_tasks=0,
            avg_task_time_sec=0.195,
            load_imbalance_ratio=1.0,
            worker_utilization_percent=97.5,
            worker_stats=[
                WorkerStats(
                    worker_id="sequential-main",
                    tasks_completed=10,
                    total_task_time_sec=1.95,
                    items_processed=100_000,
                )
            ],
        ),
        result_summary={"n_clusters": 5, "n_iterations": 10, "converged": True, "inertia": 1234.5},
    )

    mc_rec = ExperimentRecord(
        experiment_id="exp-mc-002",
        group_id=group_id,
        config=ExperimentConfig(
            algorithm="K-Means Clustering",
            mode=ExecutionMode.MULTICORE,
            dataset_size=10_000,
            n_workers=4,
            chunk_size=2_500,
            scheduling=SchedulingStrategy.DYNAMIC,
            algorithm_params={"n_clusters": 5, "n_features": 4, "max_iter": 30},
        ),
        metrics=PerformanceMetrics(
            execution_time_sec=0.65,
            compute_time_sec=0.52,
            communication_overhead_sec=0.10,
            task_creation_overhead_sec=0.03,
            avg_cpu_percent=82.0,
            peak_cpu_percent=95.0,
            avg_memory_mb=210.0,
            peak_memory_mb=250.0,
            n_workers=4,
            completed_tasks=40,
            failed_tasks=0,
            recovered_tasks=0,
            avg_task_time_sec=0.052,
            load_imbalance_ratio=1.08,
            worker_utilization_percent=80.0,
            worker_stats=[
                WorkerStats("mp-worker-1", 10, 0, 0.50, 25_000),
                WorkerStats("mp-worker-2", 10, 0, 0.54, 25_000),
                WorkerStats("mp-worker-3", 10, 0, 0.51, 25_000),
                WorkerStats("mp-worker-4", 10, 0, 0.53, 25_000),
            ],
        ),
        result_summary={"n_clusters": 5, "n_iterations": 10, "converged": True, "inertia": 1234.5},
    )

    dist_rec = ExperimentRecord(
        experiment_id="exp-dist-003",
        group_id=group_id,
        config=ExperimentConfig(
            algorithm="K-Means Clustering",
            mode=ExecutionMode.DISTRIBUTED,
            dataset_size=10_000,
            n_workers=4,
            chunk_size=2_500,
            scheduling=SchedulingStrategy.DYNAMIC,
            simulate_fault=True,
            algorithm_params={"n_clusters": 5, "n_features": 4, "max_iter": 30},
        ),
        metrics=PerformanceMetrics(
            execution_time_sec=0.90,
            compute_time_sec=0.55,
            communication_overhead_sec=0.28,
            task_creation_overhead_sec=0.07,
            avg_cpu_percent=75.0,
            peak_cpu_percent=90.0,
            avg_memory_mb=320.0,
            peak_memory_mb=380.0,
            n_workers=4,
            completed_tasks=40,
            failed_tasks=1,
            recovered_tasks=1,
            avg_task_time_sec=0.055,
            load_imbalance_ratio=1.12,
            worker_utilization_percent=61.1,
            worker_stats=[
                WorkerStats("tcp://127.0.0.1:50001", 11, 0, 0.60, 27_500),
                WorkerStats("tcp://127.0.0.1:50002", 9, 1, 0.50, 22_500),
                WorkerStats("tcp://127.0.0.1:50003", 10, 0, 0.55, 25_000),
                WorkerStats("tcp://127.0.0.1:50004", 10, 0, 0.55, 25_000),
            ],
            fault_events=[
                FaultEvent(
                    iteration=1,
                    worker_id="dask-failed-worker",
                    chunk_index=0,
                    reason="Simulated Dask worker failure",
                    recovered=True,
                    recovery_time_sec=0.045,
                )
            ],
        ),
        result_summary={"n_clusters": 5, "n_iterations": 10, "converged": True, "inertia": 1234.5},
    )

    return [seq_rec, mc_rec, dist_rec]


@pytest.fixture
def history_store(tmp_path: Path) -> ExperimentHistoryStore:
    """Isolated SQLite experiment history store per test."""
    return ExperimentHistoryStore(db_path=tmp_path / "test_experiments.db")
