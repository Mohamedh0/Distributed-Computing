"""Integration tests for Sequential, Multi-Core, and Dask Distributed K-Means engines."""

from __future__ import annotations

from threading import Event

import numpy as np
import pytest

from src.algorithms.kmeans.distributed import run_kmeans_distributed
from src.algorithms.kmeans.multicore import run_kmeans_multicore
from src.algorithms.kmeans.runner import KMeansAlgorithm
from src.algorithms.kmeans.sequential import run_kmeans_sequential
from src.history.store import ExperimentHistoryStore
from src.models import (
    ExecutionMode,
    ExperimentConfig,
    ProgressUpdate,
    SchedulingStrategy,
)


def _base_config(mode: ExecutionMode, n_samples: int, **overrides) -> ExperimentConfig:
    cfg = ExperimentConfig(
        algorithm="K-Means Clustering",
        mode=mode,
        dataset_size=n_samples,
        n_workers=2,
        chunk_size=150,
        scheduling=SchedulingStrategy.DYNAMIC,
        load_balancing=True,
        simulate_fault=False,
        random_seed=42,
        algorithm_params={"n_clusters": 4, "max_iter": 40, "tol": 1e-5, "init_method": "kmeans++"},
    )
    for key, val in overrides.items():
        setattr(cfg, key, val)
    return cfg


def test_sequential_kmeans_converges_and_reports_progress(sample_dataset: np.ndarray) -> None:
    updates: list[ProgressUpdate] = []
    cfg = _base_config(ExecutionMode.SEQUENTIAL, len(sample_dataset), n_workers=1)
    res = run_kmeans_sequential(
        sample_dataset,
        cfg,
        progress_callback=updates.append,
        return_labels=True,
    )

    assert res.converged is True
    assert res.n_iterations >= 1
    assert sum(res.cluster_counts) == len(sample_dataset)
    assert res.labels is not None and len(res.labels) == len(sample_dataset)
    assert len(updates) == res.n_iterations
    assert res.metrics.execution_time_sec > 0.0
    assert res.metrics.completed_tasks == res.n_iterations
    assert res.metrics.failed_tasks == 0


def test_sequential_kmeans_cancellation(sample_dataset: np.ndarray) -> None:
    cancel = Event()
    cancel.set()
    cfg = _base_config(ExecutionMode.SEQUENTIAL, len(sample_dataset), n_workers=1)
    res = run_kmeans_sequential(sample_dataset, cfg, cancel_event=cancel)
    assert res.n_iterations == 0
    assert res.converged is False


@pytest.mark.parametrize(
    "scheduling",
    [SchedulingStrategy.STATIC, SchedulingStrategy.DYNAMIC],
)
def test_multicore_matches_sequential_exactly(
    sample_dataset: np.ndarray,
    scheduling: SchedulingStrategy,
) -> None:
    seq_cfg = _base_config(ExecutionMode.SEQUENTIAL, len(sample_dataset), n_workers=1)
    mc_cfg = _base_config(
        ExecutionMode.MULTICORE,
        len(sample_dataset),
        n_workers=2,
        chunk_size=150,
        scheduling=scheduling,
    )

    seq_res = run_kmeans_sequential(sample_dataset, seq_cfg)
    mc_res = run_kmeans_multicore(sample_dataset, mc_cfg)

    assert mc_res.converged == seq_res.converged
    assert mc_res.n_iterations == seq_res.n_iterations
    assert mc_res.cluster_counts == seq_res.cluster_counts
    np.testing.assert_allclose(mc_res.inertia, seq_res.inertia, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mc_res.centroids, seq_res.centroids, rtol=1e-9, atol=1e-9)
    assert mc_res.metrics.completed_tasks >= mc_res.n_iterations
    assert mc_res.metrics.load_imbalance_ratio >= 1.0


def test_multicore_fault_tolerance_and_recovery(sample_dataset: np.ndarray) -> None:
    seq_cfg = _base_config(ExecutionMode.SEQUENTIAL, len(sample_dataset), n_workers=1)
    mc_cfg = _base_config(
        ExecutionMode.MULTICORE,
        len(sample_dataset),
        n_workers=2,
        chunk_size=150,
        simulate_fault=True,
    )

    seq_res = run_kmeans_sequential(sample_dataset, seq_cfg)
    mc_res = run_kmeans_multicore(sample_dataset, mc_cfg)

    assert mc_res.metrics.failed_tasks == 1
    assert mc_res.metrics.recovered_tasks == 1
    assert len(mc_res.metrics.fault_events) == 1
    assert mc_res.metrics.fault_events[0].recovered is True
    # Recovery yields mathematically identical final centroids & inertia
    np.testing.assert_allclose(mc_res.inertia, seq_res.inertia, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mc_res.centroids, seq_res.centroids, rtol=1e-9, atol=1e-9)


def test_distributed_dask_matches_sequential_and_recovers_fault(
    sample_dataset: np.ndarray,
) -> None:
    seq_cfg = _base_config(ExecutionMode.SEQUENTIAL, len(sample_dataset), n_workers=1)
    dist_cfg = _base_config(
        ExecutionMode.DISTRIBUTED,
        len(sample_dataset),
        n_workers=2,
        chunk_size=200,
        scheduling=SchedulingStrategy.DYNAMIC,
        simulate_fault=True,
    )

    seq_res = run_kmeans_sequential(sample_dataset, seq_cfg)
    dist_res = run_kmeans_distributed(sample_dataset, dist_cfg)

    assert dist_res.converged == seq_res.converged
    assert dist_res.n_iterations == seq_res.n_iterations
    assert dist_res.cluster_counts == seq_res.cluster_counts
    np.testing.assert_allclose(dist_res.inertia, seq_res.inertia, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(dist_res.centroids, seq_res.centroids, rtol=1e-9, atol=1e-9)
    assert dist_res.metrics.failed_tasks == 1
    assert dist_res.metrics.recovered_tasks == 1
    assert len(dist_res.metrics.fault_events) == 1
    assert dist_res.metrics.fault_events[0].recovered is True


def test_kmeans_algorithm_benchmark_all_modes_and_persists(
    sample_dataset: np.ndarray,
    history_store: ExperimentHistoryStore,
) -> None:
    algo = KMeansAlgorithm()
    base_cfg = _base_config(ExecutionMode.SEQUENTIAL, len(sample_dataset), n_workers=2)

    records = algo.benchmark_all_modes(
        base_config=base_cfg,
        data=sample_dataset,
        history_store=history_store,
    )

    assert len(records) == 3
    modes = [r.config.mode for r in records]
    assert modes == [
        ExecutionMode.SEQUENTIAL,
        ExecutionMode.MULTICORE,
        ExecutionMode.DISTRIBUTED,
    ]
    assert len({r.group_id for r in records}) == 1
    assert history_store.count() == 3

    # Speedup & efficiency enriched for all 3 modes
    for rec in records:
        assert rec.metrics.speedup is not None and rec.metrics.speedup > 0
        assert rec.metrics.efficiency is not None and rec.metrics.efficiency > 0
