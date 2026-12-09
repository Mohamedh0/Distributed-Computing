"""Mode 1: Sequential K-Means clustering implementation (single process)."""

from __future__ import annotations

from threading import Event
import time

import numpy as np

from src.algorithms.base import ProgressCallback
from src.algorithms.kmeans.core import (
    combine_partials,
    compute_chunk_partial,
    initialize_centroids,
    max_centroid_shift,
)
from src.models import (
    ExecutionMode,
    ExperimentConfig,
    KMeansResult,
    PerformanceMetrics,
    ProgressUpdate,
    WorkerStats,
)
from src.monitoring.monitor import SystemMonitor


def run_kmeans_sequential(
    data: np.ndarray,
    config: ExperimentConfig,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
    return_labels: bool = False,
) -> KMeansResult:
    """Execute manual K-Means clustering sequentially in a single process."""
    params = config.algorithm_params
    n_clusters = int(params.get("n_clusters", 5))
    max_iter = int(params.get("max_iter", 50))
    tol = float(params.get("tol", 1e-4))
    init_method = str(params.get("init_method", "kmeans++"))

    monitor = SystemMonitor(sample_interval_sec=0.05)
    monitor.start()
    wall_start = time.perf_counter()

    centroids = initialize_centroids(
        data,
        n_clusters=n_clusters,
        method=init_method,
        random_seed=config.random_seed,
    )

    compute_time = 0.0
    completed_tasks = 0
    converged = False
    n_iterations = 0
    total_counts = np.zeros(n_clusters, dtype=np.int64)
    inertia = 0.0
    final_labels: np.ndarray | None = None

    worker_stat = WorkerStats(worker_id="sequential-main")

    try:
        for iteration in range(1, max_iter + 1):
            if cancel_event is not None and cancel_event.is_set():
                break

            t0 = time.perf_counter()
            p_sums, p_counts, p_inertia, labels = compute_chunk_partial(
                data,
                centroids,
                return_labels=return_labels,
            )
            new_centroids, total_counts, inertia = combine_partials(
                [(p_sums, p_counts, p_inertia)],
                centroids,
            )
            iter_time = time.perf_counter() - t0

            compute_time += iter_time
            completed_tasks += 1
            n_iterations = iteration
            worker_stat.tasks_completed += 1
            worker_stat.total_task_time_sec += iter_time
            worker_stat.items_processed += int(data.shape[0])
            if return_labels:
                final_labels = labels

            shift = max_centroid_shift(centroids, new_centroids)
            centroids = new_centroids

            if progress_callback is not None:
                cpu_now, mem_now = monitor.current_snapshot()
                progress_callback(
                    ProgressUpdate(
                        mode=ExecutionMode.SEQUENTIAL,
                        step=iteration,
                        total_steps=max_iter,
                        progress_percent=min(100.0, (iteration / max_iter) * 100.0),
                        active_workers=1,
                        completed_tasks=completed_tasks,
                        failed_tasks=0,
                        recovered_tasks=0,
                        cpu_percent=cpu_now,
                        memory_mb=mem_now,
                        elapsed_sec=time.perf_counter() - wall_start,
                        status_message=f"Iteration {iteration}/{max_iter} (shift={shift:.6f})",
                        worker_stats=[worker_stat],
                    )
                )

            if shift <= tol:
                converged = True
                break
    finally:
        sys_stats = monitor.stop()

    total_wall = max(time.perf_counter() - wall_start, 1e-9)
    avg_task_time = compute_time / completed_tasks if completed_tasks > 0 else 0.0

    metrics = PerformanceMetrics(
        execution_time_sec=total_wall,
        compute_time_sec=compute_time,
        communication_overhead_sec=0.0,
        task_creation_overhead_sec=0.0,
        avg_cpu_percent=sys_stats["avg_cpu_percent"],
        peak_cpu_percent=sys_stats["peak_cpu_percent"],
        avg_memory_mb=sys_stats["avg_memory_mb"],
        peak_memory_mb=sys_stats["peak_memory_mb"],
        n_workers=1,
        completed_tasks=completed_tasks,
        failed_tasks=0,
        recovered_tasks=0,
        avg_task_time_sec=avg_task_time,
        load_imbalance_ratio=1.0,
        worker_utilization_percent=min(100.0, (compute_time / total_wall) * 100.0),
        speedup=1.0,
        efficiency=1.0,
        worker_stats=[worker_stat],
        fault_events=[],
    )

    return KMeansResult(
        metrics=metrics,
        summary={
            "n_clusters": n_clusters,
            "n_iterations": n_iterations,
            "converged": converged,
            "inertia": float(inertia),
            "cluster_counts": [int(c) for c in total_counts],
        },
        centroids=centroids.tolist(),
        inertia=float(inertia),
        n_iterations=n_iterations,
        converged=converged,
        cluster_counts=[int(c) for c in total_counts],
        labels=final_labels.tolist() if final_labels is not None else None,
    )
