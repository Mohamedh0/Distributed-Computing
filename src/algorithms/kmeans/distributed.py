"""Mode 3: Distributed K-Means clustering using Dask Distributed.

Distributes dataset chunks across Dask workers, collects partial cluster sums
and counts, combines them to update centroids, measures communication & task
creation overhead, and handles simulated/real worker failures via recovery.
"""

from __future__ import annotations

import os
import time
from threading import Event
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from dask.distributed import Client

from src.algorithms.base import ProgressCallback
from src.algorithms.kmeans.core import (
    combine_partials,
    compute_chunk_partial,
    initialize_centroids,
    max_centroid_shift,
)
from src.data.dataset import split_into_chunks
from src.models import (
    ExecutionMode,
    ExperimentConfig,
    FaultEvent,
    KMeansResult,
    PerformanceMetrics,
    ProgressUpdate,
    SchedulingStrategy,
    WorkerStats,
)
from src.monitoring.metrics import compute_load_imbalance, compute_worker_utilization
from src.monitoring.monitor import SystemMonitor


def _dask_worker_chunk_task(
    chunk: np.ndarray,
    centroids: np.ndarray,
    chunk_index: int,
    should_fail: bool = False,
) -> dict[str, Any]:
    """Top-level Dask task function executed on a distributed worker."""
    try:
        from dask.distributed import get_worker

        worker_id = str(get_worker().address)
    except Exception:
        worker_id = f"dask-worker-{os.getpid()}"

    if should_fail:
        raise RuntimeError(
            f"Simulated Dask worker failure on {worker_id} for chunk {chunk_index}"
        )

    t0 = time.perf_counter()
    p_sums, p_counts, p_inertia, _ = compute_chunk_partial(chunk, centroids, return_labels=False)
    elapsed = time.perf_counter() - t0
    return {
        "worker_id": worker_id,
        "chunk_index": chunk_index,
        "partial_sums": p_sums,
        "partial_counts": p_counts,
        "partial_inertia": p_inertia,
        "task_time": elapsed,
        "n_items": int(chunk.shape[0]),
    }


def run_kmeans_distributed(
    data: np.ndarray,
    config: ExperimentConfig,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
    return_labels: bool = False,
    client: Client | None = None,
) -> KMeansResult:
    """Execute manual K-Means clustering across Dask Distributed workers."""
    try:
        from dask.distributed import Client, LocalCluster, as_completed
    except ImportError as exc:
        raise ImportError(
            "dask[distributed] is required for Distributed mode. "
            "Install dependencies with: python -m pip install -e '.[dev]'"
        ) from exc

    params = config.algorithm_params
    n_clusters = int(params.get("n_clusters", 5))
    max_iter = int(params.get("max_iter", 50))
    tol = float(params.get("tol", 1e-4))
    init_method = str(params.get("init_method", "kmeans++"))
    n_workers = max(1, int(config.n_workers))

    monitor = SystemMonitor(sample_interval_sec=0.05)
    monitor.start()
    wall_start = time.perf_counter()

    centroids = initialize_centroids(
        data,
        n_clusters=n_clusters,
        method=init_method,
        random_seed=config.random_seed,
    )

    chunks = split_into_chunks(
        data,
        chunk_size=config.chunk_size,
        load_balancing=config.load_balancing,
        n_workers=n_workers,
    )

    owns_cluster = client is None
    cluster: LocalCluster | None = None
    active_client: Client | None = client

    worker_map: dict[str, WorkerStats] = {}
    fault_events: list[FaultEvent] = []
    completed_tasks = 0
    failed_tasks = 0
    recovered_tasks = 0
    total_compute_time = 0.0
    total_task_creation_time = 0.0
    converged = False
    n_iterations = 0
    total_counts = np.zeros(n_clusters, dtype=np.int64)
    inertia = 0.0
    fault_injected = False

    def _record_task_result(res: dict[str, Any]) -> None:
        nonlocal completed_tasks, total_compute_time
        wid = res["worker_id"]
        if wid not in worker_map:
            worker_map[wid] = WorkerStats(worker_id=wid)
        ws = worker_map[wid]
        ws.tasks_completed += 1
        ws.total_task_time_sec += float(res["task_time"])
        ws.items_processed += int(res["n_items"])
        completed_tasks += 1
        total_compute_time += float(res["task_time"])

    try:
        if owns_cluster:
            cluster = LocalCluster(
                n_workers=n_workers,
                threads_per_worker=1,
                processes=True,
                dashboard_address=None,
            )
            active_client = Client(cluster)

        assert active_client is not None
        worker_addresses = list(active_client.scheduler_info().get("workers", {}).keys())

        # Scatter chunks to Dask worker memory once so they are reused across iterations
        t_scatter_start = time.perf_counter()
        if config.scheduling == SchedulingStrategy.STATIC and worker_addresses:
            scattered_chunks = [
                active_client.scatter(
                    chunk,
                    workers=[worker_addresses[idx % len(worker_addresses)]],
                )
                for idx, chunk in enumerate(chunks)
            ]
        else:
            scattered_chunks = active_client.scatter(chunks)
        total_task_creation_time += time.perf_counter() - t_scatter_start

        for iteration in range(1, max_iter + 1):
            if cancel_event is not None and cancel_event.is_set():
                break

            partials: list[tuple[np.ndarray, np.ndarray, float]] = []
            iter_fault_event: FaultEvent | None = None

            inject_now = config.simulate_fault and not fault_injected and len(scattered_chunks) > 0
            fail_idx = 0 if inject_now else None

            t_submit_start = time.perf_counter()
            futures_map = {}
            for idx, chunk_fut in enumerate(scattered_chunks):
                submit_kwargs: dict[str, Any] = {
                    "pure": False,
                    "key": f"kmeans-iter{iteration}-chunk{idx}",
                }
                if config.scheduling == SchedulingStrategy.STATIC and worker_addresses:
                    submit_kwargs["workers"] = [worker_addresses[idx % len(worker_addresses)]]

                fut = active_client.submit(
                    _dask_worker_chunk_task,
                    chunk_fut,
                    centroids,
                    idx,
                    (fail_idx is not None and idx == fail_idx),
                    **submit_kwargs,
                )
                futures_map[fut] = idx
            total_task_creation_time += time.perf_counter() - t_submit_start

            for fut in as_completed(list(futures_map.keys())):
                idx = futures_map[fut]
                try:
                    res = fut.result()
                    _record_task_result(res)
                    partials.append(
                        (
                            res["partial_sums"],
                            res["partial_counts"],
                            float(res["partial_inertia"]),
                        )
                    )
                except Exception as exc:
                    # Worker/task failure detected: reschedule unfinished task on healthy worker
                    fault_injected = True
                    failed_tasks += 1
                    rec_start = time.perf_counter()
                    recovery_fut = active_client.submit(
                        _dask_worker_chunk_task,
                        scattered_chunks[idx],
                        centroids,
                        idx,
                        False,
                        pure=False,
                        key=f"kmeans-iter{iteration}-chunk{idx}-recovery",
                    )
                    res = recovery_fut.result()
                    rec_time = time.perf_counter() - rec_start
                    recovered_tasks += 1
                    iter_fault_event = FaultEvent(
                        iteration=iteration,
                        worker_id="dask-failed-worker",
                        chunk_index=idx,
                        reason=str(exc),
                        recovered=True,
                        recovery_time_sec=rec_time,
                    )
                    fault_events.append(iter_fault_event)
                    _record_task_result(res)
                    partials.append(
                        (
                            res["partial_sums"],
                            res["partial_counts"],
                            float(res["partial_inertia"]),
                        )
                    )

            new_centroids, total_counts, inertia = combine_partials(partials, centroids)
            n_iterations = iteration
            shift = max_centroid_shift(centroids, new_centroids)
            centroids = new_centroids

            if progress_callback is not None:
                cpu_now, mem_now = monitor.current_snapshot()
                progress_callback(
                    ProgressUpdate(
                        mode=ExecutionMode.DISTRIBUTED,
                        step=iteration,
                        total_steps=max_iter,
                        progress_percent=min(100.0, (iteration / max_iter) * 100.0),
                        active_workers=len(worker_addresses) or n_workers,
                        completed_tasks=completed_tasks,
                        failed_tasks=failed_tasks,
                        recovered_tasks=recovered_tasks,
                        cpu_percent=cpu_now,
                        memory_mb=mem_now,
                        elapsed_sec=time.perf_counter() - wall_start,
                        status_message=(
                            f"Dask Iteration {iteration}/{max_iter} (shift={shift:.6f})"
                        ),
                        worker_stats=list(worker_map.values()),
                        fault_event=iter_fault_event,
                    )
                )

            if shift <= tol:
                converged = True
                break
    finally:
        if owns_cluster:
            if active_client is not None:
                active_client.close()
            if cluster is not None:
                cluster.close()
        sys_stats = monitor.stop()

    total_wall = max(time.perf_counter() - wall_start, 1e-9)
    worker_stats_list = list(worker_map.values())

    effective_parallel_compute = total_compute_time / max(1, len(worker_stats_list) or n_workers)
    comm_overhead = max(0.0, total_wall - effective_parallel_compute - total_task_creation_time)
    avg_task_time = total_compute_time / completed_tasks if completed_tasks > 0 else 0.0

    final_labels: list[int] | None = None
    if return_labels:
        _, _, _, lbls = compute_chunk_partial(data, centroids, return_labels=True)
        final_labels = lbls.tolist() if lbls is not None else None

    metrics = PerformanceMetrics(
        execution_time_sec=total_wall,
        compute_time_sec=effective_parallel_compute,
        communication_overhead_sec=comm_overhead,
        task_creation_overhead_sec=total_task_creation_time,
        avg_cpu_percent=sys_stats["avg_cpu_percent"],
        peak_cpu_percent=sys_stats["peak_cpu_percent"],
        avg_memory_mb=sys_stats["avg_memory_mb"],
        peak_memory_mb=sys_stats["peak_memory_mb"],
        n_workers=n_workers,
        completed_tasks=completed_tasks,
        failed_tasks=failed_tasks,
        recovered_tasks=recovered_tasks,
        avg_task_time_sec=avg_task_time,
        load_imbalance_ratio=compute_load_imbalance(worker_stats_list),
        worker_utilization_percent=compute_worker_utilization(
            worker_stats_list, total_wall, n_workers
        ),
        worker_stats=worker_stats_list,
        fault_events=fault_events,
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
        labels=final_labels,
    )
