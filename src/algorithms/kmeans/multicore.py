"""Mode 2: Multi-Core K-Means clustering using Python multiprocessing.

Supports:
- Static scheduling (pre-partitioned batches per worker)
- Dynamic scheduling (task queue submitted to workers as they become available)
- Load balancing (balanced chunk partitioning + per-worker imbalance metrics)
- Fault tolerance simulation (simulated worker failure, detection, rescheduling, recovery)
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from threading import Event
from typing import Any

import numpy as np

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


def _mp_worker_chunk_task(
    chunk: np.ndarray,
    centroids: np.ndarray,
    chunk_index: int,
    should_fail: bool = False,
) -> dict[str, Any]:
    """Top-level picklable worker function for multiprocessing K-Means."""
    worker_id = f"mp-worker-{os.getpid()}"
    if should_fail:
        raise RuntimeError(
            f"Simulated worker failure on {worker_id} while processing chunk {chunk_index}"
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


def _mp_worker_static_batch(
    batch_chunks: list[tuple[int, np.ndarray]],
    centroids: np.ndarray,
    fail_chunk_index: int | None = None,
) -> list[dict[str, Any]]:
    """Process a statically pre-assigned batch of chunks in one worker process."""
    results: list[dict[str, Any]] = []
    for chunk_idx, chunk in batch_chunks:
        res = _mp_worker_chunk_task(
            chunk,
            centroids,
            chunk_idx,
            should_fail=(fail_chunk_index is not None and chunk_idx == fail_chunk_index),
        )
        results.append(res)
    return results


def run_kmeans_multicore(
    data: np.ndarray,
    config: ExperimentConfig,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
    return_labels: bool = False,
) -> KMeansResult:
    """Execute manual K-Means clustering across multiple CPU processes."""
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
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            for iteration in range(1, max_iter + 1):
                if cancel_event is not None and cancel_event.is_set():
                    break

                partials: list[tuple[np.ndarray, np.ndarray, float]] = []
                iter_fault_event: FaultEvent | None = None

                # Decide if we inject a simulated fault on iteration 1
                inject_now = config.simulate_fault and not fault_injected and len(chunks) > 0
                fail_idx = 0 if inject_now else None

                if config.scheduling == SchedulingStrategy.STATIC:
                    # Static scheduling: pre-assign chunks round-robin to n_workers batches
                    t_create_start = time.perf_counter()
                    batches: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_workers)]
                    for idx, chunk in enumerate(chunks):
                        batches[idx % n_workers].append((idx, chunk))
                    active_batches = [b for b in batches if b]
                    futures = {
                        executor.submit(_mp_worker_static_batch, batch, centroids, fail_idx): batch
                        for batch in active_batches
                    }
                    total_task_creation_time += time.perf_counter() - t_create_start

                    for fut in as_completed(futures):
                        batch = futures[fut]
                        try:
                            batch_results = fut.result()
                            for res in batch_results:
                                _record_task_result(res)
                                partials.append(
                                    (
                                        res["partial_sums"],
                                        res["partial_counts"],
                                        float(res["partial_inertia"]),
                                    )
                                )
                        except Exception as exc:
                            # Fault detected: recover by rescheduling the failed batch
                            fault_injected = True
                            failed_tasks += 1
                            rec_start = time.perf_counter()
                            recovered_results = executor.submit(
                                _mp_worker_static_batch, batch, centroids, None
                            ).result()
                            rec_time = time.perf_counter() - rec_start
                            recovered_tasks += 1
                            iter_fault_event = FaultEvent(
                                iteration=iteration,
                                worker_id="mp-failed-worker",
                                chunk_index=batch[0][0],
                                reason=str(exc),
                                recovered=True,
                                recovery_time_sec=rec_time,
                            )
                            fault_events.append(iter_fault_event)
                            for res in recovered_results:
                                _record_task_result(res)
                                partials.append(
                                    (
                                        res["partial_sums"],
                                        res["partial_counts"],
                                        float(res["partial_inertia"]),
                                    )
                                )
                else:
                    # Dynamic scheduling: submit individual chunk tasks to the pool
                    t_create_start = time.perf_counter()
                    future_to_idx = {
                        executor.submit(
                            _mp_worker_chunk_task,
                            chunk,
                            centroids,
                            idx,
                            should_fail=(fail_idx is not None and idx == fail_idx),
                        ): idx
                        for idx, chunk in enumerate(chunks)
                    }
                    total_task_creation_time += time.perf_counter() - t_create_start

                    for fut in as_completed(future_to_idx):
                        idx = future_to_idx[fut]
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
                            # Fault detected: reschedule unfinished chunk to a healthy worker
                            fault_injected = True
                            failed_tasks += 1
                            rec_start = time.perf_counter()
                            res = executor.submit(
                                _mp_worker_chunk_task,
                                chunks[idx],
                                centroids,
                                idx,
                                False,
                            ).result()
                            rec_time = time.perf_counter() - rec_start
                            recovered_tasks += 1
                            iter_fault_event = FaultEvent(
                                iteration=iteration,
                                worker_id="mp-failed-worker",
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
                            mode=ExecutionMode.MULTICORE,
                            step=iteration,
                            total_steps=max_iter,
                            progress_percent=min(100.0, (iteration / max_iter) * 100.0),
                            active_workers=n_workers,
                            completed_tasks=completed_tasks,
                            failed_tasks=failed_tasks,
                            recovered_tasks=recovered_tasks,
                            cpu_percent=cpu_now,
                            memory_mb=mem_now,
                            elapsed_sec=time.perf_counter() - wall_start,
                            status_message=(
                                f"Multi-Core Iteration {iteration}/{max_iter} (shift={shift:.6f})"
                            ),
                            worker_stats=list(worker_map.values()),
                            fault_event=iter_fault_event,
                        )
                    )

                if shift <= tol:
                    converged = True
                    break
    finally:
        sys_stats = monitor.stop()

    total_wall = max(time.perf_counter() - wall_start, 1e-9)
    worker_stats_list = list(worker_map.values())

    # Effective parallel compute time vs measurable communication/scheduling overhead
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
