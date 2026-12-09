"""Performance evaluation formulas (Section 7 of project specification).

Implements:
1. Execution Time
2. Speedup: S = T_sequential / T_parallel
3. Parallel Efficiency: E = S / P
4. Scalability (strong/weak scaling series across workers or dataset sizes)
5. Load Imbalance & Worker Utilization
6. Communication Overhead analysis
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.models import ExecutionMode, ExperimentRecord, WorkerStats


def compute_speedup(sequential_time_sec: float, parallel_time_sec: float) -> float:
    """Compute speedup ``S = T_seq / T_par``."""
    if sequential_time_sec <= 0.0 or parallel_time_sec <= 0.0:
        raise ValueError("Execution times must be strictly positive.")
    return sequential_time_sec / parallel_time_sec


def compute_efficiency(speedup: float, n_workers: int) -> float:
    """Compute parallel efficiency ``E = S / P`` (as a ratio, e.g., 0.85 = 85%)."""
    if n_workers <= 0:
        raise ValueError("n_workers must be positive.")
    return speedup / float(n_workers)


def compute_load_imbalance(worker_stats: list[WorkerStats]) -> float:
    """Compute load imbalance ratio ``max_worker_time / mean_worker_time``.

    A value of ``1.0`` indicates perfectly balanced work across workers;
    values significantly greater than ``1.0`` indicate workload imbalance.
    """
    times = [w.total_task_time_sec for w in worker_stats if w.tasks_completed > 0]
    if not times:
        return 1.0
    mean_t = sum(times) / len(times)
    if mean_t <= 1e-12:
        return 1.0
    return max(times) / mean_t


def compute_worker_utilization(
    worker_stats: list[WorkerStats],
    total_wall_time_sec: float,
    n_workers: int,
) -> float:
    """Estimate aggregate worker utilization percentage ``[0, 100]``.

    Calculated as ``sum(worker_task_time) / (n_workers * total_wall_time) * 100``,
    clamped to ``[0.0, 100.0]``.
    """
    if total_wall_time_sec <= 1e-12 or n_workers <= 0:
        return 0.0
    total_busy = sum(w.total_task_time_sec for w in worker_stats)
    pct = (total_busy / (total_wall_time_sec * n_workers)) * 100.0
    return max(0.0, min(100.0, pct))


def enrich_records_with_speedup(records: list[ExperimentRecord]) -> list[ExperimentRecord]:
    """Compute and attach ``speedup`` and ``efficiency`` across matching experiments.

    Matches parallel/distributed records against the sequential baseline sharing
    the same ``(algorithm, dataset_size, group_id)`` (or falling back to
    ``(algorithm, dataset_size)`` if ``group_id`` is absent).
    """
    baselines_by_group: dict[tuple[str, int, str], float] = {}
    baselines_by_size: dict[tuple[str, int], float] = {}

    for rec in records:
        if rec.config.mode == ExecutionMode.SEQUENTIAL and rec.metrics.execution_time_sec > 0:
            if rec.group_id:
                baselines_by_group[(rec.config.algorithm, rec.config.dataset_size, rec.group_id)] = (
                    rec.metrics.execution_time_sec
                )
            baselines_by_size[(rec.config.algorithm, rec.config.dataset_size)] = (
                rec.metrics.execution_time_sec
            )

    for rec in records:
        t_exec = rec.metrics.execution_time_sec
        if t_exec <= 0:
            continue

        if rec.config.mode == ExecutionMode.SEQUENTIAL:
            rec.metrics.speedup = 1.0
            rec.metrics.efficiency = 1.0
            continue

        t_seq = None
        if rec.group_id:
            t_seq = baselines_by_group.get(
                (rec.config.algorithm, rec.config.dataset_size, rec.group_id)
            )
        if t_seq is None:
            t_seq = baselines_by_size.get((rec.config.algorithm, rec.config.dataset_size))

        if t_seq is not None and t_seq > 0:
            s = compute_speedup(t_seq, t_exec)
            rec.metrics.speedup = s
            rec.metrics.efficiency = compute_efficiency(s, max(1, rec.metrics.n_workers))

    return records


def compute_scalability(
    records: list[ExperimentRecord],
    x_axis: str = "dataset_size",
) -> dict[str, list[tuple[int, float]]]:
    """Group execution times by mode across ``dataset_size`` or ``n_workers``.

    Returns:
        Mapping ``mode_value -> sorted list of (x_value, avg_execution_time_sec)``.
    """
    if x_axis not in {"dataset_size", "n_workers"}:
        raise ValueError("x_axis must be 'dataset_size' or 'n_workers'.")

    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        x_val = rec.config.dataset_size if x_axis == "dataset_size" else rec.metrics.n_workers
        grouped[rec.config.mode.value][int(x_val)].append(rec.metrics.execution_time_sec)

    series: dict[str, list[tuple[int, float]]] = {}
    for mode_val, x_map in grouped.items():
        pts = sorted(
            (x, sum(times) / len(times))
            for x, times in x_map.items()
            if times
        )
        series[mode_val] = pts
    return series


def build_comparison_summary(records: list[ExperimentRecord]) -> dict[str, Any]:
    """Build a structured summary comparing Sequential, Multi-Core, and Distributed runs."""
    enrich_records_with_speedup(records)

    by_mode: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for rec in records:
        by_mode[rec.config.mode.value].append(rec)

    summary: dict[str, Any] = {"modes": {}, "fastest_mode": None}
    fastest_time = float("inf")

    for mode_val, recs in by_mode.items():
        avg_time = sum(r.metrics.execution_time_sec for r in recs) / len(recs)
        speedups = [r.metrics.speedup for r in recs if r.metrics.speedup is not None]
        effs = [r.metrics.efficiency for r in recs if r.metrics.efficiency is not None]
        avg_mem = sum(r.metrics.peak_memory_mb for r in recs) / len(recs)
        avg_cpu = sum(r.metrics.avg_cpu_percent for r in recs) / len(recs)
        avg_util = sum(r.metrics.worker_utilization_percent for r in recs) / len(recs)
        avg_comm = sum(r.metrics.communication_overhead_sec for r in recs) / len(recs)

        summary["modes"][mode_val] = {
            "count": len(recs),
            "avg_execution_time_sec": round(avg_time, 6),
            "avg_speedup": round(sum(speedups) / len(speedups), 4) if speedups else None,
            "avg_efficiency_percent": (
                round((sum(effs) / len(effs)) * 100.0, 2) if effs else None
            ),
            "avg_peak_memory_mb": round(avg_mem, 2),
            "avg_cpu_percent": round(avg_cpu, 2),
            "avg_worker_utilization_percent": round(avg_util, 2),
            "avg_communication_overhead_sec": round(avg_comm, 6),
        }

        if avg_time < fastest_time:
            fastest_time = avg_time
            summary["fastest_mode"] = mode_val

    return summary
