"""Shared scheduling inputs, aggregation, and performance monitoring."""

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from src.algorithms.monte_carlo.core import summarize_losses
from src.models import (
    AlgorithmResult,
    ExecutionMode,
    FaultEvent,
    PerformanceMetrics,
    ProgressUpdate,
    SchedulingStrategy,
    WorkerStats,
)
from src.monitoring.metrics import compute_load_imbalance, compute_worker_utilization
from src.monitoring.monitor import SystemMonitor


@dataclass
class BatchSchedule:
    batches: Iterator[list[tuple[int, np.ndarray, str, float]]]
    creation_time: float = 0.0
    faults: list[FaultEvent] = field(default_factory=list)
    transfer_times: list[float] = field(default_factory=list)


def iter_chunks(config):
    for index, offset in enumerate(range(0, config.dataset_size, config.chunk_size)):
        yield index, offset, min(config.chunk_size, config.dataset_size - offset)


def make_batches(config, workers):
    chunks = list(iter_chunks(config))
    if config.scheduling == SchedulingStrategy.DYNAMIC:
        return [[chunk] for chunk in chunks]
    if config.load_balancing:
        # Spread chunks evenly and give each worker a fixed assignment.
        return [chunks[index::workers] for index in range(min(workers, len(chunks)))]
    # Fixed contiguous assignments with the remainder assigned to the last worker.
    workers = min(workers, len(chunks))
    size = len(chunks) // workers
    batches = [chunks[index * size:(index + 1) * size] for index in range(workers - 1)]
    batches.append(chunks[(workers - 1) * size:])
    return batches


def execute(portfolio, config, mode, schedule_batches, progress_callback, cancel_event) -> AlgorithmResult:
    if min(config.dataset_size, config.chunk_size, config.n_workers) <= 0:
        raise ValueError("Scenario count, chunk size, and worker count must be positive.")
    if config.random_seed < 0:
        raise ValueError("Random seed must be nonnegative.")
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Monte Carlo simulation cancelled.")

    n_workers = 1 if mode == ExecutionMode.SEQUENTIAL else config.n_workers
    stats: dict[str, WorkerStats] = {}
    completed = 0
    simulations = 0
    monitor = SystemMonitor()
    started = perf_counter()
    monitor.start()
    try:
        with ExitStack() as stack:
            losses = np.empty(config.dataset_size, dtype=np.float64)
            schedule = schedule_batches(stack, portfolio, config, n_workers)
            faults = schedule.faults
            for batch in schedule.batches:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Monte Carlo simulation cancelled.")
                for offset, values, worker, seconds in batch:
                    losses[offset:offset + len(values)] = values
                    entry = stats.setdefault(worker, WorkerStats(worker))
                    entry.tasks_completed += 1
                    entry.items_processed += len(values)
                    entry.total_task_time_sec += seconds
                    simulations += len(values)
                    completed += 1
                if progress_callback is not None:
                    cpu, memory = monitor.current_snapshot()
                    progress_callback(ProgressUpdate(
                        mode=mode, step=simulations, total_steps=config.dataset_size,
                        progress_percent=100 * simulations / config.dataset_size,
                        active_workers=n_workers, completed_tasks=completed,
                        failed_tasks=len(faults), recovered_tasks=len(faults),
                        cpu_percent=cpu, memory_mb=memory, elapsed_sec=perf_counter() - started,
                        worker_stats=list(stats.values()), fault_event=faults[-1] if faults else None,
                    ))

            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Monte Carlo simulation cancelled.")
            summary = summarize_losses(losses, portfolio)
    finally:
        system_metrics = monitor.stop()

    elapsed = perf_counter() - started
    for fault in faults:
        stats.setdefault(fault.worker_id, WorkerStats(fault.worker_id)).tasks_failed += 1
    worker_stats = list(stats.values())
    task_time = sum(entry.total_task_time_sec for entry in worker_stats)
    return AlgorithmResult(PerformanceMetrics(
        execution_time_sec=elapsed,
        compute_time_sec=max(entry.total_task_time_sec for entry in worker_stats),
        communication_overhead_sec=sum(schedule.transfer_times),
        task_creation_overhead_sec=schedule.creation_time,
        n_workers=n_workers, completed_tasks=completed,
        failed_tasks=len(faults), recovered_tasks=len(faults),
        avg_task_time_sec=task_time / completed,
        load_imbalance_ratio=compute_load_imbalance(worker_stats),
        worker_utilization_percent=compute_worker_utilization(worker_stats, elapsed, n_workers),
        worker_stats=worker_stats, fault_events=faults, **system_metrics,
    ), summary)

