"""Mode 1: Sequential graph algorithms in a single process."""

from __future__ import annotations

import time
from threading import Event
from typing import Any

from src.algorithms.base import ProgressCallback
from src.algorithms.graph.core import (
    Graph,
    breadth_first_search,
    degree_centrality,
    page_rank,
    shortest_path,
)
from src.models import (
    AlgorithmResult,
    ExecutionMode,
    ExperimentConfig,
    PerformanceMetrics,
    ProgressUpdate,
    WorkerStats,
)
from src.monitoring.monitor import SystemMonitor


def _run_operation(graph: Graph, params: dict[str, Any]) -> dict[str, Any]:
    """Run one selected graph operation and shape its result for the UI/history."""
    operation = str(params.get("operation", "bfs")).lower().replace("-", "_")
    nodes = list(graph)
    start = params.get("start_node", nodes[0] if nodes else None)

    if operation in {"bfs", "breadth_first_search"}:
        order, distances = breadth_first_search(graph, start)
        return {
            "operation": "bfs",
            "start_node": start,
            "visit_order": order,
            "distances": distances,
            "reachable_node_count": len(order),
        }

    if operation in {"shortest_path", "shortest_path_computation"}:
        target = params.get("target_node", nodes[-1] if nodes else None)
        path = shortest_path(graph, start, target)
        return {
            "operation": "shortest_path",
            "start_node": start,
            "target_node": target,
            "path": path,
            "distance": len(path) - 1 if path is not None else None,
        }

    if operation in {"degree_centrality", "degree"}:
        scores = degree_centrality(graph)
        top_nodes = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:20]
        return {
            "operation": "degree_centrality",
            "scores": scores,
            "top_nodes": top_nodes,
        }

    if operation in {"page_rank", "pagerank"}:
        scores = page_rank(
            graph,
            damping=float(params.get("damping", 0.85)),
            tolerance=float(params.get("tolerance", 1e-8)),
            max_iterations=int(params.get("max_iterations", 100)),
        )
        top_nodes = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:20]
        return {
            "operation": "page_rank",
            "scores": scores,
            "top_nodes": top_nodes,
        }

    raise ValueError(
        "Unknown graph operation. Choose bfs, shortest_path, "
        "degree_centrality, or page_rank."
    )


def run_graph_sequential(
    graph: Graph,
    config: ExperimentConfig,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> AlgorithmResult:
    """Run the configured graph operation sequentially and collect shared metrics."""
    monitor = SystemMonitor(sample_interval_sec=0.05)
    monitor.start()
    wall_start = time.perf_counter()
    compute_time = 0.0
    result: dict[str, Any] = {"operation": config.algorithm_params.get("operation", "bfs")}
    completed_tasks = 0

    try:
        if cancel_event is None or not cancel_event.is_set():
            compute_start = time.perf_counter()
            result = _run_operation(graph, config.algorithm_params)
            compute_time = time.perf_counter() - compute_start
            completed_tasks = 1
    finally:
        system_stats = monitor.stop()

    total_wall = max(time.perf_counter() - wall_start, 1e-9)
    node_count = len(graph)
    edge_count = sum(len(neighbors) for neighbors in graph.values()) // 2
    worker_stat = WorkerStats(
        worker_id="sequential-main",
        tasks_completed=completed_tasks,
        total_task_time_sec=compute_time,
        items_processed=node_count,
    )

    if progress_callback is not None and completed_tasks:
        cpu_now, memory_now = monitor.current_snapshot()
        progress_callback(
            ProgressUpdate(
                mode=ExecutionMode.SEQUENTIAL,
                step=1,
                total_steps=1,
                progress_percent=100.0,
                active_workers=1,
                completed_tasks=completed_tasks,
                failed_tasks=0,
                recovered_tasks=0,
                cpu_percent=cpu_now,
                memory_mb=memory_now,
                elapsed_sec=total_wall,
                status_message=f"Completed {result['operation']} for {node_count} nodes.",
                worker_stats=[worker_stat],
            )
        )

    metrics = PerformanceMetrics(
        execution_time_sec=total_wall,
        compute_time_sec=compute_time,
        communication_overhead_sec=0.0,
        task_creation_overhead_sec=0.0,
        avg_cpu_percent=system_stats["avg_cpu_percent"],
        peak_cpu_percent=system_stats["peak_cpu_percent"],
        avg_memory_mb=system_stats["avg_memory_mb"],
        peak_memory_mb=system_stats["peak_memory_mb"],
        n_workers=1,
        completed_tasks=completed_tasks,
        failed_tasks=0,
        recovered_tasks=0,
        avg_task_time_sec=compute_time if completed_tasks else 0.0,
        load_imbalance_ratio=1.0,
        worker_utilization_percent=min(100.0, compute_time / total_wall * 100.0),
        speedup=1.0 if completed_tasks else None,
        efficiency=1.0 if completed_tasks else None,
        worker_stats=[worker_stat],
        fault_events=[],
    )

    summary = {
        **result,
        "node_count": node_count,
        "edge_count": edge_count,
        "cancelled": completed_tasks == 0,
    }
    return AlgorithmResult(metrics=metrics, summary=summary)
