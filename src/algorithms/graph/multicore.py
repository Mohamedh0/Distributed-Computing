"""Mode 2: Graph algorithms using Python multiprocessing."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from threading import Event
from typing import Any

from src.algorithms.base import ProgressCallback
from src.algorithms.graph.core import Graph, Node
from src.models import (
    AlgorithmResult,
    ExecutionMode,
    ExperimentConfig,
    PerformanceMetrics,
    ProgressUpdate,
    SchedulingStrategy,
    WorkerStats,
)
from src.monitoring.monitor import SystemMonitor

_WORKER_GRAPH: Graph = {}


def _init_worker(graph: Graph) -> None:
    """Store the graph once in each spawned worker process."""
    global _WORKER_GRAPH
    _WORKER_GRAPH = graph


def _timed_result(value: Any, item_count: int, started: float) -> dict[str, Any]:
    return {
        "worker_id": f"mp-worker-{os.getpid()}",
        "task_time": time.perf_counter() - started,
        "items": item_count,
        "value": value,
    }


def _expand_frontier(frontier: list[Node]) -> dict[str, Any]:
    started = time.perf_counter()
    edges = [
        (source, neighbor)
        for source in frontier
        for neighbor in _WORKER_GRAPH.get(source, [])
    ]
    return _timed_result(edges, len(frontier), started)


def _degree_chunk(nodes: list[Node]) -> dict[str, Any]:
    started = time.perf_counter()
    denominator = max(1, len(_WORKER_GRAPH) - 1)
    scores = {
        node: len(_WORKER_GRAPH.get(node, [])) / denominator
        for node in nodes
    }
    return _timed_result(scores, len(nodes), started)


def _page_rank_chunk(payload: tuple[list[Node], dict[Node, float], float, float]) -> dict[str, Any]:
    nodes, rank, dangling_rank, damping = payload
    started = time.perf_counter()
    count = len(_WORKER_GRAPH)
    scores: dict[Node, float] = {}

    for node in nodes:
        incoming = _WORKER_GRAPH.get(node, [])
        contribution = sum(
            rank[source] / len(_WORKER_GRAPH[source])
            for source in incoming
            if _WORKER_GRAPH.get(source, [])
        )
        scores[node] = (
            (1.0 - damping) / count
            + damping * dangling_rank / count
            + damping * contribution
        )

    return _timed_result(scores, len(nodes), started)


def _chunks(items: list[Node], chunk_size: int) -> list[list[Node]]:
    size = max(1, chunk_size)
    return [items[index : index + size] for index in range(0, len(items), size)]


def _parallel_bfs(
    graph: Graph,
    start: Node,
    target: Node | None,
    executor: ProcessPoolExecutor,
    chunk_size: int,
    collect: Any,
    cancel_event: Event | None,
) -> tuple[list[Node], dict[Node, int], dict[Node, Node | None]]:
    if start not in graph:
        return [], {}, {}

    frontier = [start]
    visited = {start}
    distance = {start: 0}
    parent: dict[Node, Node | None] = {start: None}
    order = [start]

    while frontier and (cancel_event is None or not cancel_event.is_set()):
        payloads = _chunks(frontier, chunk_size)
        results = collect(_expand_frontier, payloads)
        next_frontier: list[Node] = []

        # executor.map returns records in input order, keeping ties repeatable.
        for result in results:
            for source, neighbor in result["value"]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    distance[neighbor] = distance[source] + 1
                    parent[neighbor] = source
                    next_frontier.append(neighbor)

        order.extend(next_frontier)
        frontier = next_frontier
        if target is not None and target in visited:
            break

    return order, distance, parent


def _execute_operation(
    graph: Graph,
    params: dict[str, Any],
    executor: ProcessPoolExecutor,
    chunk_size: int,
    collect: Any,
    cancel_event: Event | None,
) -> dict[str, Any]:
    operation = str(params.get("operation", "bfs")).lower().replace("-", "_")
    nodes = list(graph)
    start = params.get("start_node", nodes[0] if nodes else None)

    if operation in {"bfs", "breadth_first_search"}:
        order, distances, _ = _parallel_bfs(
            graph, start, None, executor, chunk_size, collect, cancel_event
        )
        return {
            "operation": "bfs",
            "start_node": start,
            "visit_order": order,
            "distances": distances,
            "reachable_node_count": len(order),
        }

    if operation in {"shortest_path", "shortest_path_computation"}:
        target = params.get("target_node", nodes[-1] if nodes else None)
        _, _, parent = _parallel_bfs(
            graph, start, target, executor, chunk_size, collect, cancel_event
        )
        if target not in parent:
            path = None
        else:
            path: list[Node] = []
            node: Node | None = target
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
        return {
            "operation": "shortest_path",
            "start_node": start,
            "target_node": target,
            "path": path,
            "distance": len(path) - 1 if path is not None else None,
        }

    if operation in {"degree_centrality", "degree"}:
        scores: dict[Node, float] = {}
        for result in collect(_degree_chunk, _chunks(nodes, chunk_size)):
            scores.update(result["value"])
        top_nodes = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:20]
        return {"operation": "degree_centrality", "scores": scores, "top_nodes": top_nodes}

    if operation in {"page_rank", "pagerank"}:
        damping = float(params.get("damping", 0.85))
        tolerance = float(params.get("tolerance", 1e-8))
        max_iterations = int(params.get("max_iterations", 100))
        if not 0.0 <= damping <= 1.0 or tolerance <= 0 or max_iterations < 1:
            raise ValueError("Invalid PageRank damping, tolerance, or max_iterations.")

        count = len(nodes)
        rank = {node: 1.0 / count for node in nodes} if count else {}
        iterations = 0
        for iteration in range(1, max_iterations + 1):
            if cancel_event is not None and cancel_event.is_set():
                break
            dangling = sum(rank[node] for node in nodes if not graph[node])
            payloads = [
                (chunk, rank, dangling, damping)
                for chunk in _chunks(nodes, chunk_size)
            ]
            new_rank: dict[Node, float] = {}
            for result in collect(_page_rank_chunk, payloads):
                new_rank.update(result["value"])
            iterations = iteration
            if not nodes:
                break
            difference = max(abs(new_rank[node] - rank[node]) for node in nodes)
            rank = new_rank
            if difference < tolerance:
                break

        top_nodes = sorted(rank.items(), key=lambda item: item[1], reverse=True)[:20]
        return {
            "operation": "page_rank",
            "scores": rank,
            "top_nodes": top_nodes,
            "iterations": iterations,
        }

    raise ValueError(
        "Unknown graph operation. Choose bfs, shortest_path, "
        "degree_centrality, or page_rank."
    )


def run_graph_multicore(
    graph: Graph,
    config: ExperimentConfig,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> AlgorithmResult:
    """Run a graph operation in worker processes and collect shared metrics."""
    n_workers = max(1, int(config.n_workers))
    chunk_size = max(1, int(config.chunk_size))
    monitor = SystemMonitor(sample_interval_sec=0.05)
    monitor.start()
    wall_start = time.perf_counter()
    worker_map: dict[str, WorkerStats] = {}
    completed_tasks = 0
    worker_task_time = 0.0
    task_creation_time = 0.0
    result: dict[str, Any] = {"operation": config.algorithm_params.get("operation", "bfs")}
    operation_start = wall_start

    def collect(executor: ProcessPoolExecutor, function: Any, payloads: list[Any]) -> list[dict[str, Any]]:
        nonlocal completed_tasks, worker_task_time, task_creation_time
        if not payloads:
            return []
        task_creation_start = time.perf_counter()
        payload_list = list(payloads)
        task_creation_time += time.perf_counter() - task_creation_start
        # Small map chunks keep dynamic work assignment; larger chunks approximate
        # static pre-assignment when the experiment requests static scheduling.
        if config.scheduling == SchedulingStrategy.STATIC:
            map_chunk_size = max(1, len(payload_list) // (n_workers * 2))
        else:
            map_chunk_size = 1

        records = list(executor.map(function, payload_list, chunksize=map_chunk_size))
        for record in records:
            worker_id = record["worker_id"]
            stats = worker_map.setdefault(worker_id, WorkerStats(worker_id=worker_id))
            stats.tasks_completed += 1
            stats.total_task_time_sec += float(record["task_time"])
            stats.items_processed += int(record["items"])
            completed_tasks += 1
            worker_task_time += float(record["task_time"])
        return records

    def collect_with_active(
        executor: ProcessPoolExecutor,
        function: Any,
        payloads: list[Any],
    ) -> list[dict[str, Any]]:
        return collect(executor, function, payloads)

    try:
        pool_start = time.perf_counter()
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(graph,),
        ) as executor:
            task_creation_time += time.perf_counter() - pool_start
            operation_start = time.perf_counter()
            result = _execute_operation(
                graph,
                config.algorithm_params,
                executor,
                chunk_size,
                lambda function, payloads: collect_with_active(executor, function, payloads),
                cancel_event,
            )
    finally:
        system_stats = monitor.stop()

    total_wall = max(time.perf_counter() - wall_start, 1e-9)
    operation_wall = max(time.perf_counter() - operation_start, 0.0)
    worker_compute_wall = max(
        (stats.total_task_time_sec for stats in worker_map.values()),
        default=0.0,
    )
    compute_time = min(operation_wall, worker_compute_wall)
    communication_time = max(0.0, operation_wall - compute_time)
    node_count = len(graph)
    edge_count = sum(len(neighbors) for neighbors in graph.values()) // 2
    worker_times = [stats.total_task_time_sec for stats in worker_map.values()]
    average_worker_time = sum(worker_times) / len(worker_times) if worker_times else 0.0
    imbalance = max(worker_times) / average_worker_time if average_worker_time else 1.0
    utilization = (
        worker_task_time / (n_workers * total_wall) * 100.0
        if total_wall > 0
        else 0.0
    )

    if progress_callback is not None and completed_tasks:
        cpu_now, memory_now = monitor.current_snapshot()
        progress_callback(
            ProgressUpdate(
                mode=ExecutionMode.MULTICORE,
                step=1,
                total_steps=1,
                progress_percent=100.0,
                active_workers=len(worker_map),
                completed_tasks=completed_tasks,
                failed_tasks=0,
                recovered_tasks=0,
                cpu_percent=cpu_now,
                memory_mb=memory_now,
                elapsed_sec=total_wall,
                status_message=f"Completed {result['operation']} using multiprocessing.",
                worker_stats=list(worker_map.values()),
            )
        )

    metrics = PerformanceMetrics(
        execution_time_sec=total_wall,
        compute_time_sec=compute_time,
        communication_overhead_sec=communication_time,
        task_creation_overhead_sec=task_creation_time,
        avg_cpu_percent=system_stats["avg_cpu_percent"],
        peak_cpu_percent=system_stats["peak_cpu_percent"],
        avg_memory_mb=system_stats["avg_memory_mb"],
        peak_memory_mb=system_stats["peak_memory_mb"],
        n_workers=n_workers,
        completed_tasks=completed_tasks,
        failed_tasks=0,
        recovered_tasks=0,
        avg_task_time_sec=worker_task_time / completed_tasks if completed_tasks else 0.0,
        load_imbalance_ratio=max(1.0, imbalance),
        worker_utilization_percent=min(100.0, utilization),
        speedup=None,
        efficiency=None,
        worker_stats=list(worker_map.values()),
        fault_events=[],
    )
    return AlgorithmResult(
        metrics=metrics,
        summary={
            **result,
            "node_count": node_count,
            "edge_count": edge_count,
            "cancelled": bool(cancel_event and cancel_event.is_set()),
        },
    )
