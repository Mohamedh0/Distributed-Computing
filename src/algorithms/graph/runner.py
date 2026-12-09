"""Unified Graph Processing runner for all execution modes."""

from __future__ import annotations

import uuid
from copy import deepcopy
from threading import Event
from typing import Any

from src.algorithms.base import BaseAlgorithm, ProgressCallback
from src.algorithms.graph.core import (
    Graph,
    generate_random_graph,
    load_graph_from_csv,
)
from src.algorithms.graph.distributed import run_graph_distributed
from src.algorithms.graph.multicore import run_graph_multicore
from src.algorithms.graph.sequential import run_graph_sequential
from src.models import (
    AlgorithmResult,
    ExecutionMode,
    ExperimentConfig,
    ExperimentRecord,
)
from src.monitoring.metrics import enrich_records_with_speedup


_OPERATION_TITLES = {
    "bfs": "BFS",
    "breadth_first_search": "BFS",
    "shortest_path": "Shortest Path",
    "shortest_path_computation": "Shortest Path",
    "degree_centrality": "Degree Centrality",
    "degree": "Degree Centrality",
    "page_rank": "PageRank",
    "pagerank": "PageRank",
}


def _algorithm_label(params: dict[str, Any]) -> str:
    operation = str(params.get("operation", "bfs")).lower().replace("-", "_")
    title = _OPERATION_TITLES.get(operation, operation.replace("_", " ").title())
    return f"Graph Processing - {title}"


class GraphAlgorithm(BaseAlgorithm):
    """Problem 2: graph algorithms in sequential, multicore, and Dask modes."""

    name = "Graph Processing"
    description = (
        "BFS, unweighted shortest path, degree centrality, and PageRank "
        "for undirected graphs across Sequential, Multi-Core, and Dask modes."
    )

    def prepare_data(self, config: ExperimentConfig) -> Graph:
        """Load an edge-list CSV or generate a reproducible synthetic graph."""
        if config.dataset_path:
            graph = load_graph_from_csv(config.dataset_path)
        else:
            node_count = int(config.algorithm_params.get("n_nodes", config.dataset_size))
            maximum_edges = node_count * (node_count - 1) // 2
            edge_count = int(
                config.algorithm_params.get(
                    "n_edges",
                    min(3 * node_count, maximum_edges),
                )
            )
            graph = generate_random_graph(
                node_count=node_count,
                edge_count=edge_count,
                random_seed=config.random_seed,
            )

        config.dataset_size = len(graph)
        config.algorithm = _algorithm_label(config.algorithm_params)
        config.algorithm_params["n_nodes"] = len(graph)
        config.algorithm_params["n_edges"] = (
            sum(len(neighbors) for neighbors in graph.values()) // 2
        )
        return graph

    def run_sequential(
        self,
        data: Graph,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> AlgorithmResult:
        return run_graph_sequential(data, config, progress_callback, cancel_event)

    def run_multicore(
        self,
        data: Graph,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> AlgorithmResult:
        return run_graph_multicore(data, config, progress_callback, cancel_event)

    def run_distributed(
        self,
        data: Graph,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> AlgorithmResult:
        return run_graph_distributed(data, config, progress_callback, cancel_event)

    def run_experiment(
        self,
        config: ExperimentConfig,
        data: Graph | None = None,
        group_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
        notes: str = "",
    ) -> tuple[AlgorithmResult, ExperimentRecord]:
        """Run one configured operation and return its result and history record."""
        graph = data if data is not None else self.prepare_data(config)
        config.algorithm = _algorithm_label(config.algorithm_params)
        results: list[AlgorithmResult] = []

        for _ in range(max(1, int(config.repetitions))):
            if cancel_event is not None and cancel_event.is_set():
                break
            results.append(self.run(graph, config, progress_callback, cancel_event))

        if not results:
            raise RuntimeError("Experiment was cancelled before completing any repetition.")

        final_result = results[-1]
        if len(results) > 1:
            final_result.metrics.execution_time_sec = sum(
                item.metrics.execution_time_sec for item in results
            ) / len(results)
            final_result.metrics.compute_time_sec = sum(
                item.metrics.compute_time_sec for item in results
            ) / len(results)
            final_result.metrics.communication_overhead_sec = sum(
                item.metrics.communication_overhead_sec for item in results
            ) / len(results)

        record = ExperimentRecord(
            group_id=group_id,
            config=deepcopy(config),
            metrics=final_result.metrics,
            result_summary=dict(final_result.summary),
            notes=notes,
        )
        return final_result, record

    def benchmark_all_modes(
        self,
        base_config: ExperimentConfig,
        modes: list[ExecutionMode] | None = None,
        data: Graph | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
        history_store: Any | None = None,
    ) -> list[ExperimentRecord]:
        """Run the selected graph operation in all modes on the same graph."""
        target_modes = modes or [
            ExecutionMode.SEQUENTIAL,
            ExecutionMode.MULTICORE,
            ExecutionMode.DISTRIBUTED,
        ]
        graph = data if data is not None else self.prepare_data(base_config)
        group_id = f"graph-bench-{uuid.uuid4().hex[:8]}"
        records: list[ExperimentRecord] = []

        for mode in target_modes:
            if cancel_event is not None and cancel_event.is_set():
                break
            config = deepcopy(base_config)
            config.algorithm = _algorithm_label(config.algorithm_params)
            config.mode = mode
            if mode == ExecutionMode.SEQUENTIAL:
                config.n_workers = 1
            _, record = self.run_experiment(
                config,
                data=graph,
                group_id=group_id,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            records.append(record)

        enrich_records_with_speedup(records)
        if history_store is not None:
            for record in records:
                history_store.save(record)
        return records