"""Unified K-Means algorithm runner supporting single-mode and 3-mode benchmarks."""

from __future__ import annotations

from copy import deepcopy
from threading import Event
from typing import Any
import uuid

import numpy as np

from src.algorithms.base import BaseAlgorithm, ProgressCallback
from src.algorithms.kmeans.distributed import run_kmeans_distributed
from src.algorithms.kmeans.multicore import run_kmeans_multicore
from src.algorithms.kmeans.sequential import run_kmeans_sequential
from src.data.dataset import generate_synthetic_dataset, load_dataset
from src.models import ExecutionMode, ExperimentConfig, ExperimentRecord, KMeansResult
from src.monitoring.metrics import enrich_records_with_speedup


class KMeansAlgorithm(BaseAlgorithm):
    """Problem 1: Large-Scale K-Means Clustering (Sequential, Multi-Core, Distributed)."""

    name = "K-Means Clustering"
    description = (
        "Manual large-scale K-Means clustering supporting Sequential, Multi-Core "
        "(Python multiprocessing), and Distributed (Dask Distributed) execution."
    )

    def prepare_data(self, config: ExperimentConfig) -> np.ndarray:
        """Load dataset from ``config.dataset_path`` or generate synthetic points."""
        if config.dataset_path:
            data = load_dataset(config.dataset_path)
            config.dataset_size = int(data.shape[0])
            config.algorithm_params["n_features"] = int(data.shape[1])
            return data

        params = config.algorithm_params
        return generate_synthetic_dataset(
            n_samples=config.dataset_size,
            n_features=int(params.get("n_features", 4)),
            n_clusters=int(params.get("n_clusters", 5)),
            random_seed=config.random_seed,
        )

    def run_sequential(
        self,
        data: np.ndarray,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> KMeansResult:
        return run_kmeans_sequential(
            data,
            config,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

    def run_multicore(
        self,
        data: np.ndarray,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> KMeansResult:
        return run_kmeans_multicore(
            data,
            config,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

    def run_distributed(
        self,
        data: np.ndarray,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> KMeansResult:
        return run_kmeans_distributed(
            data,
            config,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

    def run_experiment(
        self,
        config: ExperimentConfig,
        data: np.ndarray | None = None,
        group_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
        notes: str = "",
    ) -> tuple[KMeansResult, ExperimentRecord]:
        """Run a single experiment (handling repetitions) and return result + record."""
        dataset = data if data is not None else self.prepare_data(config)
        repetitions = max(1, int(config.repetitions))

        results: list[KMeansResult] = []
        for _ in range(repetitions):
            if cancel_event is not None and cancel_event.is_set():
                break
            res = self.run(dataset, config, progress_callback, cancel_event)
            assert isinstance(res, KMeansResult)
            results.append(res)

        if not results:
            raise RuntimeError("Experiment was cancelled before completing any repetition.")

        # Use the last result for centroids/summary and average timing metrics across repetitions
        final_res = results[-1]
        if len(results) > 1:
            final_res.metrics.execution_time_sec = sum(
                r.metrics.execution_time_sec for r in results
            ) / len(results)
            final_res.metrics.compute_time_sec = sum(
                r.metrics.compute_time_sec for r in results
            ) / len(results)
            final_res.metrics.communication_overhead_sec = sum(
                r.metrics.communication_overhead_sec for r in results
            ) / len(results)

        record = ExperimentRecord(
            group_id=group_id,
            config=deepcopy(config),
            metrics=final_res.metrics,
            result_summary=dict(final_res.summary),
            notes=notes,
        )
        return final_res, record

    def benchmark_all_modes(
        self,
        base_config: ExperimentConfig,
        modes: list[ExecutionMode] | None = None,
        data: np.ndarray | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
        history_store: Any | None = None,
    ) -> list[ExperimentRecord]:
        """Run Sequential, Multi-Core, and Distributed on the same dataset and compare them.

        Automatically enriches records with Speedup & Parallel Efficiency and
        saves them to ``history_store`` if provided.
        """
        target_modes = modes or [
            ExecutionMode.SEQUENTIAL,
            ExecutionMode.MULTICORE,
            ExecutionMode.DISTRIBUTED,
        ]
        dataset = data if data is not None else self.prepare_data(base_config)
        group_id = f"bench-{uuid.uuid4().hex[:8]}"
        records: list[ExperimentRecord] = []

        for mode in target_modes:
            if cancel_event is not None and cancel_event.is_set():
                break
            cfg = deepcopy(base_config)
            cfg.mode = mode
            if mode == ExecutionMode.SEQUENTIAL:
                cfg.n_workers = 1
            _, rec = self.run_experiment(
                cfg,
                data=dataset,
                group_id=group_id,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            records.append(rec)

        enrich_records_with_speedup(records)

        if history_store is not None:
            for rec in records:
                history_store.save(rec)

        return records
