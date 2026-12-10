"""Unified Monte Carlo experiment runner for all execution modes."""

from copy import deepcopy
from dataclasses import asdict
from statistics import mean
from uuid import uuid4

from src.algorithms.base import BaseAlgorithm
from src.algorithms.monte_carlo.core import Portfolio
from src.algorithms.monte_carlo.distributed import run_monte_carlo_distributed
from src.algorithms.monte_carlo.multicore import run_monte_carlo_multicore
from src.algorithms.monte_carlo.sequential import run_monte_carlo_sequential
from src.models import ExecutionMode, ExperimentConfig, ExperimentRecord
from src.monitoring.metrics import enrich_records_with_speedup


class MonteCarloAlgorithm(BaseAlgorithm):
    name = "Monte Carlo Simulation"
    description = "Simulate independent market scenarios and estimate portfolio risk."

    def prepare_data(self, config: ExperimentConfig) -> Portfolio:
        params = config.algorithm_params
        return Portfolio(**{
            key: params[key]
            for key in ("initial_value", "weights", "mean_returns", "volatility", "confidence")
            if key in params
        })

    def run_sequential(self, data, config, progress_callback=None, cancel_event=None):
        return run_monte_carlo_sequential(data, config, progress_callback, cancel_event)

    def run_multicore(self, data, config, progress_callback=None, cancel_event=None):
        return run_monte_carlo_multicore(data, config, progress_callback, cancel_event)

    def run_distributed(self, data, config, progress_callback=None, cancel_event=None):
        return run_monte_carlo_distributed(data, config, progress_callback, cancel_event)

    def run_experiment(
        self, config, data=None, group_id=None, progress_callback=None,
        cancel_event=None, notes="",
    ):
        portfolio = data if data is not None else self.prepare_data(config)
        config = deepcopy(config)
        config.algorithm = self.name
        config.algorithm_params.update(asdict(portfolio))
        if config.mode == ExecutionMode.SEQUENTIAL:
            config.n_workers = 1
        if config.repetitions <= 0:
            raise ValueError("Repetitions must be positive.")
        runs = [
            self.run(portfolio, config, progress_callback, cancel_event)
            for _ in range(config.repetitions)
        ]
        result = runs[-1]
        for metric in ("execution_time_sec", "compute_time_sec",
                       "communication_overhead_sec", "task_creation_overhead_sec"):
            setattr(result.metrics, metric, mean(getattr(run.metrics, metric) for run in runs))
        return result, ExperimentRecord(
            group_id=group_id, config=config, metrics=result.metrics,
            result_summary=result.summary, notes=notes,
        )

    def benchmark_all_modes(
        self, base_config, modes=None, data=None, progress_callback=None,
        cancel_event=None, history_store=None,
    ) -> list[ExperimentRecord]:
        portfolio = data if data is not None else self.prepare_data(base_config)
        records = []
        group = f"monte-carlo-{uuid4().hex[:8]}"
        for mode in modes or ExecutionMode:
            config = deepcopy(base_config)
            config.mode = mode
            _, record = self.run_experiment(
                config, data=portfolio, group_id=group, progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            records.append(record)
        enrich_records_with_speedup(records)
        if history_store is not None:
            history_store.save_many(records)
        return records
