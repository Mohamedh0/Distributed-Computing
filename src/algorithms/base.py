"""Base interface for pluggable computational algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from threading import Event
from typing import Any

from src.models import AlgorithmResult, ExecutionMode, ExperimentConfig, ProgressUpdate

ProgressCallback = Callable[[ProgressUpdate], None]


class BaseAlgorithm(ABC):
    """Abstract contract for every computational problem in this project.

    Engineers implementing Problem 2 (Graph Processing) or Problem 3
    (Monte Carlo Simulation) should subclass ``BaseAlgorithm`` so their
    algorithms integrate directly with the monitoring, comparison charts,
    experiment history, and CSV/PDF reporting modules.
    """

    name: str = "Base Algorithm"
    description: str = ""

    @abstractmethod
    def run_sequential(
        self,
        data: Any,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> AlgorithmResult:
        """Execute the algorithm sequentially in a single process."""

    @abstractmethod
    def run_multicore(
        self,
        data: Any,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> AlgorithmResult:
        """Execute the algorithm in parallel using Python multiprocessing."""

    @abstractmethod
    def run_distributed(
        self,
        data: Any,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> AlgorithmResult:
        """Execute the algorithm across workers using Dask Distributed."""

    def run(
        self,
        data: Any,
        config: ExperimentConfig,
        progress_callback: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> AlgorithmResult:
        """Dispatch execution to the mode specified in ``config``."""
        if config.mode == ExecutionMode.SEQUENTIAL:
            return self.run_sequential(data, config, progress_callback, cancel_event)
        if config.mode == ExecutionMode.MULTICORE:
            return self.run_multicore(data, config, progress_callback, cancel_event)
        if config.mode == ExecutionMode.DISTRIBUTED:
            return self.run_distributed(data, config, progress_callback, cancel_event)
        raise ValueError(f"Unsupported execution mode: {config.mode}")
