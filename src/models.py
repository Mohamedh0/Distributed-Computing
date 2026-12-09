"""Shared data models for algorithms, performance monitoring, comparison, and history.

Designed so multiple algorithms (K-Means, Graph Processing, Monte Carlo, etc.)
share a unified schema for execution, benchmarking, visualization, and reporting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid


class ExecutionMode(str, Enum):
    """Supported execution modes for the computational engine."""

    SEQUENTIAL = "sequential"
    MULTICORE = "multicore"
    DISTRIBUTED = "distributed"

    @property
    def display_name(self) -> str:
        mapping = {
            ExecutionMode.SEQUENTIAL: "Sequential",
            ExecutionMode.MULTICORE: "Multi-Core",
            ExecutionMode.DISTRIBUTED: "Distributed (Dask)",
        }
        return mapping[self]


class SchedulingStrategy(str, Enum):
    """Task scheduling strategies for parallel execution."""

    STATIC = "static"
    DYNAMIC = "dynamic"


@dataclass
class ExperimentConfig:
    """Generic experiment configuration shared across all algorithms.

    Algorithm-specific settings (e.g., ``n_clusters``, ``max_iter``, ``tol``,
    ``n_features``, ``init_method`` for K-Means) can live in ``algorithm_params``
    or via convenience properties/helpers.
    """

    algorithm: str = "K-Means Clustering"
    mode: ExecutionMode = ExecutionMode.SEQUENTIAL
    dataset_size: int = 10_000
    n_workers: int = 4
    chunk_size: int = 2_500
    scheduling: SchedulingStrategy = SchedulingStrategy.DYNAMIC
    load_balancing: bool = True
    simulate_fault: bool = False
    repetitions: int = 1
    random_seed: int = 42
    dataset_path: str | None = None
    algorithm_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mode"] = self.mode.value
        data["scheduling"] = self.scheduling.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        payload = dict(data)
        if "mode" in payload and isinstance(payload["mode"], str):
            payload["mode"] = ExecutionMode(payload["mode"])
        if "scheduling" in payload and isinstance(payload["scheduling"], str):
            payload["scheduling"] = SchedulingStrategy(payload["scheduling"])
        return cls(**payload)


@dataclass
class WorkerStats:
    """Execution metrics collected for an individual worker."""

    worker_id: str
    tasks_completed: int = 0
    tasks_failed: int = 0
    total_task_time_sec: float = 0.0
    items_processed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkerStats:
        return cls(**data)


@dataclass
class FaultEvent:
    """Record of a simulated or real worker failure and recovery."""

    iteration: int
    worker_id: str
    chunk_index: int
    reason: str
    recovered: bool
    recovery_time_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FaultEvent:
        return cls(**data)


@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics captured during an experiment."""

    execution_time_sec: float
    compute_time_sec: float = 0.0
    communication_overhead_sec: float = 0.0
    task_creation_overhead_sec: float = 0.0
    avg_cpu_percent: float = 0.0
    peak_cpu_percent: float = 0.0
    avg_memory_mb: float = 0.0
    peak_memory_mb: float = 0.0
    n_workers: int = 1
    completed_tasks: int = 0
    failed_tasks: int = 0
    recovered_tasks: int = 0
    avg_task_time_sec: float = 0.0
    load_imbalance_ratio: float = 1.0
    worker_utilization_percent: float = 100.0
    speedup: float | None = None
    efficiency: float | None = None
    worker_stats: list[WorkerStats] = field(default_factory=list)
    fault_events: list[FaultEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["worker_stats"] = [w.to_dict() for w in self.worker_stats]
        data["fault_events"] = [f.to_dict() for f in self.fault_events]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerformanceMetrics:
        payload = dict(data)
        payload["worker_stats"] = [
            WorkerStats.from_dict(w) if isinstance(w, dict) else w
            for w in payload.get("worker_stats", [])
        ]
        payload["fault_events"] = [
            FaultEvent.from_dict(f) if isinstance(f, dict) else f
            for f in payload.get("fault_events", [])
        ]
        return cls(**payload)


@dataclass
class AlgorithmResult:
    """Base output returned by any algorithm implementation."""

    metrics: PerformanceMetrics
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class KMeansResult(AlgorithmResult):
    """Output of a K-Means clustering execution."""

    centroids: list[list[float]] = field(default_factory=list)
    inertia: float = 0.0
    n_iterations: int = 0
    converged: bool = False
    cluster_counts: list[int] = field(default_factory=list)
    labels: list[int] | None = None


@dataclass
class ProgressUpdate:
    """Real-time progress snapshot emitted via optional callbacks."""

    mode: ExecutionMode
    step: int
    total_steps: int
    progress_percent: float
    active_workers: int
    completed_tasks: int
    failed_tasks: int
    recovered_tasks: int
    cpu_percent: float
    memory_mb: float
    elapsed_sec: float
    status_message: str = ""
    worker_stats: list[WorkerStats] = field(default_factory=list)
    fault_event: FaultEvent | None = None


@dataclass
class ExperimentRecord:
    """Persisted record of a completed experiment for History & Comparison."""

    experiment_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    group_id: str | None = None
    config: ExperimentConfig = field(default_factory=ExperimentConfig)
    metrics: PerformanceMetrics = field(
        default_factory=lambda: PerformanceMetrics(execution_time_sec=0.0)
    )
    result_summary: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_flat_dict(self) -> dict[str, Any]:
        """Return a flat dictionary suitable for CSV export and tabular display."""
        return {
            "experiment_id": self.experiment_id,
            "timestamp": self.timestamp,
            "group_id": self.group_id or "",
            "algorithm": self.config.algorithm,
            "mode": self.config.mode.value,
            "dataset_size": self.config.dataset_size,
            "n_workers": self.metrics.n_workers,
            "chunk_size": self.config.chunk_size,
            "scheduling": self.config.scheduling.value,
            "load_balancing": self.config.load_balancing,
            "simulate_fault": self.config.simulate_fault,
            "random_seed": self.config.random_seed,
            "execution_time_sec": round(self.metrics.execution_time_sec, 6),
            "compute_time_sec": round(self.metrics.compute_time_sec, 6),
            "communication_overhead_sec": round(self.metrics.communication_overhead_sec, 6),
            "task_creation_overhead_sec": round(self.metrics.task_creation_overhead_sec, 6),
            "speedup": round(self.metrics.speedup, 4) if self.metrics.speedup is not None else "",
            "efficiency_percent": (
                round(self.metrics.efficiency * 100.0, 2)
                if self.metrics.efficiency is not None
                else ""
            ),
            "avg_cpu_percent": round(self.metrics.avg_cpu_percent, 2),
            "peak_cpu_percent": round(self.metrics.peak_cpu_percent, 2),
            "avg_memory_mb": round(self.metrics.avg_memory_mb, 2),
            "peak_memory_mb": round(self.metrics.peak_memory_mb, 2),
            "completed_tasks": self.metrics.completed_tasks,
            "failed_tasks": self.metrics.failed_tasks,
            "recovered_tasks": self.metrics.recovered_tasks,
            "load_imbalance_ratio": round(self.metrics.load_imbalance_ratio, 4),
            "worker_utilization_percent": round(self.metrics.worker_utilization_percent, 2),
            "n_clusters": self.config.algorithm_params.get("n_clusters", ""),
            "n_iterations": self.result_summary.get("n_iterations", ""),
            "converged": self.result_summary.get("converged", ""),
            "inertia": (
                round(float(self.result_summary["inertia"]), 4)
                if "inertia" in self.result_summary
                else ""
            ),
            "notes": self.notes,
        }
