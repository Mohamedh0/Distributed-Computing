"""GUI-agnostic registry of all computational algorithms for UI & benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.algorithms.base import BaseAlgorithm
from src.algorithms.graph import GraphAlgorithm
from src.algorithms.kmeans import KMeansAlgorithm
from src.algorithms.monte_carlo import MonteCarloAlgorithm


@dataclass(frozen=True)
class AlgorithmSpec:
    """Metadata describing a selectable algorithm in the desktop application."""

    key: str
    name: str
    short_title: str
    description: str
    operations: tuple[str, ...]
    default_dataset_size: int
    default_chunk_size: int
    default_params: dict[str, Any]
    algorithm_cls: type[BaseAlgorithm]


ALGORITHM_REGISTRY: dict[str, AlgorithmSpec] = {
    "kmeans": AlgorithmSpec(
        key="kmeans",
        name="K-Means Clustering",
        short_title="Problem 1: Large-Scale K-Means Clustering",
        description=(
            "Manual NumPy K-Means clustering capable of partitioning large numerical "
            "datasets (10K–1M+ points) into K clusters via Sequential, Multi-Core "
            "(multiprocessing), and Dask Distributed partial-sum aggregation."
        ),
        operations=(
            "Synthetic Gaussian blob generation or CSV/NPY dataset upload",
            "K-Means++ or random centroid initialization",
            "Vectorized distance calculation & nearest-cluster assignment",
            "Parallel/Distributed partial sums & centroid convergence",
        ),
        default_dataset_size=10_000,
        default_chunk_size=2_500,
        default_params={
            "n_clusters": 5,
            "n_features": 4,
            "max_iter": 50,
            "tol": 1e-4,
            "init_method": "kmeans++",
        },
        algorithm_cls=KMeansAlgorithm,
    ),
    "graph": AlgorithmSpec(
        key="graph",
        name="Graph Processing",
        short_title="Problem 2: Large-Scale Graph Processing",
        description=(
            "Parallel and distributed network analysis engine supporting Breadth-First "
            "Search (BFS), Shortest Path, PageRank, and Degree Centrality on synthetic "
            "or CSV edge-list graphs."
        ),
        operations=(
            "Breadth-First Search (BFS) traversal & distances",
            "Unweighted Shortest-Path computation",
            "Iterative PageRank authority ranking",
            "Degree Centrality calculation",
        ),
        default_dataset_size=500,
        default_chunk_size=100,
        default_params={
            "operation": "page_rank",
            "n_nodes": 500,
            "n_edges": 1_500,
        },
        algorithm_cls=GraphAlgorithm,
    ),
    "monte_carlo": AlgorithmSpec(
        key="monte_carlo",
        name="Monte Carlo Simulation",
        short_title="Problem 3: Large-Scale Monte Carlo Simulation",
        description=(
            "High-throughput financial portfolio risk simulation engine executing "
            "100K–10M+ independent market scenarios to estimate average return, "
            "loss probability, Value at Risk (VaR), and worst-case outcomes."
        ),
        operations=(
            "Independent random market scenario generation",
            "Portfolio value & return simulation",
            "Probability of financial loss estimation",
            "Value at Risk (VaR) & worst-case loss statistics",
        ),
        default_dataset_size=100_000,
        default_chunk_size=25_000,
        default_params={
            "initial_value": 100_000.0,
            "confidence": 0.95,
            "weights": (0.5, 0.3, 0.2),
            "mean_returns": (0.07, 0.04, 0.02),
            "volatility": (0.18, 0.10, 0.05),
        },
        algorithm_cls=MonteCarloAlgorithm,
    ),
}


def get_algorithm_instance(key: str) -> BaseAlgorithm:
    """Instantiate the registered algorithm corresponding to ``key``."""
    if key not in ALGORITHM_REGISTRY:
        raise KeyError(f"Unknown algorithm key '{key}'. Expected one of {list(ALGORITHM_REGISTRY)}.")
    return ALGORITHM_REGISTRY[key].algorithm_cls()
