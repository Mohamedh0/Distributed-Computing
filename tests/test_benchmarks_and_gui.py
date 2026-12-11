"""Headless-safe tests for GUI algorithm registry and unified benchmark suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.run_benchmarks import PROFILES, run_benchmark_suite
from src.algorithms.base import BaseAlgorithm
from src.gui.registry import ALGORITHM_REGISTRY, get_algorithm_instance


def test_algorithm_registry_contains_all_three_problems() -> None:
    assert set(ALGORITHM_REGISTRY.keys()) == {"kmeans", "graph", "monte_carlo"}

    for key, spec in ALGORITHM_REGISTRY.items():
        instance = get_algorithm_instance(key)
        assert isinstance(instance, BaseAlgorithm)
        assert spec.name
        assert spec.description
        assert len(spec.operations) >= 3
        assert spec.default_dataset_size > 0
        assert spec.default_chunk_size > 0

    with pytest.raises(KeyError):
        get_algorithm_instance("unknown_algorithm")


def test_benchmark_profiles_defined() -> None:
    assert "quick" in PROFILES
    assert "full" in PROFILES
    assert PROFILES["full"]["kmeans_sizes"] == [10_000, 100_000, 1_000_000]
    assert PROFILES["full"]["monte_carlo_sizes"] == [100_000, 1_000_000, 10_000_000]


def test_run_benchmark_suite_quick_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "bench.db"
    out_dir = tmp_path / "reports"

    records = run_benchmark_suite(
        profile="quick",
        db_path=db_path,
        output_dir=out_dir,
        include_fault_demo=True,
    )

    assert len(records) > 0
    assert db_path.exists()
    assert (out_dir / "experiments.csv").exists()
    assert (out_dir / "performance_report.pdf").exists()
    assert (out_dir / "benchmark_summary.md").exists()
    assert (out_dir / "charts" / "execution_time.png").exists()
    assert (out_dir / "charts" / "speedup.png").exists()
    assert (out_dir / "charts" / "efficiency.png").exists()
