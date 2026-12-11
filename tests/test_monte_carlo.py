import numpy as np
import pytest

from src.algorithms.monte_carlo import MonteCarloAlgorithm, Portfolio
from src.algorithms.monte_carlo.core import summarize_losses
from src.models import ExecutionMode, ExperimentConfig, SchedulingStrategy


def test_risk_uses_the_whole_loss_sample():
    summary = summarize_losses(
        np.array([-10.0, 0.0, 10.0, 20.0]), Portfolio(initial_value=100, confidence=0.75),
    )
    assert summary == {
        "simulation_count": 4,
        "average_portfolio_return": -0.05,
        "loss_probability": 0.5,
        "worst_portfolio_value": 80,
        "var_confidence": 0.75,
        "value_at_risk": 12.5,
    }


def test_modes_produce_same_risk_and_recover_failed_dask_task():
    pytest.importorskip("dask.distributed")
    config = ExperimentConfig(
        dataset_size=1_003, chunk_size=200, n_workers=2,
        scheduling=SchedulingStrategy.STATIC, simulate_fault=True,
    )
    records = MonteCarloAlgorithm().benchmark_all_modes(config)
    assert [record.config.mode for record in records] == list(ExecutionMode)
    assert all(record.result_summary == records[0].result_summary for record in records)
    assert records[-1].result_summary["simulation_count"] == 1_003
    assert records[-1].metrics.completed_tasks == 6
    assert records[-1].metrics.recovered_tasks == 1
