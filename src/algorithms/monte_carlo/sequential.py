"""Run the Monte Carlo chunks in one process."""

from src.algorithms.monte_carlo.core import simulate_batch
from src.algorithms.monte_carlo.execution import BatchSchedule, execute, iter_chunks
from src.models import ExecutionMode


def _schedule(_stack, portfolio, config, _workers):
    return BatchSchedule(
        simulate_batch(portfolio, config.random_seed, [chunk]) for chunk in iter_chunks(config)
    )


def run_monte_carlo_sequential(portfolio, config, progress_callback=None, cancel_event=None):
    return execute(portfolio, config, ExecutionMode.SEQUENTIAL, _schedule,
                   progress_callback, cancel_event)
