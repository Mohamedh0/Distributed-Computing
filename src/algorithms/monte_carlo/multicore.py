"""Distribute Monte Carlo chunks across Python worker processes."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

from src.algorithms.monte_carlo.core import simulate_batch
from src.algorithms.monte_carlo.execution import BatchSchedule, execute, make_batches
from src.models import ExecutionMode, SchedulingStrategy


def _schedule(stack, portfolio, config, workers):
    assignments = make_batches(config, workers)
    if config.scheduling == SchedulingStrategy.STATIC:
        pools = [
            stack.enter_context(ProcessPoolExecutor(max_workers=1)) for _ in assignments
        ]
    else:
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers))
        pools = [pool] * len(assignments)

    started = perf_counter()
    futures = {
        pool.submit(simulate_batch, portfolio, config.random_seed, chunks)
        for pool, chunks in zip(pools, assignments, strict=True)
    }

    def collect():
        for future in as_completed(futures):
            futures.remove(future)
            yield future.result()

    def cancel_pending():
        for future in futures:
            future.cancel()

    stack.callback(cancel_pending)
    return BatchSchedule(collect(), creation_time=perf_counter() - started)


def run_monte_carlo_multicore(portfolio, config, progress_callback=None, cancel_event=None):
    return execute(portfolio, config, ExecutionMode.MULTICORE, _schedule,
                   progress_callback, cancel_event)
