"""Schedule, collect, and recover Monte Carlo tasks on Dask workers."""

from time import perf_counter

from src.algorithms.monte_carlo.core import simulate_batch
from src.algorithms.monte_carlo.execution import BatchSchedule, execute, make_batches
from src.models import ExecutionMode, FaultEvent, SchedulingStrategy


def _worker_batch(portfolio, seed, chunks, fail=False):
    from dask.distributed import get_worker

    address = get_worker().address
    if fail:
        raise RuntimeError(f"Simulated Monte Carlo worker failure on {address}")
    return simulate_batch(portfolio, seed, chunks, address)


def _schedule(stack, portfolio, config, workers):
    from dask.distributed import Client, LocalCluster, as_completed

    address = config.algorithm_params.get("scheduler_address")
    if not address:
        address = stack.enter_context(LocalCluster(
            n_workers=workers, threads_per_worker=1, dashboard_address=None,
        ))
    client = stack.enter_context(Client(address))
    client.wait_for_workers(workers, timeout=30)
    addresses = sorted(client.scheduler_info()["workers"])[:workers]
    assignments = make_batches(config, workers)
    static = config.scheduling == SchedulingStrategy.STATIC
    jobs = {}
    stack.callback(lambda: client.cancel(list(jobs)))

    started = perf_counter()
    for index, chunks in enumerate(assignments):
        worker = addresses[index % workers]
        fail = config.simulate_fault and index == 0
        future = client.submit(
            _worker_batch, portfolio, config.random_seed, chunks, fail,
            pure=False, retries=0 if fail else 1,
            workers=[worker] if static or fail else addresses,
            allow_other_workers=static and not fail,
        )
        jobs[future] = (chunks, worker if static or fail else "unidentified Dask worker")

    def collect():
        for future in as_completed(list(jobs)):
            chunks, worker = jobs.pop(future)
            transfer_started = perf_counter()
            try:
                result = future.result()
                schedule.transfer_times.append(perf_counter() - transfer_started)
            except Exception as exc:
                retry_started = perf_counter()
                retry = client.submit(
                    _worker_batch, portfolio, config.random_seed, chunks,
                    pure=False, retries=1,
                )
                try:
                    result = retry.result()
                finally:
                    retry.release()
                schedule.faults.append(FaultEvent(
                    iteration=1, worker_id=worker, chunk_index=chunks[0][0],
                    reason=str(exc), recovered=True, recovery_time_sec=perf_counter() - retry_started,
                ))
            finally:
                future.release()
            yield result

    schedule = BatchSchedule(collect(), creation_time=perf_counter() - started)
    return schedule


def run_monte_carlo_distributed(portfolio, config, progress_callback=None, cancel_event=None):
    return execute(portfolio, config, ExecutionMode.DISTRIBUTED, _schedule,
                   progress_callback, cancel_event)
