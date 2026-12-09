"""Real-time CPU and RAM monitoring using psutil."""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time

import psutil


@dataclass(frozen=True)
class SystemInfo:
    """Static hardware specification of the host machine."""

    physical_cores: int
    logical_cores: int
    total_memory_gb: float
    available_memory_gb: float


def get_system_info() -> SystemInfo:
    """Return host CPU core count and memory information."""
    mem = psutil.virtual_memory()
    return SystemInfo(
        physical_cores=psutil.cpu_count(logical=False) or 1,
        logical_cores=psutil.cpu_count(logical=True) or 1,
        total_memory_gb=round(mem.total / (1024**3), 2),
        available_memory_gb=round(mem.available / (1024**3), 2),
    )


class SystemMonitor:
    """Background daemon sampler that records CPU (%) and RSS memory (MB).

    Includes child processes (e.g. multiprocessing / Dask workers) in the
    memory measurement so Multi-Core and Distributed memory comparisons are
    accurate.
    """

    def __init__(self, sample_interval_sec: float = 0.1) -> None:
        self.sample_interval_sec = max(0.02, sample_interval_sec)
        self._process = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu_samples: list[float] = []
        self._mem_samples_mb: list[float] = []
        self._lock = threading.Lock()

    def _sample_once(self) -> tuple[float, float]:
        cpu = float(psutil.cpu_percent(interval=None))
        rss_bytes = 0
        try:
            rss_bytes += self._process.memory_info().rss
            for child in self._process.children(recursive=True):
                try:
                    rss_bytes += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        mem_mb = rss_bytes / (1024.0 * 1024.0)
        return cpu, mem_mb

    def _run(self) -> None:
        # Prime psutil.cpu_percent so the first recorded reading is meaningful
        psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            cpu, mem_mb = self._sample_once()
            with self._lock:
                self._cpu_samples.append(cpu)
                self._mem_samples_mb.append(mem_mb)
            self._stop_event.wait(self.sample_interval_sec)

    def start(self) -> None:
        """Start background sampling."""
        self._stop_event.clear()
        with self._lock:
            self._cpu_samples.clear()
            self._mem_samples_mb.clear()
        # Capture an initial baseline sample immediately so very fast runs still have data
        cpu, mem_mb = self._sample_once()
        with self._lock:
            self._cpu_samples.append(cpu)
            self._mem_samples_mb.append(mem_mb)

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        """Stop sampling and return aggregated CPU and memory statistics."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

        # Take one final sample
        cpu, mem_mb = self._sample_once()
        with self._lock:
            self._cpu_samples.append(cpu)
            self._mem_samples_mb.append(mem_mb)
            cpu_list = list(self._cpu_samples)
            mem_list = list(self._mem_samples_mb)

        return {
            "avg_cpu_percent": sum(cpu_list) / len(cpu_list) if cpu_list else 0.0,
            "peak_cpu_percent": max(cpu_list) if cpu_list else 0.0,
            "avg_memory_mb": sum(mem_list) / len(mem_list) if mem_list else 0.0,
            "peak_memory_mb": max(mem_list) if mem_list else 0.0,
        }

    def current_snapshot(self) -> tuple[float, float]:
        """Return the latest ``(cpu_percent, memory_mb)`` reading."""
        with self._lock:
            if self._cpu_samples and self._mem_samples_mb:
                return self._cpu_samples[-1], self._mem_samples_mb[-1]
        return self._sample_once()

    def __enter__(self) -> SystemMonitor:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
