"""Synthetic dataset generation, CSV/NPY loading, and chunk partitioning."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def generate_synthetic_dataset(
    n_samples: int = 10_000,
    n_features: int = 4,
    n_clusters: int = 5,
    cluster_std: float = 1.2,
    center_box: tuple[float, float] = (-20.0, 20.0),
    random_seed: int = 42,
) -> np.ndarray:
    """Generate a synthetic clustered numerical dataset using pure NumPy.

    Supports large-scale experiments (e.g. 10,000, 100,000, 1,000,000 points)
    with deterministic reproducibility given ``random_seed``.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if n_features <= 0:
        raise ValueError("n_features must be positive.")
    if n_clusters <= 0:
        raise ValueError("n_clusters must be positive.")

    rng = np.random.default_rng(random_seed)
    centers = rng.uniform(center_box[0], center_box[1], size=(n_clusters, n_features))

    # Distribute samples evenly across clusters
    base_count = n_samples // n_clusters
    remainder = n_samples % n_clusters
    counts = [base_count + (1 if i < remainder else 0) for i in range(n_clusters)]

    blocks: list[np.ndarray] = []
    for center, count in zip(centers, counts, strict=True):
        if count > 0:
            points = rng.normal(loc=center, scale=cluster_std, size=(count, n_features))
            blocks.append(points)

    data = np.vstack(blocks).astype(np.float64, copy=False)
    # Shuffle rows so chunks contain mixed clusters
    perm = rng.permutation(n_samples)
    return np.ascontiguousarray(data[perm])


def load_dataset(path: str | Path) -> np.ndarray:
    """Load a numerical 2D dataset from a ``.csv`` or ``.npy`` file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(file_path)
    elif suffix == ".csv":
        arr = _load_csv_numeric(file_path)
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .csv or .npy.")

    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Dataset must be a non-empty 2D numerical array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dataset contains NaN or infinite values.")

    return np.ascontiguousarray(arr)


def _load_csv_numeric(file_path: Path) -> np.ndarray:
    """Load a CSV file, automatically skipping a text header row if present."""
    with file_path.open("r", encoding="utf-8") as f:
        first_line = ""
        for line in f:
            stripped = line.strip()
            if stripped:
                first_line = stripped
                break

    if not first_line:
        raise ValueError("CSV dataset file is empty.")

    skip_header = 0
    for token in first_line.split(","):
        try:
            float(token.strip())
        except ValueError:
            skip_header = 1
            break

    data = np.loadtxt(file_path, delimiter=",", skiprows=skip_header, dtype=np.float64)
    return data


def split_into_chunks(
    data: np.ndarray,
    chunk_size: int,
    load_balancing: bool = True,
    n_workers: int = 1,
) -> list[np.ndarray]:
    """Partition ``data`` into chunks for parallel or distributed execution.

    When ``load_balancing`` is enabled, chunk sizes are balanced so the final
    chunk is not an extreme straggler or tiny remainder, and at least
    ``n_workers`` chunks are created whenever possible.
    """
    n_samples = data.shape[0]
    if n_samples == 0:
        raise ValueError("Cannot split an empty dataset.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if not load_balancing:
        return [data[i : i + chunk_size] for i in range(0, n_samples, chunk_size)]

    # Balanced partitioning: choose number of chunks near ceil(n_samples / chunk_size),
    # ensuring at least n_workers chunks when n_samples >= n_workers.
    n_chunks = max(1, int(np.ceil(n_samples / chunk_size)))
    if n_workers > 1 and n_samples >= n_workers:
        n_chunks = max(n_chunks, n_workers)
    n_chunks = min(n_chunks, n_samples)

    return [np.ascontiguousarray(c) for c in np.array_split(data, n_chunks) if len(c) > 0]
