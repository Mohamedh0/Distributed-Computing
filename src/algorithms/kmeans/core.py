"""Manual K-Means clustering primitives implemented purely with NumPy.

Important: Per project specification, the core K-Means algorithm is implemented
manually without scikit-learn. ``validate_with_sklearn`` is provided strictly as
an optional validation utility.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def initialize_centroids(
    data: np.ndarray,
    n_clusters: int,
    method: str = "kmeans++",
    random_seed: int = 42,
) -> np.ndarray:
    """Initialize ``n_clusters`` centroids deterministically from ``data``.

    Args:
        data: 2D array of shape ``(n_samples, n_features)``.
        n_clusters: Number of clusters ``K``.
        method: ``"kmeans++"`` (default) or ``"random"``.
        random_seed: Seed for deterministic initialization across all modes.

    Returns:
        Centroids array of shape ``(n_clusters, n_features)``.
    """
    n_samples = data.shape[0]
    if n_clusters <= 0:
        raise ValueError("n_clusters must be positive.")
    if n_clusters > n_samples:
        raise ValueError(
            f"n_clusters ({n_clusters}) cannot exceed number of samples ({n_samples})."
        )

    rng = np.random.default_rng(random_seed)

    if method == "random":
        indices = rng.choice(n_samples, size=n_clusters, replace=False)
        return np.array(data[indices], dtype=np.float64, copy=True)

    if method != "kmeans++":
        raise ValueError(f"Unknown initialization method: '{method}'. Use 'kmeans++' or 'random'.")

    # Manual K-Means++ initialization
    n_features = data.shape[1]
    centroids = np.empty((n_clusters, n_features), dtype=np.float64)

    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = data[first_idx]

    # Maintain minimum squared distance from each point to the nearest chosen centroid
    diff = data - centroids[0]
    min_sq_dists = np.einsum("ij,ij->i", diff, diff)

    for k in range(1, n_clusters):
        total_dist = float(np.sum(min_sq_dists))
        if total_dist <= 0.0:
            next_idx = int(rng.integers(0, n_samples))
        else:
            probs = min_sq_dists / total_dist
            next_idx = int(rng.choice(n_samples, p=probs))
        centroids[k] = data[next_idx]

        if k < n_clusters - 1:
            diff_new = data - centroids[k]
            new_sq_dists = np.einsum("ij,ij->i", diff_new, diff_new)
            min_sq_dists = np.minimum(min_sq_dists, new_sq_dists)

    return centroids


def compute_squared_distances(data: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Compute pairwise squared Euclidean distances between ``data`` and ``centroids``.

    Uses ``||x - c||^2 = ||x||^2 + ||c||^2 - 2 * x @ c.T`` for high speed and
    low memory footprint on large datasets (up to 1,000,000+ points).
    """
    data_sq = np.einsum("ij,ij->i", data, data)[:, np.newaxis]
    cent_sq = np.einsum("ij,ij->i", centroids, centroids)[np.newaxis, :]
    sq_dists = data_sq + cent_sq - 2.0 * (data @ centroids.T)
    np.maximum(sq_dists, 0.0, out=sq_dists)
    return sq_dists


def compute_chunk_partial(
    chunk: np.ndarray,
    centroids: np.ndarray,
    return_labels: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
    """Assign each point in ``chunk`` to its nearest centroid and compute partial sums.

    Returns:
        ``(partial_sums, partial_counts, partial_inertia, labels_or_none)``
    """
    n_clusters, n_features = centroids.shape
    sq_dists = compute_squared_distances(chunk, centroids)
    labels = np.argmin(sq_dists, axis=1)
    min_sq_dists = sq_dists[np.arange(chunk.shape[0]), labels]
    partial_inertia = float(np.sum(min_sq_dists))

    partial_counts = np.bincount(labels, minlength=n_clusters).astype(np.int64)
    partial_sums = np.zeros((n_clusters, n_features), dtype=np.float64)
    np.add.at(partial_sums, labels, chunk)

    return (
        partial_sums,
        partial_counts,
        partial_inertia,
        labels if return_labels else None,
    )


def combine_partials(
    partials: list[tuple[np.ndarray, np.ndarray, float]],
    old_centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Combine partial sums, counts, and inertia from chunks to update centroids."""
    n_clusters, n_features = old_centroids.shape
    total_sums = np.zeros((n_clusters, n_features), dtype=np.float64)
    total_counts = np.zeros(n_clusters, dtype=np.int64)
    total_inertia = 0.0

    for p_sums, p_counts, p_inertia in partials:
        total_sums += p_sums
        total_counts += p_counts
        total_inertia += p_inertia

    new_centroids = old_centroids.copy()
    non_empty = total_counts > 0
    new_centroids[non_empty] = total_sums[non_empty] / total_counts[non_empty, np.newaxis]

    return new_centroids, total_counts, total_inertia


def max_centroid_shift(old_centroids: np.ndarray, new_centroids: np.ndarray) -> float:
    """Return the maximum Euclidean distance moved by any centroid."""
    shifts = np.linalg.norm(new_centroids - old_centroids, axis=1)
    return float(np.max(shifts))


def validate_with_sklearn(
    data: np.ndarray,
    manual_inertia: float,
    n_clusters: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    random_seed: int = 42,
    relative_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Validate manual K-Means results against scikit-learn's KMeans.

    Per project requirements, scikit-learn is strictly used here for result
    validation only and is never used in the main clustering engine.
    """
    try:
        from sklearn.cluster import KMeans as SklearnKMeans
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for validation. Install with: pip install -e '.[validation]'"
        ) from exc

    sk_model = SklearnKMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=1,
        max_iter=max_iter,
        tol=tol,
        random_state=random_seed,
    )
    sk_model.fit(data)
    sk_inertia = float(sk_model.inertia_)

    denom = max(abs(sk_inertia), 1e-12)
    rel_diff = abs(manual_inertia - sk_inertia) / denom
    return {
        "manual_inertia": float(manual_inertia),
        "sklearn_inertia": sk_inertia,
        "relative_diff": float(rel_diff),
        "is_valid": bool(rel_diff <= relative_tolerance),
        "sklearn_iterations": int(sk_model.n_iter_),
    }
