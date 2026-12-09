"""Unit tests for manual NumPy K-Means primitives and optional scikit-learn validation."""

from __future__ import annotations

import numpy as np
import pytest

from src.algorithms.kmeans.core import (
    combine_partials,
    compute_chunk_partial,
    compute_squared_distances,
    initialize_centroids,
    max_centroid_shift,
    validate_with_sklearn,
)
from src.algorithms.kmeans.sequential import run_kmeans_sequential
from src.models import ExecutionMode, ExperimentConfig


def test_initialize_centroids_kmeans_plus_plus_and_random(sample_dataset: np.ndarray) -> None:
    c1 = initialize_centroids(sample_dataset, n_clusters=4, method="kmeans++", random_seed=7)
    c2 = initialize_centroids(sample_dataset, n_clusters=4, method="kmeans++", random_seed=7)
    assert c1.shape == (4, sample_dataset.shape[1])
    np.testing.assert_array_equal(c1, c2)

    cr = initialize_centroids(sample_dataset, n_clusters=4, method="random", random_seed=7)
    assert cr.shape == (4, sample_dataset.shape[1])

    with pytest.raises(ValueError):
        initialize_centroids(sample_dataset, n_clusters=0)
    with pytest.raises(ValueError):
        initialize_centroids(sample_dataset, n_clusters=len(sample_dataset) + 1)
    with pytest.raises(ValueError):
        initialize_centroids(sample_dataset, n_clusters=4, method="unknown")


def test_compute_squared_distances_exact() -> None:
    pts = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]], dtype=np.float64)
    centroids = np.array([[0.0, 0.0], [3.0, 0.0]], dtype=np.float64)

    dists = compute_squared_distances(pts, centroids)
    expected = np.array([[0.0, 9.0], [25.0, 16.0], [2.0, 5.0]], dtype=np.float64)
    np.testing.assert_allclose(dists, expected, atol=1e-12)


def test_compute_chunk_partial_and_combine_partials() -> None:
    data = np.array(
        [
            [0.0, 0.0],
            [0.0, 2.0],
            [10.0, 10.0],
            [10.0, 12.0],
        ],
        dtype=np.float64,
    )
    centroids = np.array([[0.0, 1.0], [10.0, 11.0], [50.0, 50.0]], dtype=np.float64)

    p1 = compute_chunk_partial(data[:2], centroids, return_labels=True)
    p2 = compute_chunk_partial(data[2:], centroids, return_labels=True)

    new_centroids, counts, inertia = combine_partials(
        [(p1[0], p1[1], p1[2]), (p2[0], p2[1], p2[2])],
        centroids,
    )

    assert counts.tolist() == [2, 2, 0]
    np.testing.assert_allclose(new_centroids[0], [0.0, 1.0])
    np.testing.assert_allclose(new_centroids[1], [10.0, 11.0])
    # Empty cluster retains previous centroid
    np.testing.assert_allclose(new_centroids[2], [50.0, 50.0])
    np.testing.assert_allclose(inertia, 4.0)
    assert max_centroid_shift(centroids, new_centroids) == pytest.approx(0.0)


def test_manual_kmeans_validated_against_sklearn(sample_dataset: np.ndarray) -> None:
    """Validate our manual K-Means results using scikit-learn (validation only)."""
    pytest.importorskip("sklearn")

    cfg = ExperimentConfig(
        mode=ExecutionMode.SEQUENTIAL,
        dataset_size=len(sample_dataset),
        random_seed=42,
        algorithm_params={"n_clusters": 4, "max_iter": 100, "tol": 1e-5},
    )
    manual_res = run_kmeans_sequential(sample_dataset, cfg)
    validation = validate_with_sklearn(
        sample_dataset,
        manual_inertia=manual_res.inertia,
        n_clusters=4,
        max_iter=100,
        tol=1e-5,
        random_seed=42,
        relative_tolerance=0.05,
    )

    assert validation["is_valid"] is True
    assert validation["relative_diff"] <= 0.05
