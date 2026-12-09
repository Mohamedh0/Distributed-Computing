"""Tests for synthetic dataset generation, file loading, and chunk splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import (
    generate_synthetic_dataset,
    load_dataset,
    split_into_chunks,
)


def test_generate_synthetic_dataset_shape_and_reproducibility() -> None:
    d1 = generate_synthetic_dataset(n_samples=500, n_features=5, n_clusters=4, random_seed=123)
    d2 = generate_synthetic_dataset(n_samples=500, n_features=5, n_clusters=4, random_seed=123)
    d3 = generate_synthetic_dataset(n_samples=500, n_features=5, n_clusters=4, random_seed=999)

    assert d1.shape == (500, 5)
    assert d1.dtype == np.float64
    np.testing.assert_array_equal(d1, d2)
    assert not np.array_equal(d1, d3)


def test_generate_synthetic_dataset_invalid_args() -> None:
    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_samples=0)
    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_features=-1)
    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_clusters=0)


def test_load_dataset_csv_with_and_without_header(tmp_path: Path) -> None:
    csv_with_header = tmp_path / "with_header.csv"
    csv_with_header.write_text("x,y,z\n1.0,2.0,3.0\n4.0,5.0,6.0\n", encoding="utf-8")

    arr = load_dataset(csv_with_header)
    assert arr.shape == (2, 3)
    np.testing.assert_allclose(arr, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    csv_no_header = tmp_path / "no_header.csv"
    csv_no_header.write_text("10.5,20.5\n30.5,40.5\n", encoding="utf-8")
    arr2 = load_dataset(csv_no_header)
    assert arr2.shape == (2, 2)
    np.testing.assert_allclose(arr2, [[10.5, 20.5], [30.5, 40.5]])


def test_load_dataset_npy_and_errors(tmp_path: Path) -> None:
    expected = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    npy_path = tmp_path / "points.npy"
    np.save(npy_path, expected)

    loaded = load_dataset(npy_path)
    np.testing.assert_array_equal(loaded, expected)

    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")

    bad_ext = tmp_path / "points.txt"
    bad_ext.write_text("1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(bad_ext)


def test_split_into_chunks_balanced_vs_unbalanced() -> None:
    data = np.arange(105 * 2, dtype=np.float64).reshape(105, 2)

    unbalanced = split_into_chunks(data, chunk_size=50, load_balancing=False, n_workers=4)
    assert [len(c) for c in unbalanced] == [50, 50, 5]

    balanced = split_into_chunks(data, chunk_size=50, load_balancing=True, n_workers=4)
    assert len(balanced) >= 4
    assert sum(len(c) for c in balanced) == 105
    assert max(len(c) for c in balanced) - min(len(c) for c in balanced) <= 1
