"""Dataset generation and loading utilities."""

from src.data.dataset import (
    generate_synthetic_dataset,
    load_dataset,
    split_into_chunks,
)

__all__ = [
    "generate_synthetic_dataset",
    "load_dataset",
    "split_into_chunks",
]
