"""Desktop Graphical User Interface package (Tkinter + Matplotlib)."""

from src.gui.registry import ALGORITHM_REGISTRY, AlgorithmSpec, get_algorithm_instance

__all__ = [
    "ALGORITHM_REGISTRY",
    "AlgorithmSpec",
    "get_algorithm_instance",
]
