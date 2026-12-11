"""Independent one-period portfolio simulations and empirical risk statistics."""

from dataclasses import dataclass
from os import getpid
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Portfolio:
    initial_value: float = 100_000.0
    weights: tuple[float, ...] = (0.5, 0.3, 0.2)
    mean_returns: tuple[float, ...] = (0.07, 0.04, 0.02)
    volatility: tuple[float, ...] = (0.18, 0.10, 0.05)
    confidence: float = 0.95

    def __post_init__(self) -> None:
        weights, means, volatility = (
            np.asarray(values, dtype=float)
            for values in (self.weights, self.mean_returns, self.volatility)
        )
        if any(values.ndim != 1 or not np.isfinite(values).all()
               for values in (weights, means, volatility)):
            raise ValueError("Asset parameters must be finite vectors.")
        if not (len(weights) == len(means) == len(volatility) > 0):
            raise ValueError("Asset parameter vectors must have the same nonzero length.")
        if (weights < 0).any() or not np.isclose(weights.sum(), 1.0):
            raise ValueError("Portfolio weights must be nonnegative and sum to one.")
        if (volatility < 0).any():
            raise ValueError("Volatility must be nonnegative.")
        if not np.isfinite(self.initial_value) or self.initial_value <= 0:
            raise ValueError("Initial portfolio value must be finite and positive.")
        if not 0 < self.confidence < 1:
            raise ValueError("VaR confidence must be between zero and one.")


def simulate_batch(
    portfolio: Portfolio,
    seed: int,
    chunks: list[tuple[int, int, int]],
    worker_id: str | None = None,
) -> list[tuple[int, np.ndarray, str, float]]:
    """Return one loss per scenario and timings per chunk."""
    worker_id = worker_id or str(getpid())
    results = []
    for index, offset, count in chunks:
        start = perf_counter()
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        returns = rng.normal(portfolio.mean_returns, portfolio.volatility,
                             size=(count, len(portfolio.weights)))
        # A long-only asset can lose its full value in one period.
        np.maximum(returns, -1.0, out=returns)
        portfolio_returns = np.einsum("ij,j->i", returns, portfolio.weights)
        losses = -portfolio.initial_value * portfolio_returns
        results.append((offset, losses, worker_id, perf_counter() - start))
    return results


def summarize_losses(losses: np.ndarray, portfolio: Portfolio) -> dict[str, int | float]:
    """Calculate risk from signed monetary losses, reordering the array for VaR."""
    return {
        "simulation_count": len(losses),
        "average_portfolio_return": float(-losses.mean() / portfolio.initial_value),
        "loss_probability": float(np.count_nonzero(losses > 0) / len(losses)),
        "worst_portfolio_value": float(portfolio.initial_value - losses.max()),
        "var_confidence": portfolio.confidence,
        "value_at_risk": float(np.quantile(losses, portfolio.confidence, overwrite_input=True)),
    }
