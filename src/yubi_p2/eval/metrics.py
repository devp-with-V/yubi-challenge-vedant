"""Pure evaluation metrics; callers must pass held-out rows only."""

import numpy as np
import pandas as pd

from yubi_p2.pricing.cashflows import price_from_spread


def coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of targets included in closed prediction intervals."""
    return float(np.mean((np.asarray(lower) <= y) & (y <= np.asarray(upper))))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean non-negative interval width."""
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def interval_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, coverage_level: float) -> float:
    """Proper interval score; lower is better at the requested coverage."""
    alpha = 1.0 - coverage_level
    y, lower, upper = map(np.asarray, (y, lower, upper))
    return float(np.mean((upper - lower) + 2 / alpha * np.maximum(lower - y, 0) + 2 / alpha * np.maximum(y - upper, 0)))


def pinball_loss(y: np.ndarray, prediction: np.ndarray, quantile: float) -> float:
    """Mean quantile (pinball) loss."""
    error = np.asarray(y) - np.asarray(prediction)
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def error_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Return MAE and RMSE."""
    error = np.asarray(prediction) - np.asarray(y)
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def price_bounds(frame: pd.DataFrame, spread_lower: np.ndarray, spread_upper: np.ndarray, curve: dict) -> tuple[np.ndarray, np.ndarray]:
    """Map spread bounds to price bounds, reversing endpoints by monotonicity."""
    lower_price = np.array([price_from_spread(r.coupon, r.maturity_years, s, curve) for r, s in zip(frame.itertuples(), spread_upper)])
    upper_price = np.array([price_from_spread(r.coupon, r.maturity_years, s, curve) for r, s in zip(frame.itertuples(), spread_lower)])
    return lower_price, upper_price


def breakdown(frame: pd.DataFrame, y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute coverage by predefined liquidity, rating, and maturity groups."""
    local = frame.copy()
    local["liquidity_bucket"] = pd.qcut(local.liquidity_score, 3, duplicates="drop", labels=["low", "medium", "high"])
    local["maturity_bucket"] = pd.cut(local.maturity_years, [0, 3, 7, np.inf], labels=["short", "medium", "long"])
    result: dict[str, dict[str, float]] = {}
    for column in ("liquidity_bucket", "rating", "maturity_bucket"):
        result[column] = {}
        for group, indices in local.groupby(column, observed=True).groups.items():
            idx = np.asarray(list(indices))
            result[column][str(group)] = coverage(np.asarray(y)[idx], np.asarray(lower)[idx], np.asarray(upper)[idx])
    return result
