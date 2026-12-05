"""Deterministic continuously-compounded Nelson--Siegel zero curve."""

from collections.abc import Mapping
import math


def nelson_siegel_zero_rate(years: float, params: Mapping[str, float]) -> float:
    """Return annual zero rate for a positive maturity using Nelson--Siegel."""
    if not math.isfinite(years) or years <= 0:
        raise ValueError("years must be positive and finite")
    tau = float(params["tau"])
    if tau <= 0:
        raise ValueError("tau must be positive")
    x = years / tau
    loading = -math.expm1(-x) / x
    return float(params["beta0"]) + float(params["beta1"]) * loading + float(params["beta2"]) * (loading - math.exp(-x))
