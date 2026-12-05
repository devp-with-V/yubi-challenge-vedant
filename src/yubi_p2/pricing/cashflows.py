"""Plain-vanilla fixed-coupon bond pricing."""

from collections.abc import Mapping
import math

from yubi_p2.pricing.curve import nelson_siegel_zero_rate


def price_from_spread(
    coupon_rate: float,
    maturity_years: float,
    spread_bps: float,
    curve: Mapping[str, float],
    face_value: float = 100.0,
    frequency: int = 2,
) -> float:
    """Price a bond with continuously discounted curve-plus-spread cashflows."""
    if maturity_years <= 0 or not math.isfinite(maturity_years):
        raise ValueError("maturity_years must be positive and finite")
    if coupon_rate < 0 or not math.isfinite(coupon_rate):
        raise ValueError("coupon_rate must be finite and non-negative")
    if frequency < 1:
        raise ValueError("frequency must be positive")
    periods = max(1, math.ceil(maturity_years * frequency))
    price = 0.0
    for period in range(1, periods + 1):
        time = min(period / frequency, maturity_years)
        cash = face_value * coupon_rate / frequency
        if period == periods:
            cash += face_value
        rate = nelson_siegel_zero_rate(time, curve) + spread_bps / 10_000.0
        price += cash * math.exp(-rate * time)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("computed price must be positive and finite")
    return price
