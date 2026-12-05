"""Plain-vanilla fixed-coupon bond pricing."""

from collections.abc import Mapping
import math

from yubi_p2.pricing.curve import nelson_siegel_zero_rate


def cashflow_schedule(
    coupon_rate: float,
    maturity_years: float,
    face_value: float = 100.0,
    frequency: int = 2,
) -> list[tuple[float, float]]:
    """Return dated cashflows, including a prorated final coupon stub."""
    if maturity_years <= 0 or not math.isfinite(maturity_years):
        raise ValueError("maturity_years must be positive and finite")
    if coupon_rate < 0 or not math.isfinite(coupon_rate):
        raise ValueError("coupon_rate must be finite and non-negative")
    if face_value <= 0 or not math.isfinite(face_value) or frequency < 1:
        raise ValueError("face_value and frequency must be positive")
    full_period = 1.0 / frequency
    dates: list[float] = []
    next_date = full_period
    while next_date < maturity_years - 1e-12:
        dates.append(next_date)
        next_date += full_period
    dates.append(maturity_years)
    previous = 0.0
    schedule: list[tuple[float, float]] = []
    for index, date in enumerate(dates):
        coupon = face_value * coupon_rate * (date - previous)
        schedule.append((date, coupon + (face_value if index == len(dates) - 1 else 0.0)))
        previous = date
    return schedule


def price_from_spread(
    coupon_rate: float,
    maturity_years: float,
    spread_bps: float,
    curve: Mapping[str, float],
    face_value: float = 100.0,
    frequency: int = 2,
) -> float:
    """Price a bond with continuously discounted curve-plus-spread cashflows."""
    price = 0.0
    for time, cash in cashflow_schedule(coupon_rate, maturity_years, face_value, frequency):
        rate = nelson_siegel_zero_rate(time, curve) + spread_bps / 10_000.0
        price += cash * math.exp(-rate * time)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("computed price must be positive and finite")
    return price


def modified_duration_from_spread(
    coupon_rate: float,
    maturity_years: float,
    spread_bps: float,
    curve: Mapping[str, float],
    face_value: float = 100.0,
    frequency: int = 2,
) -> float:
    """Return spread-sensitivity duration under continuous spread discounting."""
    price = price_from_spread(coupon_rate, maturity_years, spread_bps, curve, face_value, frequency)
    weighted_pv = sum(
        time * cash * math.exp(-(nelson_siegel_zero_rate(time, curve) + spread_bps / 10_000.0) * time)
        for time, cash in cashflow_schedule(coupon_rate, maturity_years, face_value, frequency)
    )
    return weighted_pv / price
