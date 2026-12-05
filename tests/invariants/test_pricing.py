"""Mathematical pricing contracts independent of model fitting."""

import math

import pytest

from yubi_p2.pricing.cashflows import cashflow_schedule, modified_duration_from_spread, price_from_spread

CURVE = {"beta0": 0.068, "beta1": -0.018, "beta2": 0.012, "tau": 2.5}


def test_zero_coupon_price_is_finite_positive_and_exactly_monotone() -> None:
    prices = [price_from_spread(0.0, 30.0, spread, CURVE) for spread in (-200.0, 0.0, 250.0, 1200.0)]
    assert all(math.isfinite(price) and price > 0 for price in prices)
    assert prices == sorted(prices, reverse=True)


def test_final_stub_coupon_is_prorated() -> None:
    schedule = cashflow_schedule(0.10, 1.1, frequency=2)
    assert schedule == pytest.approx([(0.5, 5.0), (1.0, 5.0), (1.1, 101.0)])


def test_duration_is_positive_and_bounded_by_maturity() -> None:
    duration = modified_duration_from_spread(0.07, 12.0, 150.0, CURVE)
    assert 0 < duration < 12.0


@pytest.mark.parametrize("coupon,maturity", [(-0.01, 2.0), (0.05, 0.0), (0.05, float("nan"))])
def test_invalid_bond_inputs_fail_clearly(coupon: float, maturity: float) -> None:
    with pytest.raises(ValueError):
        price_from_spread(coupon, maturity, 100.0, CURVE)
