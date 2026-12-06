"""Phase 6 invariant, property, and edge-case contracts."""

import math
from pathlib import Path

import numpy as np
import pytest

from yubi_p2.config import load_config
from yubi_p2.conformal import NormalizedConformal, SplitConformal
from yubi_p2.data.generator import generate_universe
from yubi_p2.data.splits import issuer_splits
from yubi_p2.eval.metrics import coverage, price_bounds
from yubi_p2.models import SpreadGBM
from yubi_p2.pricing.cashflows import price_from_spread

CURVE = {"beta0": 0.068, "beta1": -0.018, "beta2": 0.012, "tau": 2.5}


@pytest.fixture(scope="module")
def fitted_pipeline():
    cfg = load_config(Path(__file__).parents[2] / "config/default.yaml")
    frame = generate_universe(cfg)
    parts = issuer_splits(frame, cfg["splits"], int(cfg["seed"]))
    gbm = SpreadGBM(int(cfg["seed"]), cfg["model"]).fit(parts["train"])
    cal_y = parts["calibration"].true_spread_bps.to_numpy()
    cal_pt = gbm.predict(parts["calibration"])
    split = SplitConformal().fit(cal_y, cal_pt)
    norm = NormalizedConformal(int(cfg["seed"]), cfg["model"]).fit(parts["calibration"], cal_y, cal_pt)
    return cfg, parts, gbm, split, norm


def test_intervals_contain_point_and_nest_across_levels(fitted_pipeline) -> None:
    cfg, parts, gbm, split, norm = fitted_pipeline
    test = parts["test"]
    point = gbm.predict(test)
    levels = [0.80, 0.90, 0.95]

    for calibrator_name, predict_fn in (
        ("split", lambda lvl: split.predict(point, lvl)),
        ("normalized", lambda lvl: norm.predict(test, point, lvl)),
    ):
        prev_lo, prev_hi = None, None
        for lvl in levels:
            lo, hi = predict_fn(lvl)
            assert np.all(lo <= point), f"{calibrator_name} lower > point at {lvl}"
            assert np.all(point <= hi), f"{calibrator_name} point > upper at {lvl}"
            p_lo, p_hi = price_bounds(test, lo, hi, cfg["curve"])
            assert np.all(np.isfinite(p_lo)) and np.all(p_lo > 0)
            assert np.all(p_lo <= p_hi), f"{calibrator_name} price bounds inverted at {lvl}"
            if prev_lo is not None:
                assert np.all(lo <= prev_lo) and np.all(prev_hi <= hi), f"{calibrator_name} not nested at {lvl}"
            prev_lo, prev_hi = lo, hi


def test_empirical_coverage_within_binomial_tolerance(fitted_pipeline) -> None:
    _, parts, gbm, split, norm = fitted_pipeline
    test = parts["test"]
    y = test.true_spread_bps.to_numpy()
    point = gbm.predict(test)
    target = 0.90
    n_issuers = max(1, int(test["issuer_id"].nunique()))
    tol = 3.0 * math.sqrt(target * (1.0 - target) / n_issuers)
    for name, (lo, hi) in (("split", split.predict(point, target)), ("normalized", norm.predict(test, point, target))):
        emp = coverage(y, lo, hi)
        assert abs(emp - target) <= tol, f"{name} coverage {emp:.3f} outside {target} +/- {tol:.3f}"


def test_no_issuer_overlap_across_splits(fitted_pipeline) -> None:
    _, parts, _, _, _ = fitted_pipeline
    tr = set(parts["train"].issuer_id)
    cal = set(parts["calibration"].issuer_id)
    te = set(parts["test"].issuer_id)
    assert tr.isdisjoint(cal)
    assert tr.isdisjoint(te)
    assert cal.isdisjoint(te)


def test_same_seed_gives_identical_predictions() -> None:
    cfg = load_config(Path(__file__).parents[2] / "config/default.yaml")
    cfg["data"] = {**cfg["data"], "n_issuers": 30}
    p1 = issuer_splits(generate_universe(cfg), cfg["splits"], int(cfg["seed"]))
    p2 = issuer_splits(generate_universe(cfg), cfg["splits"], int(cfg["seed"]))
    m1 = SpreadGBM(int(cfg["seed"]), cfg["model"]).fit(p1["train"])
    m2 = SpreadGBM(int(cfg["seed"]), cfg["model"]).fit(p2["train"])
    np.testing.assert_allclose(m1.predict(p1["test"]), m2.predict(p2["test"]))


def test_edge_cases_missing_unseen_extreme_zero_coupon_nan(fitted_pipeline) -> None:
    cfg, parts, gbm, split, norm = fitted_pipeline
    edge = parts["test"].iloc[:4].copy().reset_index(drop=True)
    edge.loc[0, "issuer_id"] = "UNSEEN_ISSUER_999"
    edge.loc[0, "sector"] = "SpaceTech"
    edge.loc[1, "coupon"] = 0.0
    edge.loc[1, "maturity_years"] = 45.0
    edge.loc[2, "maturity_years"] = 0.1
    edge.loc[2, "observed_price"] = np.nan
    edge.loc[3, ["days_since_last_trade", "liquidity_score", "rating"]] = np.nan

    point = gbm.predict(edge)
    assert point.shape == (4,) and np.isfinite(point).all()
    for fn in (lambda: split.predict(point, 0.90), lambda: norm.predict(edge, point, 0.90)):
        lo, hi = fn()
        assert np.isfinite(lo).all() and np.isfinite(hi).all()
        assert np.all(lo <= point) and np.all(point <= hi)
        p_lo, p_hi = price_bounds(edge, lo, hi, cfg["curve"])
        assert np.all(np.isfinite(p_lo)) and np.all(p_lo > 0) and np.all(p_lo <= p_hi)


def test_price_monotonic_grid_over_coupons_and_maturities() -> None:
    for coupon in (0.0, 0.04, 0.085, 0.14):
        for maturity in (0.25, 1.1, 5.0, 30.0):
            prices = [price_from_spread(coupon, maturity, s, CURVE) for s in (-100.0, 0.0, 150.0, 600.0)]
            assert all(math.isfinite(p) and p > 0 for p in prices)
            assert prices == sorted(prices, reverse=True)


def test_hypothesis_price_monotonicity_and_positivity() -> None:
    hypothesis = pytest.importorskip("hypothesis")
    st = pytest.importorskip("hypothesis.strategies")

    @hypothesis.given(
        coupon=st.floats(min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False),
        maturity=st.floats(min_value=0.1, max_value=40.0, allow_nan=False, allow_infinity=False),
        s1=st.floats(min_value=-200.0, max_value=1500.0, allow_nan=False, allow_infinity=False),
        delta=st.floats(min_value=0.1, max_value=500.0, allow_nan=False, allow_infinity=False),
    )
    @hypothesis.settings(max_examples=50)
    def check(coupon: float, maturity: float, s1: float, delta: float) -> None:
        p1 = price_from_spread(coupon, maturity, s1, CURVE)
        p2 = price_from_spread(coupon, maturity, s1 + delta, CURVE)
        assert math.isfinite(p1) and p1 > 0
        assert math.isfinite(p2) and p2 > 0
        assert p2 < p1

    check()


def test_heavy_tail_split_conformal_within_binomial_tolerance() -> None:
    cfg = load_config(Path(__file__).parents[2] / "config/default.yaml")
    parts = issuer_splits(generate_universe(cfg, heavy_tailed=True), cfg["splits"], int(cfg["seed"]))
    gbm = SpreadGBM(int(cfg["seed"]), cfg["model"]).fit(parts["train"])
    cal = parts["calibration"]
    split = SplitConformal().fit(cal.true_spread_bps.to_numpy(), gbm.predict(cal))
    test = parts["test"]
    point = gbm.predict(test)
    lo, hi = split.predict(point, 0.90)
    emp = coverage(test.true_spread_bps.to_numpy(), lo, hi)
    n_issuers = max(1, int(test["issuer_id"].nunique()))
    tol = 3.0 * math.sqrt(0.90 * 0.10 / n_issuers)
    assert abs(emp - 0.90) <= tol, f"heavy_tail split coverage {emp:.3f} outside 0.90 +/- {tol:.3f}"
