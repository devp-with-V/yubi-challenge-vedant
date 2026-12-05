"""Conformal finite-sample and nesting contracts."""

import numpy as np

from yubi_p2.conformal import AdaptiveConformal, SplitConformal


def test_split_conformal_intervals_nest_and_contain_points() -> None:
    calibrator = SplitConformal().fit(np.array([1., 2., 4., 8., 16.]), np.array([0., 3., 3., 10., 12.]))
    point = np.array([5., 7.])
    low80, high80 = calibrator.predict(point, 0.80)
    low95, high95 = calibrator.predict(point, 0.95)
    assert np.all(low95 <= low80) and np.all(low80 <= point)
    assert np.all(point <= high80) and np.all(high80 <= high95)


def test_adaptive_alpha_remains_valid() -> None:
    base = SplitConformal().fit(np.array([1., 2., 3.]), np.array([1., 2., 3.]))
    adaptive = AdaptiveConformal(base, 0.9)
    for _ in range(100):
        adaptive.update(10., 0., 1.)
    assert 0.001 <= adaptive.alpha <= 0.999
