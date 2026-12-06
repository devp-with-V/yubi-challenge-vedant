"""Known-value checks for held-out evaluation calculations."""

import numpy as np
import pytest

from yubi_p2.eval.metrics import coverage, error_metrics, interval_score, mean_width, pinball_loss


def test_interval_metrics_known_values() -> None:
    y = np.array([1., 3.])
    lower = np.array([0., 2.])
    upper = np.array([2., 2.5])
    assert coverage(y, lower, upper) == 0.5
    assert mean_width(lower, upper) == 1.25
    assert interval_score(y, lower, upper, 0.8) == pytest.approx(3.75)


def test_pinball_and_errors_known_values() -> None:
    assert pinball_loss(np.array([1., 3.]), np.array([2., 2.]), 0.5) == 0.5
    assert error_metrics(np.array([1., 3.]), np.array([2., 1.])) == {"mae": 1.5, "rmse": np.sqrt(2.5)}
