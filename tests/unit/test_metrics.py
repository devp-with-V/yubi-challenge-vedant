"""Known-value checks for held-out evaluation calculations."""

import numpy as np
import pandas as pd
import pytest

from yubi_p2.eval.metrics import coverage, error_metrics, interval_score, issuer_bootstrap_ci, mean_width, pinball_loss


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


def test_issuer_bootstrap_ci_bounds() -> None:
    frame = pd.DataFrame({"issuer_id": ["A", "A", "B", "B", "C", "C"]})
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    lo = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 10.0])
    hi = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 11.0])

    ci_lo, ci_hi = issuer_bootstrap_ci(frame, y, lo, hi, seed=42, n_boot=200)
    assert 0.0 <= ci_lo <= ci_hi <= 1.0
