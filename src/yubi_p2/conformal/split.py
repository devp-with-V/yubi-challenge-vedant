"""Finite-sample split conformal intervals."""

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    """Return the conservative finite-sample split-conformal quantile."""
    if not 0 < coverage < 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("finite non-empty scores and coverage in (0, 1) required")
    order = min(scores.size - 1, math.ceil((scores.size + 1) * coverage) - 1)
    return float(np.sort(scores)[order])


class SplitConformal:
    """Symmetric prediction intervals calibrated from held-out residuals."""

    def fit(self, y_true: np.ndarray, point: np.ndarray) -> "SplitConformal":
        self.scores = np.abs(np.asarray(y_true, float) - np.asarray(point, float))
        if self.scores.ndim != 1:
            raise ValueError("one-dimensional calibration arrays required")
        return self

    def predict(self, point: np.ndarray, coverage: float) -> tuple[np.ndarray, np.ndarray]:
        """Return lower/upper arrays around point predictions."""
        radius = conformal_quantile(self.scores, coverage)
        point = np.asarray(point, float)
        return point - radius, point + radius
