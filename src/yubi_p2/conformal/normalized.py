"""Heteroscedastic split conformal intervals using a residual-scale model."""

import numpy as np

from yubi_p2.conformal.split import conformal_quantile
from yubi_p2.models.gbm import SpreadGBM


class NormalizedConformal:
    """Fit a positive residual-scale model, then conformalize normalized errors."""

    def __init__(self, seed: int, model_params: dict[str, object]) -> None:
        self.scale_model = SpreadGBM(seed, model_params)

    def fit(self, calibration_frame, y_true: np.ndarray, point: np.ndarray) -> "NormalizedConformal":
        residual = np.abs(np.asarray(y_true, float) - np.asarray(point, float))
        labelled = calibration_frame.copy()
        labelled["scale_target"] = np.maximum(residual, 1e-3)
        self.scale_model.fit(labelled, target="scale_target")
        scale = np.maximum(self.scale_model.predict(calibration_frame), 1e-3)
        self.scores = residual / scale
        return self

    def predict(self, frame, point: np.ndarray, coverage: float) -> tuple[np.ndarray, np.ndarray]:
        """Return scale-adaptive symmetric intervals."""
        scale = np.maximum(self.scale_model.predict(frame), 1e-3)
        radius = conformal_quantile(self.scores, coverage) * scale
        point = np.asarray(point, float)
        return point - radius, point + radius
