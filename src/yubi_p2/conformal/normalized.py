"""Heteroscedastic split conformal intervals using a residual-scale model."""

import numpy as np

from yubi_p2.conformal.split import conformal_quantile
from yubi_p2.models.gbm import SpreadGBM


class NormalizedConformal:
    """Fit a positive residual-scale model, then conformalize normalized errors."""

    def __init__(self, seed: int, model_params: dict[str, object]) -> None:
        self.scale_model = SpreadGBM(seed, model_params)

    def fit(
        self,
        calibration_frame,
        y_true: np.ndarray,
        point: np.ndarray,
        scale_frame=None,
        scale_residuals: np.ndarray | None = None,
    ) -> "NormalizedConformal":
        residual = np.abs(np.asarray(y_true, float) - np.asarray(point, float))
        if scale_frame is not None and scale_residuals is not None:
            labelled = scale_frame.copy()
            labelled["scale_target"] = np.maximum(np.asarray(scale_residuals, float), 1e-3)
            self.scale_model.fit(labelled, target="scale_target")
            cal_eval = calibration_frame
            cal_res = residual
        else:
            # Fallback: split calibration rows so scale_model is never scored in-sample.
            mid = max(1, len(calibration_frame) // 2)
            fit_part = calibration_frame.iloc[:mid].copy()
            fit_part["scale_target"] = np.maximum(residual[:mid], 1e-3)
            self.scale_model.fit(fit_part, target="scale_target")
            cal_eval = calibration_frame.iloc[mid:]
            cal_res = residual[mid:]
        scale = np.maximum(self.scale_model.predict(cal_eval), 1e-3)
        self.scores = cal_res / scale
        return self

    def predict(self, frame, point: np.ndarray, coverage: float) -> tuple[np.ndarray, np.ndarray]:
        """Return scale-adaptive symmetric intervals."""
        scale = np.maximum(self.scale_model.predict(frame), 1e-3)
        radius = conformal_quantile(self.scores, coverage) * scale
        point = np.asarray(point, float)
        return point - radius, point + radius
