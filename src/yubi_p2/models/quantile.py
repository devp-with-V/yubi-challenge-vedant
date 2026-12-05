"""Gradient-boosted conditional quantile spread intervals."""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from yubi_p2.models.gbm import FEATURES, _preprocessor


class QuantileGBM:
    """Two or more independently fitted conditional quantile regressors."""

    def __init__(self, seed: int, quantile: float, n_estimators: int = 200) -> None:
        self.quantile, self.seed, self.n_estimators = quantile, seed, n_estimators

    def fit(self, frame, target: str = "true_spread_bps") -> "QuantileGBM":
        self.model = Pipeline([("features", _preprocessor()), ("estimator", GradientBoostingRegressor(loss="quantile", alpha=self.quantile, n_estimators=self.n_estimators, random_state=self.seed))])
        self.model.fit(frame.loc[:, FEATURES], frame[target].astype(float))
        return self

    def predict(self, frame) -> np.ndarray:
        return np.asarray(self.model.predict(frame.loc[:, FEATURES]), dtype=float)
