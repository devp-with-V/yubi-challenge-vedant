"""Explainable matrix-pricing baseline based on nearest comparables."""

import numpy as np
import pandas as pd

_NUMERIC = ("maturity_years", "modified_duration", "liquidity_score")


class ComparablePricer:
    """kNN spread estimator preferring rating and sector matches."""

    def __init__(self, k: int = 12) -> None:
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self._train: pd.DataFrame | None = None
        self._scales: pd.Series | None = None
        self._global_mean: float | None = None

    def fit(self, frame: pd.DataFrame, target: str = "true_spread_bps") -> "ComparablePricer":
        """Store only training comparables and robust feature scales."""
        if frame.empty or target not in frame:
            raise ValueError("non-empty target-labelled training data required")
        self._train = frame.copy()
        self._scales = frame.loc[:, _NUMERIC].astype(float).std().replace(0, 1.0).fillna(1.0)
        self._global_mean = float(frame[target].mean())
        self._target = target
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict by inverse-distance weighted compatible comparables."""
        if self._train is None or self._scales is None or self._global_mean is None:
            raise RuntimeError("fit must be called before predict")
        values: list[float] = []
        for _, row in frame.iterrows():
            same = self._train[(self._train.rating == row.get("rating")) & (self._train.sector == row.get("sector"))]
            candidates = same if not same.empty else self._train
            vector = (candidates.loc[:, _NUMERIC].astype(float) - pd.to_numeric(row.loc[list(_NUMERIC)], errors="coerce")) / self._scales
            distance = np.sqrt(np.nansum(np.square(vector.to_numpy()), axis=1))
            order = np.argsort(distance)[: self.k]
            nearby = candidates.iloc[order]
            weights = 1.0 / np.maximum(distance[order], 1e-6)
            estimate = float(np.average(nearby[self._target], weights=weights)) if len(nearby) else self._global_mean
            values.append(estimate if np.isfinite(estimate) else self._global_mean)
        return np.asarray(values)
