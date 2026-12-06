"""Configured gradient-boosted spread regressor with a local sklearn fallback."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = [
    "sector", "rating", "coupon", "maturity_years", "modified_duration", "issue_size",
    "seniority", "secured", "days_since_last_trade", "n_trades_90d", "bid_ask_proxy",
    "liquidity_score", "observed_price",
]
CATEGORICAL = ["sector", "rating", "seniority", "secured"]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
    ])


class SpreadGBM:
    """LightGBM-first point model; deterministic sklearn fallback aids portability."""

    def __init__(self, seed: int, params: dict[str, object] | None = None) -> None:
        self.seed = seed
        self.params = params or {}
        self.model: Pipeline | None = None
        self.backend = "unfitted"

    def fit(self, frame: pd.DataFrame, target: str = "true_spread_bps") -> "SpreadGBM":
        """Fit on labelled rows using only declared model features."""
        if frame.empty or target not in frame:
            raise ValueError("non-empty target-labelled training data required")
        transformed = _preprocessor()
        try:
            from lightgbm import LGBMRegressor

            estimator = LGBMRegressor(
                n_estimators=int(self.params.get("n_estimators", 250)),
                learning_rate=float(self.params.get("learning_rate", 0.05)),
                num_leaves=int(self.params.get("num_leaves", 24)),
                random_state=self.seed,
                n_jobs=1,
                verbosity=-1,
            )
            self.backend = "lightgbm"
        except ImportError:
            estimator = HistGradientBoostingRegressor(
                max_iter=int(self.params.get("n_estimators", 250)), learning_rate=float(self.params.get("learning_rate", 0.05)),
                max_leaf_nodes=int(self.params.get("num_leaves", 24)), random_state=self.seed,
            )
            self.backend = "sklearn-fallback"
        self.model = Pipeline([("features", transformed), ("estimator", estimator)])
        self.model.fit(frame.loc[:, FEATURES], frame[target].astype(float))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Return finite predicted spread basis points for any schema-complete frame."""
        if self.model is None:
            raise RuntimeError("fit must be called before predict")
        values = np.asarray(self.model.predict(frame.loc[:, FEATURES]), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("model produced non-finite predictions")
        return values

    def explain_top_drivers(self, frame: pd.DataFrame, top_k: int = 5) -> list[dict[str, float | str]]:
        """Return top spread drivers for the first row using LightGBM SHAP contributions or fallback importances."""
        if self.model is None:
            raise RuntimeError("fit must be called before explain_top_drivers")
        pre = self.model.named_steps["features"]
        est = self.model.named_steps["estimator"]
        x_trans = pre.transform(frame.loc[:, FEATURES].iloc[:1])
        names = list(pre.get_feature_names_out())
        grouped: dict[str, float] = {}
        if self.backend == "lightgbm":
            contrib = np.asarray(est.predict(x_trans, pred_contrib=True), dtype=float)[0, :-1]
            for raw_name, val in zip(names, contrib):
                feat = raw_name.split("__", 1)[-1]
                for base in CATEGORICAL:
                    if feat.startswith(f"{base}_"):
                        feat = base
                        break
                grouped[feat] = grouped.get(feat, 0.0) + float(val)
            ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
            return [{"feature": k, "contribution_bps": round(v, 3)} for k, v in ranked]
        importances = getattr(est, "feature_importances_", np.ones(len(names)))
        for raw_name, val in zip(names, importances):
            feat = raw_name.split("__", 1)[-1]
            for base in CATEGORICAL:
                if feat.startswith(f"{base}_"):
                    feat = base
                    break
            grouped[feat] = grouped.get(feat, 0.0) + float(val)
        ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        return [{"feature": k, "importance": round(v, 4)} for k, v in ranked]
