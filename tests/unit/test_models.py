"""Point-model behavior on held-out issuers and incomplete observations."""

from pathlib import Path

import numpy as np

from yubi_p2.config import load_config
from yubi_p2.data.generator import generate_universe
from yubi_p2.data.splits import issuer_splits
from yubi_p2.models import ComparablePricer, SpreadGBM


def _parts() -> tuple[dict, dict]:
    config = load_config(Path(__file__).parents[2] / "config/default.yaml")
    config["data"] = {**config["data"], "n_issuers": 24, "bonds_per_issuer_min": 2, "bonds_per_issuer_max": 3}
    return config, issuer_splits(generate_universe(config), config["splits"], config["seed"])


def test_comparable_baseline_predicts_finite_unseen_sector() -> None:
    _, parts = _parts()
    test = parts["test"].copy()
    test.loc[test.index[0], "sector"] = "unseen"
    predictions = ComparablePricer(k=3).fit(parts["train"]).predict(test)
    assert len(predictions) == len(test)
    assert np.isfinite(predictions).all()


def test_gbm_handles_missing_observed_price_and_is_deterministic() -> None:
    config, parts = _parts()
    first = SpreadGBM(config["seed"], config["model"]).fit(parts["train"]).predict(parts["test"])
    second = SpreadGBM(config["seed"], config["model"]).fit(parts["train"]).predict(parts["test"])
    assert np.allclose(first, second)
    assert np.isfinite(first).all()
