"""Synthetic data and source contracts."""

from pathlib import Path

import pandas as pd
import pytest

from yubi_p2.config import load_config
from yubi_p2.data.generator import generate_universe
from yubi_p2.data.sources import CsvSource
from yubi_p2.data.splits import issuer_splits
from yubi_p2.pricing.cashflows import price_from_spread


@pytest.fixture()
def config() -> dict:
    value = load_config(Path(__file__).parents[2] / "config/default.yaml")
    value["data"] = {**value["data"], "n_issuers": 12, "bonds_per_issuer_min": 2, "bonds_per_issuer_max": 2}
    return value


def test_generation_is_deterministic_and_has_missing_observations(config: dict) -> None:
    config["data"] = {**config["data"], "missing_observed_price_rate": 1.0}
    first = generate_universe(config)
    second = generate_universe(config)
    pd.testing.assert_frame_equal(first, second)
    assert first.observed_price.isna().any()
    assert (first.true_price > 0).all()


def test_price_decreases_as_spread_increases(config: dict) -> None:
    low = price_from_spread(0.07, 7.0, 50.0, config["curve"])
    high = price_from_spread(0.07, 7.0, 350.0, config["curve"])
    assert high < low


def test_issuer_splits_are_disjoint(config: dict) -> None:
    parts = issuer_splits(generate_universe(config), config["splits"], config["seed"])
    issuer_sets = [set(part.issuer_id) for part in parts.values()]
    assert not issuer_sets[0] & issuer_sets[1]
    assert not issuer_sets[0] & issuer_sets[2]
    assert not issuer_sets[1] & issuer_sets[2]


def test_csv_source_rejects_missing_schema(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("bond_id,issuer_id\na,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source missing columns"):
        CsvSource(path).load()
