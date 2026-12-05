"""Validated data-source protocol for synthetic and future real bond inputs."""

from pathlib import Path
from typing import Protocol

import pandas as pd

from yubi_p2.data.generator import REQUIRED_COLUMNS, generate_universe


class DataSource(Protocol):
    """A provider that returns a validated bond universe."""

    def load(self) -> pd.DataFrame:
        """Return a source frame following the canonical schema."""


def validate_schema(frame: pd.DataFrame, *, require_truth: bool = True) -> pd.DataFrame:
    """Validate canonical source columns and basic identifier invariants."""
    required = REQUIRED_COLUMNS if require_truth else REQUIRED_COLUMNS - {"true_spread_bps", "true_price"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"source missing columns: {', '.join(missing)}")
    if frame["bond_id"].isna().any() or frame["bond_id"].duplicated().any():
        raise ValueError("bond_id must be non-null and unique")
    if frame["issuer_id"].isna().any():
        raise ValueError("issuer_id must be non-null")
    return frame.copy()


class SyntheticSource:
    """Deterministic synthetic source with known spread and price truth."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def load(self) -> pd.DataFrame:
        return validate_schema(generate_universe(self.config))


class CsvSource:
    """CSV adapter for future real-bond data; it never infers missing schema."""

    def __init__(self, path: str | Path, *, require_truth: bool = False) -> None:
        self.path = Path(path)
        self.require_truth = require_truth

    def load(self) -> pd.DataFrame:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        return validate_schema(pd.read_csv(self.path), require_truth=self.require_truth)
