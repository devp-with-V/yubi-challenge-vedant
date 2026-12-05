"""Issuer-disjoint deterministic data partitions."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def issuer_splits(frame: pd.DataFrame, fractions: Mapping[str, float], seed: int) -> dict[str, pd.DataFrame]:
    """Partition complete issuers into train/calibration/test without leakage."""
    expected = {"train", "calibration", "test"}
    if set(fractions) != expected or not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("fractions must contain train/calibration/test summing to one")
    issuers = np.array(sorted(frame["issuer_id"].dropna().unique()))
    if len(issuers) < 3:
        raise ValueError("at least three issuers are required")
    shuffled = np.random.default_rng(seed).permutation(issuers)
    train_end = int(len(shuffled) * fractions["train"])
    calibration_end = train_end + int(len(shuffled) * fractions["calibration"])
    groups = {"train": shuffled[:train_end], "calibration": shuffled[train_end:calibration_end], "test": shuffled[calibration_end:]}
    return {name: frame[frame["issuer_id"].isin(members)].copy().reset_index(drop=True) for name, members in groups.items()}
