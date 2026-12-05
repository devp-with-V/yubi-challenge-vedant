"""Small deterministic CLI for the evolving end-to-end pipeline."""

import argparse

import numpy as np

from yubi_p2.config import load_config
from yubi_p2.data import SyntheticSource
from yubi_p2.data.splits import issuer_splits
from yubi_p2.models import ComparablePricer, SpreadGBM


def main() -> None:
    """Run data generation now; later phases attach fitting and evaluation here."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "bench"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    frame = SyntheticSource(config).load()
    partitions = issuer_splits(frame, config["splits"], int(config["seed"]))
    print("split        bonds  issuers  mean_true_price")
    for name, part in partitions.items():
        print(f"{name:<12} {len(part):>5} {part.issuer_id.nunique():>7} {part.true_price.mean():>16.4f}")
    if args.command == "run":
        test = partitions["test"]
        baseline = ComparablePricer(int(config["model"]["comparable_k"])).fit(partitions["train"])
        gbm = SpreadGBM(int(config["seed"]), config["model"]).fit(partitions["train"])
        print("\nmodel             spread_mae_bps")
        for name, prediction in (("comparables", baseline.predict(test)), (gbm.backend, gbm.predict(test))):
            print(f"{name:<17} {np.abs(prediction - test.true_spread_bps.to_numpy()).mean():>14.3f}")


if __name__ == "__main__":
    main()
