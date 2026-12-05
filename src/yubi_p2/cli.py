"""Small deterministic CLI for the evolving end-to-end pipeline."""

import argparse

from yubi_p2.config import load_config
from yubi_p2.data import SyntheticSource
from yubi_p2.data.splits import issuer_splits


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


if __name__ == "__main__":
    main()
