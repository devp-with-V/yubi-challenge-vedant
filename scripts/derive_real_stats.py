"""Derive non-sensitive BSE illiquidity summaries without retaining raw rows."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from yubi_p2.config import load_config  # noqa: E402


def _numeric(series: pd.Series) -> pd.Series:
    """Coerce formatted numeric strings and common exchange placeholders safely."""
    cleaned = series.astype("string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned.replace({"": None, "-": None, "--": None, "NA": None}), errors="coerce")


def derive(input_path: Path, output_path: Path) -> dict[str, float | int]:
    """Write only aggregate price, turnover, and no-trade summaries."""
    raw = pd.read_csv(input_path)
    raw = raw.dropna(axis=1, how="all")
    price = _numeric(raw.get("LTP", raw.get("IndicativePrice", pd.Series(dtype="object"))))
    turnover = _numeric(raw.get("TotalTurnover", pd.Series(dtype="object")))
    change = _numeric(raw.get("Change", pd.Series(dtype="object")))
    if len(raw) == 0:
        raise ValueError("BSE input contains no rows")
    stats: dict[str, float | int] = {"n_rows": int(len(raw))}
    stats["zero_turnover_share"] = float((turnover.fillna(0) == 0).mean())
    stats["zero_price_change_share"] = float((change.fillna(0) == 0).mean())
    for label, series in (("price", price), ("turnover", turnover)):
        valid = series.dropna()
        for quantile in (0.1, 0.5, 0.9):
            stats[f"{label}_q{int(quantile * 100)}"] = float(valid.quantile(quantile)) if not valid.empty else 0.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    default_input = Path("data/raw/Illiquid_Scrips05Dec2026.csv")
    output = Path(args.output or config["data"]["bse_stats_path"])
    stats = derive(Path(args.input) if args.input else default_input, output)
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
