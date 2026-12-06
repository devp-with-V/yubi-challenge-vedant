"""Small deterministic CLI for the evolving end-to-end pipeline."""

import argparse
import json
from pathlib import Path
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from yubi_p2.config import load_config
from yubi_p2.conformal import AdaptiveConformal, NormalizedConformal, SplitConformal
from yubi_p2.data import SyntheticSource
from yubi_p2.data.generator import generate_universe
from yubi_p2.data.splits import issuer_splits
from yubi_p2.eval.benchmark import benchmark
from yubi_p2.eval.metrics import (
    breakdown,
    coverage,
    error_metrics,
    interval_score,
    issuer_bootstrap_ci,
    mean_width,
    pinball_loss,
    price_bounds,
)
from yubi_p2.models import ComparablePricer, QuantileGBM, SpreadGBM
from yubi_p2.models.gbm import FEATURES
from yubi_p2.pricing.cashflows import modified_duration_from_spread, price_from_spread


def _oof_abs_residuals(train_frame, seed: int, model_params: dict[str, object], n_splits: int = 5) -> np.ndarray:
    """Compute issuer-grouped out-of-fold absolute residuals on train for scale modeling."""
    oof_pred = np.zeros(len(train_frame), dtype=float)
    splitter = GroupKFold(n_splits=min(n_splits, int(train_frame["issuer_id"].nunique())))
    y = train_frame["true_spread_bps"].to_numpy(dtype=float)
    for tr_idx, va_idx in splitter.split(train_frame, y, groups=train_frame["issuer_id"]):
        fold_model = SpreadGBM(seed, model_params).fit(train_frame.iloc[tr_idx])
        oof_pred[va_idx] = fold_model.predict(train_frame.iloc[va_idx])
    return np.abs(y - oof_pred)


def _evaluate(name, frame, point, lower, upper, curve, level):
    y = frame.true_spread_bps.to_numpy()
    prices = frame.true_price.to_numpy()
    price_point = np.array([price_from_spread(r.coupon, r.maturity_years, s, curve) for r, s in zip(frame.itertuples(), point)])
    price_low, price_high = price_bounds(frame, lower, upper, curve)
    return {
        "name": name,
        "coverage": coverage(y, lower, upper),
        "width": mean_width(lower, upper),
        "interval_score": interval_score(y, lower, upper, level),
        "pinball": (pinball_loss(y, lower, (1 - level) / 2) + pinball_loss(y, upper, 1 - (1 - level) / 2)) / 2,
        "spread": error_metrics(y, point),
        "price": error_metrics(prices, price_point),
        "price_coverage": coverage(prices, price_low, price_high),
        "breakdown": breakdown(frame, y, lower, upper),
    }


def _write_report(records, reliability_rows, baseline_metrics, boot_cis, bench_stats, elapsed, config):
    Path("results").mkdir(exist_ok=True)
    lines = [
        "# Held-out Evaluation",
        "",
        f"Environment: Python {platform.python_version()}, {platform.processor() or 'CPU'}, seed {config['seed']}.",
        f"End-to-end runtime: {elapsed:.2f}s.",
        "",
        "## Point Baseline vs GBM (held-out test)",
        f"- Comparables baseline: spread MAE {baseline_metrics['spread']['mae']:.2f} bps, RMSE {baseline_metrics['spread']['rmse']:.2f} bps; price MAE {baseline_metrics['price']['mae']:.3f}, RMSE {baseline_metrics['price']['rmse']:.3f}.",
        "",
        "## Interval Evaluation (nominal 0.90)",
        "| set/method | coverage | price coverage | mean width (bps) | interval score | pinball | spread MAE/RMSE | price MAE/RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for set_name, record in records:
        lines.append(
            f"| {set_name}/{record['name']} | {record['coverage']:.3f} | {record['price_coverage']:.3f} | "
            f"{record['width']:.2f} | {record['interval_score']:.2f} | {record['pinball']:.2f} | "
            f"{record['spread']['mae']:.2f}/{record['spread']['rmse']:.2f} | "
            f"{record['price']['mae']:.3f}/{record['price']['rmse']:.3f} |"
        )
        lines.append(f"  - coverage breakdown: `{json.dumps(record['breakdown'], sort_keys=True)}`")

    lines.extend([
        "",
        "## Issuer-Cluster Bootstrap 95% CI at Nominal 0.90 (held-out test)",
        f"- test/split: [{boot_cis['split'][0]:.3f}, {boot_cis['split'][1]:.3f}]",
        f"- test/normalized: [{boot_cis['normalized'][0]:.3f}, {boot_cis['normalized'][1]:.3f}]",
        "",
        "## Reliability Across Nominal Levels (held-out test)",
        "| nominal | split coverage | split width (bps) | normalized coverage | normalized width (bps) |",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in reliability_rows:
        lines.append(
            f"| {row['nominal']:.2f} | {row['split_cov']:.3f} | {row['split_width']:.2f} | "
            f"{row['norm_cov']:.3f} | {row['norm_width']:.2f} |"
        )

    lines.extend([
        "",
        "## Inference Benchmark (held-out test)",
        f"- Latency p50/p95/p99 (single): {bench_stats['p50_ms']:.2f} / {bench_stats['p95_ms']:.2f} / {bench_stats['p99_ms']:.2f} ms",
        f"- Throughput (single / batch): {bench_stats['single_throughput_per_s']:.1f} / {bench_stats['batch_throughput_per_s']:.1f} bonds/s",
        f"- Peak memory (Python-traced only, excludes LightGBM native memory): {bench_stats['peak_memory_mb']:.3f} MB",
    ])

    Path("results/metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    nominals = [row["nominal"] for row in reliability_rows]
    split_covs = [row["split_cov"] for row in reliability_rows]
    norm_covs = [row["norm_cov"] for row in reliability_rows]
    plt.figure(figsize=(5, 4))
    plt.plot([0.75, 1.0], [0.75, 1.0], "k--", label="ideal")
    plt.plot(nominals, split_covs, "o-", label="split conformal")
    plt.plot(nominals, norm_covs, "s-", label="normalized conformal")
    plt.xlabel("nominal coverage")
    plt.ylabel("empirical coverage")
    plt.title("Held-out Conformal Reliability")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/reliability.png", dpi=120)
    plt.close()


def _price_single(args, config) -> None:
    bond: dict[str, object] = {}
    if args.bond:
        bond = json.loads(Path(args.bond).read_text(encoding="utf-8"))
    defaults: dict[str, object] = {
        "sector": args.sector or bond.get("sector", "industrials"),
        "rating": args.rating or bond.get("rating", "BBB"),
        "coupon": float(args.coupon if args.coupon is not None else bond.get("coupon", 0.075)),
        "maturity_years": float(args.maturity_years if args.maturity_years is not None else bond.get("maturity_years", 5.0)),
        "issue_size": float(bond.get("issue_size", 500.0)),
        "seniority": bond.get("seniority", "senior"),
        "secured": bool(bond.get("secured", True)),
        "days_since_last_trade": float(bond.get("days_since_last_trade", np.nan)),
        "n_trades_90d": float(bond.get("n_trades_90d", np.nan)),
        "bid_ask_proxy": float(bond.get("bid_ask_proxy", np.nan)),
        "liquidity_score": float(bond.get("liquidity_score", np.nan)),
        "observed_price": float(bond["observed_price"]) if bond.get("observed_price") is not None else np.nan,
    }
    defaults["modified_duration"] = float(
        bond["modified_duration"]
        if bond.get("modified_duration") is not None
        else modified_duration_from_spread(float(defaults["coupon"]), float(defaults["maturity_years"]), 150.0, config["curve"])
    )
    bond_frame = pd.DataFrame([{k: defaults[k] for k in FEATURES}])

    frame = SyntheticSource(config).load()
    partitions = issuer_splits(frame, config["splits"], int(config["seed"]))
    gbm = SpreadGBM(int(config["seed"]), config["model"]).fit(partitions["train"])
    cal_frame = partitions["calibration"]
    split = SplitConformal().fit(cal_frame.true_spread_bps.to_numpy(), gbm.predict(cal_frame))

    point_spread = float(gbm.predict(bond_frame)[0])
    s_lo, s_hi = split.predict(np.array([point_spread]), float(args.coverage))
    coupon, maturity = float(defaults["coupon"]), float(defaults["maturity_years"])
    point_price = price_from_spread(coupon, maturity, point_spread, config["curve"])
    p_lo = price_from_spread(coupon, maturity, float(s_hi[0]), config["curve"])
    p_hi = price_from_spread(coupon, maturity, float(s_lo[0]), config["curve"])
    result = {
        "coverage_level": float(args.coverage),
        "point_price": round(point_price, 4),
        "price_interval": [round(p_lo, 4), round(p_hi, 4)],
        "point_spread_bps": round(point_spread, 2),
        "spread_interval_bps": [round(float(s_lo[0]), 2), round(float(s_hi[0]), 2)],
        "top_drivers": gbm.explain_top_drivers(bond_frame, top_k=5),
    }
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi P2 valuation CLI")
    parser.add_argument("command", choices=["run", "bench", "price"])
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--bond", help="Path to JSON bond specification")
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--coupon", type=float)
    parser.add_argument("--maturity-years", type=float)
    parser.add_argument("--rating")
    parser.add_argument("--sector")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "price":
        _price_single(args, config)
        return
    started = time.perf_counter()
    frame = SyntheticSource(config).load()
    partitions = issuer_splits(frame, config["splits"], int(config["seed"]))
    print("split        bonds  issuers  mean_true_price")
    for name, part in partitions.items():
        print(f"{name:<12} {len(part):>5} {part.issuer_id.nunique():>7} {part.true_price.mean():>16.4f}")
    baseline = ComparablePricer(int(config["model"]["comparable_k"])).fit(partitions["train"])
    gbm = SpreadGBM(int(config["seed"]), config["model"]).fit(partitions["train"])
    if args.command == "bench":
        print(json.dumps(benchmark(gbm.predict, partitions["test"]), indent=2))
        return

    cal_frame = partitions["calibration"]
    cal_y = cal_frame.true_spread_bps.to_numpy()
    cal_point = gbm.predict(cal_frame)
    split = SplitConformal().fit(cal_y, cal_point)
    oof_resid = _oof_abs_residuals(partitions["train"], int(config["seed"]), config["model"])
    normalized = NormalizedConformal(int(config["seed"]), config["model"]).fit(
        cal_frame, cal_y, cal_point, scale_frame=partitions["train"], scale_residuals=oof_resid
    )
    qlo_model = QuantileGBM(int(config["seed"]), 0.05).fit(partitions["train"])
    qhi_model = QuantileGBM(int(config["seed"]), 0.95).fit(partitions["train"])
    shifted = issuer_splits(generate_universe(config, shifted=True), config["splits"], int(config["seed"]))["test"]

    test_frame = partitions["test"]
    base_point = baseline.predict(test_frame)
    base_price_point = np.array(
        [price_from_spread(r.coupon, r.maturity_years, s, config["curve"]) for r, s in zip(test_frame.itertuples(), base_point)]
    )
    baseline_metrics = {
        "spread": error_metrics(test_frame.true_spread_bps.to_numpy(), base_point),
        "price": error_metrics(test_frame.true_price.to_numpy(), base_price_point),
    }

    records = []
    for set_name, test in (("test", test_frame), ("shifted", shifted)):
        point = gbm.predict(test)
        gaussian_radius = np.std(cal_y - cal_point) * 1.645
        qlo = qlo_model.predict(test)
        qhi = qhi_model.predict(test)
        methods = [
            ("gaussian", point - gaussian_radius, point + gaussian_radius),
            ("split", *split.predict(point, 0.90)),
            ("normalized", *normalized.predict(test, point, 0.90)),
            ("quantile", np.minimum(qlo, qhi), np.maximum(qlo, qhi)),
        ]
        for method, low, high in methods:
            records.append((set_name, _evaluate(method, test, point, low, high, config["curve"], 0.90)))
        if set_name == "shifted":
            adaptive = AdaptiveConformal(split, 0.90, float(config["conformal"]["adaptive_learning_rate"]))
            lows, highs = [], []
            for value, y_val in zip(point, test.true_spread_bps.to_numpy()):
                low, high = adaptive.predict(np.array([value]))
                lows.append(low[0])
                highs.append(high[0])
                adaptive.update(float(y_val), float(low[0]), float(high[0]))
            records.append((set_name, _evaluate("adaptive", test, point, np.array(lows), np.array(highs), config["curve"], 0.90)))

    heavy_parts = issuer_splits(generate_universe(config, heavy_tailed=True), config["splits"], int(config["seed"]))
    heavy_gbm = SpreadGBM(int(config["seed"]), config["model"]).fit(heavy_parts["train"])
    heavy_cal = heavy_parts["calibration"]
    heavy_cal_y = heavy_cal.true_spread_bps.to_numpy()
    heavy_cal_pt = heavy_gbm.predict(heavy_cal)
    heavy_split = SplitConformal().fit(heavy_cal_y, heavy_cal_pt)
    heavy_oof = _oof_abs_residuals(heavy_parts["train"], int(config["seed"]), config["model"])
    heavy_norm = NormalizedConformal(int(config["seed"]), config["model"]).fit(
        heavy_cal, heavy_cal_y, heavy_cal_pt, scale_frame=heavy_parts["train"], scale_residuals=heavy_oof
    )
    heavy_test = heavy_parts["test"]
    heavy_pt = heavy_gbm.predict(heavy_test)
    heavy_gauss_rad = np.std(heavy_cal_y - heavy_cal_pt) * 1.645
    for method, low, high in (
        ("gaussian", heavy_pt - heavy_gauss_rad, heavy_pt + heavy_gauss_rad),
        ("split", *heavy_split.predict(heavy_pt, 0.90)),
        ("normalized", *heavy_norm.predict(heavy_test, heavy_pt, 0.90)),
    ):
        records.append(("heavy_tail", _evaluate(method, heavy_test, heavy_pt, low, high, config["curve"], 0.90)))

    test_point = gbm.predict(test_frame)
    test_y = test_frame.true_spread_bps.to_numpy()
    s90_lo, s90_hi = split.predict(test_point, 0.90)
    n90_lo, n90_hi = normalized.predict(test_frame, test_point, 0.90)
    boot_cis = {
        "split": issuer_bootstrap_ci(test_frame, test_y, s90_lo, s90_hi, int(config["seed"])),
        "normalized": issuer_bootstrap_ci(test_frame, test_y, n90_lo, n90_hi, int(config["seed"])),
    }
    reliability_rows = []
    for level in config["conformal"]["coverage_levels"]:
        lvl = float(level)
        s_lo, s_hi = split.predict(test_point, lvl)
        n_lo, n_hi = normalized.predict(test_frame, test_point, lvl)
        reliability_rows.append({
            "nominal": lvl,
            "split_cov": coverage(test_y, s_lo, s_hi),
            "split_width": mean_width(s_lo, s_hi),
            "norm_cov": coverage(test_y, n_lo, n_hi),
            "norm_width": mean_width(n_lo, n_hi),
        })

    bench_stats = benchmark(gbm.predict, test_frame)
    _write_report(records, reliability_rows, baseline_metrics, boot_cis, bench_stats, time.perf_counter() - started, config)
    print(Path("results/metrics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
