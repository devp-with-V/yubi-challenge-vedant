"""Synthetic illiquid-bond universe with known, heteroscedastic ground truth."""

from collections.abc import Mapping
from pathlib import Path
import json

import numpy as np
import pandas as pd

from yubi_p2.pricing.cashflows import modified_duration_from_spread, price_from_spread

REQUIRED_COLUMNS = {
    "bond_id", "issuer_id", "sector", "rating", "coupon", "maturity_years",
    "modified_duration", "issue_size", "seniority", "secured",
    "days_since_last_trade", "n_trades_90d", "bid_ask_proxy", "liquidity_score",
    "observed_price", "true_spread_bps", "true_price",
}

_RATING_BPS = {"AAA": 45.0, "AA": 75.0, "A": 120.0, "BBB": 185.0, "BB": 300.0}
_SECTOR_BPS = {"financials": 0.0, "utilities": 10.0, "industrials": 22.0, "real_estate": 50.0}
_SENIORITY_BPS = {"senior": 0.0, "subordinated": 55.0}


def _derived_stats(path: str) -> dict[str, float]:
    candidate = Path(path)
    if not candidate.is_file():
        return {}
    with candidate.open(encoding="utf-8") as handle:
        value = json.load(handle)
    return {str(k): float(v) for k, v in value.items() if isinstance(v, (int, float))}


def generate_universe(
    config: Mapping[str, object], *, shifted: bool = False, heavy_tailed: bool = False
) -> pd.DataFrame:
    """Generate a deterministic bond universe, optionally with shift or heavy-tailed residuals."""
    seed = int(config["seed"]) + (1 if shifted else 0) + (2 if heavy_tailed else 0)
    rng = np.random.default_rng(seed)
    data = config["data"]
    generator = config["generator"]
    curve = config["curve"]
    stress = config.get("stress", {}) if isinstance(config.get("stress", {}), Mapping) else {}
    tail_df = float(stress.get("heavy_tail_df", 3.0))
    tail_scale = float(stress.get("heavy_tail_scale", 1.0))
    if not isinstance(data, Mapping) or not isinstance(generator, Mapping) or not isinstance(curve, Mapping):
        raise ValueError("data, generator, and curve sections must be mappings")
    stats = _derived_stats(str(data["bse_stats_path"]))
    zero_turnover = stats.get("zero_turnover_share", 0.15)
    stale_rate = max(float(data["stale_price_rate"]), zero_turnover)
    sectors = list(_SECTOR_BPS) + (["infrastructure"] if shifted else [])
    rows: list[dict[str, object]] = []
    for issuer_number in range(int(data["n_issuers"])):
        issuer = f"ISS{issuer_number:04d}"
        if heavy_tailed:
            issuer_effect = float(rng.standard_t(tail_df) * float(generator["issuer_effect_std_bps"]) * tail_scale)
        else:
            issuer_effect = float(rng.normal(0.0, float(generator["issuer_effect_std_bps"])))
        bonds = int(rng.integers(int(data["bonds_per_issuer_min"]), int(data["bonds_per_issuer_max"]) + 1))
        for local in range(bonds):
            rating = str(rng.choice(list(_RATING_BPS)))
            sector = str(rng.choice(sectors))
            maturity = float(rng.uniform(0.25, 15.0))
            coupon = float(rng.uniform(0.035, 0.105))
            liquidity = float(rng.beta(2.2, 2.0))
            n_trades = int(rng.poisson(2.0 + 12.0 * liquidity))
            days = float(np.clip(rng.gamma(2.0, 10.0) * (1.3 - liquidity), 0.0, 180.0))
            seniority = str(rng.choice(list(_SENIORITY_BPS), p=[0.78, 0.22]))
            secured = bool(rng.random() < 0.67)
            base_sector = _SECTOR_BPS.get(sector, 35.0)
            idio = (
                float(rng.standard_t(tail_df) * float(generator["idiosyncratic_std_bps"]) * tail_scale)
                if heavy_tailed
                else float(rng.normal(0.0, float(generator["idiosyncratic_std_bps"])))
            )
            spread = (_RATING_BPS[rating] + base_sector + _SENIORITY_BPS[seniority]
                      + 3.0 * maturity + issuer_effect - (9.0 if secured else 0.0) + idio)
            if shifted:
                spread += 65.0 + 1.5 * maturity
            true_price = price_from_spread(coupon, maturity, spread, curve)
            noise_std = (4.0 + float(generator["illiquidity_noise_bps"]) * (1.0 - liquidity)
                         + float(generator["maturity_noise_bps_per_year"]) * maturity)
            observed_spread = spread + rng.normal(0.0, noise_std)
            if rng.random() < float(data["outlier_rate"]):
                observed_spread += rng.standard_t(df=3) * noise_std * 3.0
            observed_price: float | None = price_from_spread(coupon, maturity, observed_spread, curve)
            if rng.random() < stale_rate * (1.0 - 0.5 * liquidity):
                observed_price = price_from_spread(coupon, maturity, spread - rng.normal(12.0, noise_std), curve)
            if rng.random() < float(data["missing_observed_price_rate"]):
                observed_price = None
            rows.append({
                "bond_id": f"{issuer}-{local:02d}", "issuer_id": issuer, "sector": sector,
                "rating": rating, "coupon": coupon, "maturity_years": maturity,
                "modified_duration": modified_duration_from_spread(coupon, maturity, spread, curve),
                "issue_size": float(rng.lognormal(6.5, 0.7)), "seniority": seniority,
                "secured": secured, "days_since_last_trade": days, "n_trades_90d": n_trades,
                "bid_ask_proxy": float(0.1 + (1.0 - liquidity) * 1.8 + maturity * 0.02),
                "liquidity_score": liquidity, "observed_price": observed_price,
                "true_spread_bps": spread, "true_price": true_price,
            })
    return pd.DataFrame(rows)
