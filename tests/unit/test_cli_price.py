"""CLI single-bond price command contract."""

import json
from pathlib import Path
import subprocess
import sys

import yaml


def test_cli_price_command_prints_interval_and_drivers(tmp_path: Path) -> None:
    root = Path(__file__).parents[2]
    cfg = yaml.safe_load((root / "config/default.yaml").read_text(encoding="utf-8"))
    cfg["data"]["n_issuers"] = 24
    cfg["data"]["bonds_per_issuer_min"] = 3
    cfg["data"]["bonds_per_issuer_max"] = 5
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    bond_path = tmp_path / "bond.json"
    bond_path.write_text(
        json.dumps({"sector": "industrials", "rating": "BBB", "coupon": 0.08, "maturity_years": 6.5, "liquidity_score": 0.35}),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, "-m", "yubi_p2.cli", "price", "--config", str(cfg_path), "--bond", str(bond_path), "--coverage", "0.90"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["coverage_level"] == 0.90
    p_lo, p_hi = payload["price_interval"]
    assert 0 < p_lo <= payload["point_price"] <= p_hi
    s_lo, s_hi = payload["spread_interval_bps"]
    assert s_lo <= payload["point_spread_bps"] <= s_hi
    assert len(payload["top_drivers"]) >= 1
