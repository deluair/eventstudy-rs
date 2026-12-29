#!/usr/bin/env python3
"""Deterministic empirical-anchored data generator for eventstudy-rs benchmarks.

Generates two standalone unified panel CSVs (seed = 42) into benchmarks/data/:
  1. parity.csv — 200 corporate events across 400 real Cboe VIX trading dates
                  (2007-09-04 to ~2009-04, covering the 2008 GFC), clustered on
                  10 high-stress dates, using 200 real FDIC-insured institutions
                  and real Shiller 10Y Treasury yields for Rf.
  2. scale.csv  — 10,000 corporate events across 2,500 real Cboe VIX trading dates
                  (2007-01-03 to 2016-12-05), clustered on 50 crisis/VIX-spike
                  dates weighted by FinObservatory global banking-crisis counts,
                  across 200 real FDIC-insured institutions (200 x 50 = 10,000).

Schema matches eventstudy-cli `load_unified_panel_csv` directly:
  date,security_id,return,rf,mkt_rf,smb,hml,rmw,cma,umd,event_id,is_event,weight
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_REAL_DATA_DIR = Path("/tmp/rust-econ-fleet/real_data")

EST_START = -250
EST_END = -11
EV_START = -5
EV_END = 5


def load_real_anchors(real_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load real VIX calendar, global crisis counts, FDIC banks, and Shiller rates."""
    vix_path = real_dir / "cboe_vix_real.csv"
    crises_path = real_dir / "crises_events_real.csv"
    fdic_path = real_dir / "fdic_call_reports_real.csv"
    shiller_path = real_dir / "shiller_ie_real.csv"

    vix_df = pd.read_csv(vix_path, usecols=["date", "index_name", "close"])
    vix = (
        vix_df[vix_df["index_name"] == "VIX"]
        .dropna(subset=["date", "close"])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    crises = pd.read_csv(
        crises_path, usecols=["year", "crisis_type", "agreeing_sources"]
    )
    banking_crises = crises[crises["crisis_type"] == "banking"].copy()
    banking_crises["agreeing_sources"] = banking_crises["agreeing_sources"].fillna(1).astype(float)
    annual_crisis = (
        banking_crises.groupby("year", as_index=False)["agreeing_sources"]
        .sum()
        .rename(columns={"agreeing_sources": "crisis_intensity"})
    )

    fdic_df = pd.read_csv(
        fdic_path, usecols=["fdic_cert", "total_assets", "report_date"]
    )
    fdic_banks = (
        fdic_df.dropna(subset=["fdic_cert", "total_assets"])
        .query("total_assets > 0")
        .groupby("fdic_cert", as_index=False)["total_assets"]
        .median()
        .sort_values("fdic_cert")
        .reset_index(drop=True)
    )

    shiller = pd.read_csv(shiller_path, usecols=["year", "month", "long_rate_gs10"])
    shiller = shiller.dropna(subset=["year", "month", "long_rate_gs10"]).copy()
    shiller["year"] = shiller["year"].astype(int)
    shiller["month"] = shiller["month"].astype(int)
    shiller = shiller.drop_duplicates(subset=["year", "month"]).reset_index(drop=True)

    return vix, annual_crisis, fdic_banks, shiller


def select_event_days(
    vix_slice: pd.DataFrame,
    annual_crisis: pd.DataFrame,
    n_clusters: int,
    min_spacing: int,
    min_day: int,
    max_day: int,
) -> list[int]:
    """Select high-stress trading days weighted by real VIX & banking crisis intensity."""
    df = vix_slice.copy()
    df["day_idx"] = np.arange(len(df))
    df["year"] = df["date"].str.slice(0, 4).astype(int)
    df = df.merge(annual_crisis, on="year", how="left")
    df["crisis_intensity"] = df["crisis_intensity"].fillna(1.0)

    # Normalize annual crisis intensity to [0.5, 2.0] weighting multiplier.
    c_min = df["crisis_intensity"].min()
    c_max = df["crisis_intensity"].max()
    if c_max > c_min:
        mult = 0.5 + 1.5 * (df["crisis_intensity"] - c_min) / (c_max - c_min)
    else:
        mult = 1.0
    df["stress_score"] = df["close"] * mult

    cand = df[(df["day_idx"] >= min_day) & (df["day_idx"] <= max_day)].sort_values(
        ["stress_score", "day_idx"], ascending=[False, True]
    )
    cand_indices = cand["day_idx"].to_numpy()

    selected: list[int] = []
    spacing = min_spacing
    while len(selected) < n_clusters and spacing >= 1:
        for idx in cand_indices:
            ii = int(idx)
            if ii in selected:
                continue
            if all(abs(ii - s) >= spacing for s in selected):
                selected.append(ii)
                if len(selected) == n_clusters:
                    break
        spacing -= 1

    if len(selected) != n_clusters:
        raise RuntimeError(f"Could only select {len(selected)} of {n_clusters} event days")

    selected.sort()
    return selected


def build_rf_series(dates: pd.Series, shiller: pd.DataFrame) -> np.ndarray:
    """Map monthly real Shiller 10Y Treasury yield (%) to daily simple risk-free rate."""
    tmp = pd.DataFrame({"date": dates.to_numpy()})
    tmp["year"] = tmp["date"].str.slice(0, 4).astype(int)
    tmp["month"] = tmp["date"].str.slice(5, 7).astype(int)
    merged = tmp.merge(shiller, on=["year", "month"], how="left")
    rates = merged["long_rate_gs10"].ffill().bfill().to_numpy(dtype=np.float64)
    # Convert annualized percentage yield to daily compounded rate.
    rf = np.power(1.0 + np.maximum(rates, 0.0) / 100.0, 1.0 / 252.0) - 1.0
    return rf


def generate_dataset(
    name: str,
    vix_slice: pd.DataFrame,
    annual_crisis: pd.DataFrame,
    fdic_banks: pd.DataFrame,
    shiller: pd.DataFrame,
    n_securities: int,
    n_clusters: int,
    min_spacing: int,
    events_per_cluster: int,
    rng: np.random.Generator,
    float_fmt: str,
    out_path: Path,
) -> dict:
    """Generate a single deterministic FF5 corporate finance event-study unified CSV."""
    t_days = len(vix_slice)
    dates = vix_slice["date"].reset_index(drop=True)
    vix_close = vix_slice["close"].to_numpy(dtype=np.float64)

    min_ev_day = abs(EST_START) + 5
    max_ev_day = t_days - EV_END - 5
    event_day_indices = select_event_days(
        vix_slice, annual_crisis, n_clusters, min_spacing, min_ev_day, max_ev_day
    )

    # Sample real FDIC bank institutions deterministically.
    bank_pos = np.sort(rng.choice(len(fdic_banks), size=n_securities, replace=False))
    chosen_banks = fdic_banks.iloc[bank_pos].reset_index(drop=True)
    sec_ids = [f"FDIC_{int(c)}" for c in chosen_banks["fdic_cert"].to_numpy()]
    # Bank size weights in $ millions (from real FDIC total_assets in $ thousands).
    bank_weights = chosen_banks["total_assets"].to_numpy(dtype=np.float64) / 1000.0

    # Real Shiller risk-free rate anchor.
    rf = build_rf_series(dates, shiller)

    # VIX-anchored heteroskedastic daily FF5 + UMD factor innovations.
    # Daily market volatility tracks real Cboe VIX / (100 * sqrt(252)).
    mkt_sigma = np.clip(vix_close / (100.0 * np.sqrt(252.0)), 0.005, 0.06)
    mkt_rf = 0.0003 + mkt_sigma * rng.standard_normal(t_days)
    vol_scale = mkt_sigma / np.median(mkt_sigma)
    smb = 0.0001 + 0.0055 * vol_scale * rng.standard_normal(t_days)
    hml_raw = rng.standard_normal(t_days)
    hml = 0.00015 + 0.0058 * vol_scale * hml_raw
    rmw = 0.00012 + 0.0040 * vol_scale * rng.standard_normal(t_days)
    # Realistic FF5 correlation between HML and CMA (~0.55) to test QR numerical stability.
    cma = 0.00008 + 0.0042 * vol_scale * (0.55 * hml_raw + np.sqrt(1.0 - 0.55**2) * rng.standard_normal(t_days))
    umd = 0.00025 + 0.0068 * vol_scale * rng.standard_normal(t_days)

    # Factor matrix X (T x 6): [1, mkt_rf, smb, hml, rmw, cma]
    X_ff5 = np.column_stack([np.ones(t_days), mkt_rf, smb, hml, rmw, cma])

    # Common banking-sector residual shock induces cross-sectional correlation (rho ~= 0.25)
    # so Kolari-Pynnonen (2010) adjustment materially adjusts BMP/Patell inference.
    common_shock = rng.standard_normal(t_days)
    rho = 0.25
    rho_sqrt = np.sqrt(rho)
    idio_sqrt = np.sqrt(1.0 - rho)

    # Bank-specific FF5 true loadings and idiosyncratic residual volatilities.
    alpha = rng.normal(0.0, 0.00015, size=n_securities)
    b_mkt = rng.uniform(0.75, 1.45, size=n_securities)
    b_smb = rng.uniform(-0.35, 0.65, size=n_securities)
    b_hml = rng.uniform(0.05, 0.95, size=n_securities)
    b_rmw = rng.uniform(-0.30, 0.45, size=n_securities)
    b_cma = rng.uniform(-0.30, 0.45, size=n_securities)
    sigma_i = rng.uniform(0.010, 0.022, size=n_securities)

    B = np.column_stack([alpha, b_mkt, b_smb, b_hml, b_rmw, b_cma])  # (S, 6)
    expected_excess = B @ X_ff5.T  # (S, T)
    idio = rng.standard_normal((n_securities, t_days))
    eps = sigma_i[:, None] * (rho_sqrt * common_shock[None, :] + idio_sqrt * idio)
    returns = rf[None, :] + expected_excess + eps

    # Assign events across clusters.
    is_event = np.zeros((n_securities, t_days), dtype=np.int8)
    event_id_grid = np.full((n_securities, t_days), "", dtype=object)

    ev_counter = 0
    event_records: list[tuple[int, int, str]] = []
    if events_per_cluster == n_securities:
        for ev_day in event_day_indices:
            for s_idx in range(n_securities):
                ev_counter += 1
                eid = f"EVT_{ev_counter:05d}"
                is_event[s_idx, ev_day] = 1
                event_id_grid[s_idx, ev_day] = eid
                event_records.append((s_idx, ev_day, eid))
    else:
        # Partition securities cleanly across clusters (no repeat firm in parity set).
        if n_clusters * events_per_cluster > n_securities:
            raise ValueError("n_clusters * events_per_cluster exceeds n_securities")
        perm = rng.permutation(n_securities)
        cursor = 0
        for ev_day in event_day_indices:
            for _ in range(events_per_cluster):
                s_idx = int(perm[cursor])
                cursor += 1
                ev_counter += 1
                eid = f"EVT_{ev_counter:05d}"
                is_event[s_idx, ev_day] = 1
                event_id_grid[s_idx, ev_day] = eid
                event_records.append((s_idx, ev_day, eid))

    # Inject banking-crisis announcement distress shocks + event-induced variance increase
    # so Patell Z, BMP t, KP-BMP t, Corrado Rank Z, and Cowan GSign Z all show clear behavior.
    for s_idx, ev_day, _ in event_records:
        returns[s_idx, ev_day] += rng.normal(-0.020, 0.012)
        if ev_day - 1 >= 0:
            returns[s_idx, ev_day - 1] += rng.normal(-0.005, 0.006)
        if ev_day + 1 < t_days:
            returns[s_idx, ev_day + 1] += rng.normal(-0.004, 0.006)

    # Guard against unrealistic total wipeouts below -0.95.
    returns = np.maximum(returns, -0.95)

    # Verify finite values across all numeric arrays.
    for arr_name, arr in [
        ("returns", returns),
        ("rf", rf),
        ("mkt_rf", mkt_rf),
        ("smb", smb),
        ("hml", hml),
        ("rmw", rmw),
        ("cma", cma),
        ("umd", umd),
        ("weight", bank_weights),
    ]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values generated in {arr_name} for {name}")

    # Build unified long DataFrame in security-major, date-ascending order.
    total_rows = n_securities * t_days
    df = pd.DataFrame(
        {
            "date": np.tile(dates.to_numpy(), n_securities),
            "security_id": np.repeat(np.array(sec_ids, dtype=object), t_days),
            "return": returns.ravel(order="C"),
            "rf": np.tile(rf, n_securities),
            "mkt_rf": np.tile(mkt_rf, n_securities),
            "smb": np.tile(smb, n_securities),
            "hml": np.tile(hml, n_securities),
            "rmw": np.tile(rmw, n_securities),
            "cma": np.tile(cma, n_securities),
            "umd": np.tile(umd, n_securities),
            "event_id": event_id_grid.ravel(order="C"),
            "is_event": is_event.ravel(order="C"),
            "weight": np.repeat(bank_weights, t_days),
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format=float_fmt)
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)

    return {
        "dataset": name,
        "path": str(out_path),
        "rows": int(total_rows),
        "n_securities": int(n_securities),
        "n_days": int(t_days),
        "n_events": len(event_records),
        "n_clusters": int(n_clusters),
        "events_per_cluster": int(events_per_cluster),
        "date_start": str(dates.iloc[0]),
        "date_end": str(dates.iloc[-1]),
        "event_dates": [str(dates.iloc[d]) for d in event_day_indices],
        "estimation_window": [EST_START, EST_END],
        "event_window": [EV_START, EV_END],
        "file_size_mb": round(size_mb, 3),
        "vix_min": round(float(vix_close.min()), 2),
        "vix_max": round(float(vix_close.max()), 2),
        "vix_mean": round(float(vix_close.mean()), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    real_dir = Path(os.environ.get("REAL_DATA_DIR", str(DEFAULT_REAL_DATA_DIR)))
    vix, annual_crisis, fdic_banks, shiller = load_real_anchors(real_dir)

    rng = np.random.default_rng(SEED)

    # Parity dataset: 200 events across 400 real VIX trading dates (2007-09-04 -> ~2009-04,
    # spanning Bear Stearns, Lehman Brothers, and peak 2008 GFC banking distress).
    vix_parity = vix[vix["date"] >= "2007-09-04"].head(400).reset_index(drop=True)
    parity_meta = generate_dataset(
        name="parity",
        vix_slice=vix_parity,
        annual_crisis=annual_crisis,
        fdic_banks=fdic_banks,
        shiller=shiller,
        n_securities=200,
        n_clusters=10,
        min_spacing=5,
        events_per_cluster=20,
        rng=rng,
        float_fmt="%.16g",
        out_path=DATA_DIR / "parity.csv",
    )

    # Scale dataset: 10,000 events across 2,500 real VIX trading dates (2007-01-03 -> 2016-12-05),
    # 200 real FDIC banks x 50 banking-crisis/VIX-spike event dates = 10,000 events.
    vix_scale = vix[vix["date"] >= "2007-01-01"].head(2500).reset_index(drop=True)
    scale_meta = generate_dataset(
        name="scale",
        vix_slice=vix_scale,
        annual_crisis=annual_crisis,
        fdic_banks=fdic_banks,
        shiller=shiller,
        n_securities=200,
        n_clusters=50,
        min_spacing=25,
        events_per_cluster=200,
        rng=rng,
        float_fmt="%.15g",
        out_path=DATA_DIR / "scale.csv",
    )

    elapsed_s = time.perf_counter() - t0
    meta = {
        "seed": SEED,
        "real_data_dir": str(real_dir),
        "sources": {
            "cboe_vix_real.csv": {"vix_trading_days_total": len(vix)},
            "crises_events_real.csv": {"annual_banking_years": len(annual_crisis)},
            "fdic_call_reports_real.csv": {"unique_positive_asset_certs": len(fdic_banks)},
            "shiller_ie_real.csv": {"monthly_gs10_rows": len(shiller)},
        },
        "dgp": {
            "model": "ff5",
            "factor_corr_hml_cma": 0.55,
            "residual_cross_correlation_rho": 0.25,
            "event_shock_tau0_mean_sd": [-0.020, 0.012],
            "event_shock_taum1_mean_sd": [-0.005, 0.006],
            "event_shock_taup1_mean_sd": [-0.004, 0.006],
        },
        "parity": parity_meta,
        "scale": scale_meta,
        "elapsed_s": round(elapsed_s, 3),
    }

    meta_path = DATA_DIR / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
