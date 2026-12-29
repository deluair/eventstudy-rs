#!/usr/bin/env python3
"""Parity & speedup comparison runner between Rust release CLI and Python oracle.

Runs:
  1. Rust `eventstudy parity --input benchmarks/data/parity.csv`
  2. Rust `eventstudy bench --input benchmarks/data/scale.csv --runs 3`
  3. `benchmarks/bench_python.py` on both datasets (re-using fresh run)

Verifies `max_abs_diff <= 1e-10` on CAR, CAAR, Patell Z, BMP t, KP Patell Z,
KP BMP t, Corrado rank Z, Cowan generalized sign Z, cross-sectional t, CDA t,
BHAR skewness-adjusted t, per-event OLS parameters, daily aggregates, and
Calendar-Time Portfolio Alpha (Newey-West HAC).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARITY_CSV = REPO_ROOT / "benchmarks" / "data" / "parity.csv"
DEFAULT_SCALE_CSV = REPO_ROOT / "benchmarks" / "data" / "scale.csv"
DEFAULT_TOL = 1e-10


def locate_rust_bin() -> Path:
    candidates = []
    if os.environ.get("CARGO_TARGET_DIR"):
        candidates.append(Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "eventstudy")
    candidates.append(REPO_ROOT / "target" / "release" / "eventstudy")
    for p in candidates:
        if p.exists() and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError(
        f"Compiled Rust release binary not found in {[str(c) for c in candidates]}"
    )


def run_cmd_with_rss(cmd: list[str]) -> tuple[dict, float, float]:
    """Run subprocess, parse JSON stdout, and return (json_obj, wall_ms, child_peak_rss_mb)."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_raw = max(after, before)
    rss_mb = float(rss_raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss_raw) / 1024.0
    return json.loads(proc.stdout), wall_ms, rss_mb


def abs_diff(a: float, b: float) -> float:
    return abs(float(a) - float(b))


def rel_diff(a: float, b: float) -> float:
    denom = max(abs(float(a)), abs(float(b)), 1e-300)
    return abs(float(a) - float(b)) / denom


def compare_parity_dataset(rust_p: dict, py_p: dict, tol: float) -> tuple[dict, bool]:
    """Compare every headline, daily, BHAR, calendar-time, and per-event value."""
    headline_keys = [
        "caar",
        "sum_of_aar",
        "car_std_dev",
        "cross_sectional_t",
        "cda_t",
        "patell_z",
        "bmp_t",
        "kp_patell_z",
        "kp_bmp_t",
        "kp_mean_correlation",
        "kp_patell_vif",
        "kp_bmp_adjustment_factor",
        "corrado_rank_z",
        "cowan_gsign_z",
        "mean_bhar",
        "bhar_t_sa",
    ]

    headline_diffs = {k: abs_diff(rust_p[k], py_p[k]) for k in headline_keys}

    # P-value and diagnostic checks.
    pval_diffs = {
        "cross_sectional_p": abs_diff(rust_p["tests"]["cross_sectional_t"]["p_value"], py_p["cross_sectional_p"]),
        "cda_p": abs_diff(rust_p["tests"]["cda_t"]["p_value"], py_p["cda_p"]),
        "patell_p": abs_diff(rust_p["tests"]["patell_z"]["p_value"], py_p["patell_p"]),
        "bmp_p": abs_diff(rust_p["tests"]["bmp_t"]["p_value"], py_p["bmp_p"]),
        "kp_patell_p": abs_diff(rust_p["tests"]["kp_patell_z"]["p_value"], py_p["kp_patell_p"]),
        "kp_bmp_p": abs_diff(rust_p["tests"]["kp_bmp_t"]["p_value"], py_p["kp_bmp_p"]),
        "corrado_rank_p": abs_diff(rust_p["tests"]["corrado_rank_z"]["p_value"], py_p["corrado_rank_p"]),
        "cowan_gsign_p": abs_diff(rust_p["tests"]["cowan_gsign_z"]["p_value"], py_p["cowan_gsign_p"]),
        "cowan_exact_binomial_p": abs_diff(
            rust_p["tests"]["cowan_exact_binomial_p"],
            py_p["cowan_exact_binomial_p"],
        ),
        "corrado_rank_std_dev": abs_diff(rust_p["tests"]["corrado_rank_std_dev"], py_p["corrado_rank_std_dev"]),
        "cowan_estimation_positive_fraction": abs_diff(
            rust_p["tests"]["cowan_estimation_positive_fraction"],
            py_p["cowan_estimation_positive_fraction"],
        ),
    }

    # Relative error checks on all p-values (catches fixed-point truncation on tiny p-values).
    pval_rel_diffs = {
        "cross_sectional_p": rel_diff(rust_p["tests"]["cross_sectional_t"]["p_value"], py_p["cross_sectional_p"]),
        "cda_p": rel_diff(rust_p["tests"]["cda_t"]["p_value"], py_p["cda_p"]),
        "patell_p": rel_diff(rust_p["tests"]["patell_z"]["p_value"], py_p["patell_p"]),
        "bmp_p": rel_diff(rust_p["tests"]["bmp_t"]["p_value"], py_p["bmp_p"]),
        "kp_patell_p": rel_diff(rust_p["tests"]["kp_patell_z"]["p_value"], py_p["kp_patell_p"]),
        "kp_bmp_p": rel_diff(rust_p["tests"]["kp_bmp_t"]["p_value"], py_p["kp_bmp_p"]),
        "corrado_rank_p": rel_diff(rust_p["tests"]["corrado_rank_z"]["p_value"], py_p["corrado_rank_p"]),
        "cowan_gsign_p": rel_diff(rust_p["tests"]["cowan_gsign_z"]["p_value"], py_p["cowan_gsign_p"]),
        "cowan_exact_binomial_p": rel_diff(
            rust_p["tests"]["cowan_exact_binomial_p"],
            py_p["cowan_exact_binomial_p"],
        ),
        "bhar_p_parametric": rel_diff(
            rust_p["bhar"]["p_value_parametric"],
            py_p["bhar"]["p_value_parametric"],
        ),
    }

    # BHAR analytical fields (bootstrap p-value uses different RNG streams so reported separately).
    bhar_keys = [
        "mean_bhar",
        "median_bhar",
        "std_bhar",
        "skewness",
        "t_unadjusted",
        "t_skewness_adjusted",
        "p_value_parametric",
    ]
    bhar_diffs = {k: abs_diff(rust_p["bhar"][k], py_p["bhar"][k]) for k in bhar_keys}

    # Daily aggregates and daily test stats.
    daily_fields = [
        "aar",
        "cumulative_aar",
        "cross_sectional_std",
        "mean_sar",
        "patell_z",
        "bmp_t",
        "kp_patell_z",
        "kp_bmp_t",
        "corrado_rank_z",
        "cowan_gsign_z",
    ]
    rust_daily = {d["tau"]: d for d in rust_p["daily"]}
    py_daily = {d["tau"]: d for d in py_p["daily"]}
    daily_max_diffs = {
        f: max(abs_diff(rust_daily[t][f], py_daily[t][f]) for t in rust_daily)
        for f in daily_fields
    }

    # Per-event OLS, CAR, SCAR, and BHAR parity matched by event_id.
    rust_ev = {e["event_id"]: e for e in rust_p["events"]}
    py_ev = {e["event_id"]: e for e in py_p["events"]}
    if set(rust_ev.keys()) != set(py_ev.keys()):
        raise RuntimeError(
            f"Event ID mismatch: rust={len(rust_ev)} py={len(py_ev)}"
        )
    ev_scalar_fields = [
        "sigma",
        "sigma_sq",
        "sse",
        "r_squared",
        "adj_r_squared",
        "car",
        "car_variance_factor",
        "car_std_error",
        "scar",
        "bhar",
    ]
    ev_max_diffs = {
        f: max(abs_diff(rust_ev[eid][f], py_ev[eid][f]) for eid in rust_ev)
        for f in ev_scalar_fields
    }
    ev_max_diffs["betas"] = max(
        abs_diff(a, b)
        for eid in rust_ev
        for a, b in zip(rust_ev[eid]["betas"], py_ev[eid]["betas"])
    )
    ev_max_diffs["beta_std_errors"] = max(
        abs_diff(a, b)
        for eid in rust_ev
        for a, b in zip(rust_ev[eid]["beta_std_errors"], py_ev[eid]["beta_std_errors"])
    )

    # Calendar-Time Portfolio Alpha (Newey-West HAC).
    ct_diffs = {}
    if rust_p["calendar_time"] is not None and py_p["calendar_time"] is not None:
        rc, pc = rust_p["calendar_time"], py_p["calendar_time"]
        for k in ["alpha", "alpha_se", "alpha_t", "p_value", "r_squared", "adj_r_squared"]:
            ct_diffs[k] = abs_diff(rc[k], pc[k])
        ct_diffs["coefficients"] = max(abs_diff(a, b) for a, b in zip(rc["coefficients"], pc["coefficients"]))
        ct_diffs["std_errors"] = max(abs_diff(a, b) for a, b in zip(rc["std_errors"], pc["std_errors"]))
        ct_diffs["t_stats"] = max(abs_diff(a, b) for a, b in zip(rc["t_stats"], pc["t_stats"]))
    else:
        ct_diffs["missing"] = 1.0

    all_diffs = []
    for grp in (headline_diffs, pval_diffs, bhar_diffs, daily_max_diffs, ev_max_diffs, ct_diffs):
        all_diffs.extend(grp.values())
    max_overall = max(all_diffs)
    max_pval_rel = max(pval_rel_diffs.values())
    passed = (max_overall <= tol) and (max_pval_rel <= tol)

    report = {
        "n_events": rust_p["n_included"],
        "tolerance": tol,
        "pass": passed,
        "max_abs_diff_overall": max_overall,
        "max_pvalue_rel_diff": max_pval_rel,
        "kp_dense_vs_cohort_diff_py": py_p.get("kp_dense_vs_cohort_diff"),
        "headline_abs_diff": headline_diffs,
        "pvalue_diag_abs_diff": pval_diffs,
        "pvalue_rel_diff": pval_rel_diffs,
        "bhar_abs_diff": bhar_diffs,
        "bhar_bootstrap_p_rust": rust_p["bhar"]["p_value_bootstrap"],
        "bhar_bootstrap_p_py": py_p["bhar"]["p_value_bootstrap"],
        "daily_max_abs_diff": daily_max_diffs,
        "per_event_max_abs_diff": ev_max_diffs,
        "calendar_time_abs_diff": ct_diffs,
    }
    return report, passed


def compare_scale_dataset(rust_s: dict, py_s: dict, tol: float) -> tuple[dict, bool]:
    """Compare headline estimates at 10,000-event scale."""
    keys = [
        "caar",
        "cross_sectional_t",
        "cda_t",
        "patell_z",
        "bmp_t",
        "kp_patell_z",
        "kp_bmp_t",
        "kp_mean_correlation",
        "corrado_rank_z",
        "cowan_gsign_z",
        "mean_bhar",
        "bhar_t_sa",
    ]
    diffs = {k: abs_diff(rust_s[k], py_s[k]) for k in keys}
    max_diff = max(diffs.values())
    return {
        "n_events": rust_s["n_included"],
        "tolerance": tol,
        "pass": max_diff <= tol,
        "max_abs_diff_overall": max_diff,
        "headline_abs_diff": diffs,
    }, (max_diff <= tol)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust release CLI vs Python oracle")
    parser.add_argument("--parity-csv", type=Path, default=DEFAULT_PARITY_CSV)
    parser.add_argument("--scale-csv", type=Path, default=DEFAULT_SCALE_CSV)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--bhar-reps", type=int, default=2000)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    args = parser.parse_args()

    rust_bin = locate_rust_bin()
    py_exe = os.environ.get("BENCH_PY", sys.executable)

    # 1. Run Python oracle once for both datasets.
    py_results_path = REPO_ROOT / "benchmarks" / "python_results.json"
    subprocess.run(
        [
            py_exe,
            str(REPO_ROOT / "benchmarks" / "bench_python.py"),
            "--parity-csv",
            str(args.parity_csv),
            "--scale-csv",
            str(args.scale_csv),
            "--runs",
            str(args.runs),
            "--bhar-reps",
            str(args.bhar_reps),
            "--output",
            str(py_results_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    py_all = json.loads(py_results_path.read_text(encoding="utf-8"))

    # 2. Run Rust release CLI on parity.csv.
    rust_parity, rust_parity_wall_ms, _ = run_cmd_with_rss(
        [str(rust_bin), "parity", "--input", str(args.parity_csv)]
    )

    # 3. Run Rust release CLI on scale.csv (measure RSS in isolated subprocess call).
    rss_helper_code = (
        "import json, resource, subprocess, sys, time;"
        "cmd = sys.argv[1:];"
        "t0 = time.perf_counter();"
        "p = subprocess.run(cmd, check=True, capture_output=True, text=True);"
        "wall = (time.perf_counter() - t0) * 1000.0;"
        "r = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss;"
        "rss = r / (1024.0 * 1024.0) if sys.platform == 'darwin' else r / 1024.0;"
        "print(json.dumps({'out': json.loads(p.stdout), 'wall_ms': wall, 'rss_mb': rss}))"
    )
    proc_s = subprocess.run(
        [
            py_exe,
            "-c",
            rss_helper_code,
            str(rust_bin),
            "bench",
            "--input",
            str(args.scale_csv),
            "--runs",
            str(args.runs),
            "--bhar-reps",
            str(args.bhar_reps),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    s_wrap = json.loads(proc_s.stdout)
    rust_scale = s_wrap["out"]
    rust_scale_wall_ms = s_wrap["wall_ms"]
    rust_scale_rss_mb = s_wrap["rss_mb"]

    parity_cmp, parity_ok = compare_parity_dataset(rust_parity, py_all["parity"], args.tol)
    scale_cmp, scale_ok = compare_scale_dataset(rust_scale, py_all["scale"], args.tol)

    # Optional cross-check against StataNow results if present on disk.
    stata_cmp = None
    stata_ok = True
    stata_path = REPO_ROOT / "benchmarks" / "stata_results.json"
    if stata_path.exists():
        st_all = json.loads(stata_path.read_text(encoding="utf-8"))
        st_p_cmp, st_p_ok = compare_parity_dataset(rust_parity, st_all["parity_metrics"], args.tol)
        st_s_cmp, st_s_ok = compare_scale_dataset(rust_scale, st_all["scale_metrics"], args.tol)
        stata_ok = st_p_ok and st_s_ok
        stata_cmp = {
            "pass": stata_ok,
            "parity_max_abs_diff": st_p_cmp["max_abs_diff_overall"],
            "parity_max_pvalue_rel_diff": st_p_cmp["max_pvalue_rel_diff"],
            "scale_max_abs_diff": st_s_cmp["max_abs_diff_overall"],
        }

    py_scale = py_all["scale"]
    speedup_compute = py_scale["median_ms"] / rust_scale["median_ms"]
    speedup_load = py_scale["load_ms"] / rust_scale["load_ms"]
    rust_total_ms = rust_scale["load_ms"] + rust_scale["median_ms"]
    speedup_total = py_scale["total_ms"] / rust_total_ms
    rss_ratio = py_scale["peak_rss_mb"] / rust_scale_rss_mb if rust_scale_rss_mb > 0 else None

    summary = {
        "rust_binary": str(rust_bin),
        "tolerance": args.tol,
        "all_pass": bool(parity_ok and scale_ok and stata_ok),
        "parity": parity_cmp,
        "scale_parity": scale_cmp,
        "stata_parity": stata_cmp,
        "benchmark_scale": {
            "n_events": rust_scale["n_included"],
            "n_days": rust_scale["n_days"],
            "n_securities": rust_scale["n_securities"],
            "rust_threads": rust_scale["threads"],
            "runs": args.runs,
            "bhar_bootstrap_reps": args.bhar_reps,
            "rust": {
                "load_ms": round(rust_scale["load_ms"], 3),
                "cold_compute_ms": round(rust_scale["cold_compute_ms"], 3),
                "median_compute_ms": round(rust_scale["median_ms"], 3),
                "min_compute_ms": round(rust_scale["min_ms"], 3),
                "max_compute_ms": round(rust_scale["max_ms"], 3),
                "total_load_plus_median_ms": round(rust_total_ms, 3),
                "wall_with_warm_runs_ms": round(rust_scale_wall_ms, 3),
                "events_per_sec": round(rust_scale["events_per_sec"], 1),
                "peak_rss_mb": round(rust_scale_rss_mb, 2),
            },
            "python": {
                "load_ms": round(py_scale["load_ms"], 3),
                "cold_compute_ms": round(py_scale["cold_compute_ms"], 3),
                "median_compute_ms": round(py_scale["median_ms"], 3),
                "min_compute_ms": round(py_scale["min_ms"], 3),
                "max_compute_ms": round(py_scale["max_ms"], 3),
                "total_load_plus_median_ms": round(py_scale["total_ms"], 3),
                "events_per_sec": round(py_scale["events_per_sec"], 1),
                "peak_rss_mb": round(py_scale["peak_rss_mb"], 2),
            },
            "speedup": {
                "compute_x": round(speedup_compute, 2),
                "load_x": round(speedup_load, 2),
                "total_x": round(speedup_total, 2),
                "python_vs_rust_rss_x": round(rss_ratio, 2) if rss_ratio is not None else None,
            },
        },
        "parity_timing": {
            "rust_load_ms": round(rust_parity["load_ms"], 3),
            "rust_compute_ms": round(rust_parity["compute_ms"], 3),
            "rust_wall_ms": round(rust_parity_wall_ms, 3),
            "python_load_ms": round(py_all["parity"]["load_ms"], 3),
            "python_compute_ms": round(py_all["parity"]["compute_ms"], 3),
        },
    }

    print(json.dumps(summary, indent=2))
    if not (parity_ok and scale_ok and stata_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
