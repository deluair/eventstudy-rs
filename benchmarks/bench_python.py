#!/usr/bin/env python3
"""Independent, vectorized Python benchmark & parity oracle for eventstudy-rs.

Implements the complete corporate finance event-study pipeline using NumPy, SciPy,
Pandas, and statsmodels:
  - FF5 / Carhart4 / FF3 / Market Model / Constant Mean / Market-Adjusted OLS
    (batched QR across events sharing complete estimation windows, lstsq fallback)
  - AR, CAR, AAR, CAAR, forecast-error variance factors C_tau and C_CAR, SAR, SCAR
  - Cross-Sectional t, Brown-Warner CDA t, Patell (1976) Z, BMP (1991) t
  - Kolari-Pynnonen (2010, RFS) exact residual correlation adjustment (both exact
    cohort-sum vectorization and explicit dense N x N pairwise matrix verification)
  - Corrado (1989) / Corrado-Zivney (1992) non-parametric rank test (average mid-ranks)
  - Cowan (1992) generalized sign test (normal Z + exact two-sided binomial p-value)
  - BHAR (log-space expm1/log1p + wipeout fallback), Lyon-Barber-Tsai (1999) t_sa,
    and vectorized deterministic bootstrap
  - Calendar-Time Portfolio Alpha (EW, OLS, Newey-West HAC via statsmodels)

Usage:
  python benchmarks/bench_python.py [--parity-csv PATH] [--scale-csv PATH] [--runs 3] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg as sp_linalg
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARITY_CSV = REPO_ROOT / "benchmarks" / "data" / "parity.csv"
DEFAULT_SCALE_CSV = REPO_ROOT / "benchmarks" / "data" / "scale.csv"
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "python_results.json"

EST_START = -250
EST_END = -11
EV_START = -5
EV_END = 5


def peak_rss_mb() -> float:
    """Return peak resident set size in MiB for the current Python process."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def load_unified_panel(csv_path: Path) -> dict:
    """Load unified panel CSV into sorted dense NumPy arrays matching eventstudy-cli."""
    t0 = time.perf_counter()
    df = pd.read_csv(
        csv_path,
        dtype={
            "date": str,
            "security_id": str,
            "event_id": str,
        },
        keep_default_na=True,
    )

    dates = np.sort(df["date"].dropna().unique())
    date_to_idx = {d: i for i, d in enumerate(dates)}
    n_days = len(dates)

    # Preserve first-seen security ordering like Rust's load_unified_panel_csv.
    sec_series = df["security_id"].dropna()
    sec_ids = pd.unique(sec_series).tolist()
    sec_to_idx = {s: i for i, s in enumerate(sec_ids)}
    n_sec = len(sec_ids)

    day_idx = df["date"].map(date_to_idx).to_numpy(dtype=np.int64)
    sec_idx = df["security_id"].map(sec_to_idx).to_numpy(dtype=np.int64)

    returns = np.full((n_sec, n_days), np.nan, dtype=np.float64)
    returns[sec_idx, day_idx] = df["return"].to_numpy(dtype=np.float64)

    def extract_factor(col: str) -> np.ndarray | None:
        if col not in df.columns:
            return None
        arr = np.full(n_days, np.nan, dtype=np.float64)
        vals = df[col].to_numpy(dtype=np.float64)
        # First finite value per date matches Rust's populate-if-nan convention.
        first_rows = df.drop_duplicates(subset=["date"], keep="first")
        f_idx = first_rows["date"].map(date_to_idx).to_numpy(dtype=np.int64)
        arr[f_idx] = first_rows[col].to_numpy(dtype=np.float64)
        if np.any(np.isnan(arr)):
            finite_mask = np.isfinite(vals)
            for d_i, v in zip(day_idx[finite_mask], vals[finite_mask]):
                if np.isnan(arr[d_i]):
                    arr[d_i] = v
        return arr

    factors = {
        "dates": dates,
        "rf": extract_factor("rf"),
        "mkt_rf": extract_factor("mkt_rf"),
        "smb": extract_factor("smb"),
        "hml": extract_factor("hml"),
        "rmw": extract_factor("rmw"),
        "cma": extract_factor("cma"),
        "umd": extract_factor("umd"),
    }

    ev_mask = df["is_event"].to_numpy() == 1
    ev_df = df.loc[ev_mask, ["event_id", "security_id", "date", "weight"]]
    ev_sec_idx = ev_df["security_id"].map(sec_to_idx).to_numpy(dtype=np.int64)
    ev_day_idx = ev_df["date"].map(date_to_idx).to_numpy(dtype=np.int64)
    ev_ids = ev_df["event_id"].astype(str).tolist()
    ev_weights = ev_df["weight"].to_numpy(dtype=np.float64) if "weight" in ev_df.columns else np.full(len(ev_ids), np.nan)

    load_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "dates": dates,
        "sec_ids": sec_ids,
        "n_days": n_days,
        "n_sec": n_sec,
        "returns": returns,
        "factors": factors,
        "event_ids": ev_ids,
        "ev_sec_idx": ev_sec_idx,
        "ev_day_idx": ev_day_idx,
        "ev_weights": ev_weights,
        "load_ms": load_ms,
    }


def compound_gross_returns(ret_matrix: np.ndarray) -> np.ndarray:
    """Compute prod(1 + r_t) along axis=1 via expm1(sum(log1p(r_t))) + 1 with wipeout fallback."""
    hit_floor = np.any(ret_matrix <= -1.0, axis=1)
    safe_r = np.where(hit_floor[:, None], 0.0, ret_matrix)
    gross = 1.0 + np.expm1(np.sum(np.log1p(safe_r), axis=1))
    if np.any(hit_floor):
        gross[hit_floor] = np.prod(1.0 + ret_matrix[hit_floor], axis=1)
    return gross


def kp_mean_corr_cohort_sum(
    residuals_list: list[np.ndarray],
    est_days_list: list[np.ndarray],
) -> tuple[float, int, int]:
    """Exact algebraic cohort-sum Kolari-Pynnonen mean off-diagonal residual correlation."""
    n = len(residuals_list)
    cohorts: dict[tuple[int, int, bool] | tuple[int, ...], list[int]] = defaultdict(list)
    cohort_meta: dict = {}

    for i in range(n):
        days = est_days_list[i]
        m = len(days)
        if m == 0:
            key = ()
            cohort_meta[key] = (0, 0, True, days)
        elif days[-1] - days[0] + 1 == m:
            key = (int(days[0]), int(days[-1]), True)
            if key not in cohort_meta:
                cohort_meta[key] = (int(days[0]), int(days[-1]), True, days)
        else:
            key = tuple(int(d) for d in days)
            if key not in cohort_meta:
                cohort_meta[key] = (int(days[0]), int(days[-1]), False, days)
        cohorts[key].append(i)

    keys = list(cohorts.keys())
    n_cohorts = len(keys)

    # Stack contiguous-cohort residuals as dense matrices for BLAS/NumPy vectorization.
    cohort_mats: list[np.ndarray | None] = []
    cohort_info: list[tuple[int, int, bool, np.ndarray, list[int]]] = []
    for k in keys:
        members = cohorts[k]
        first, last, is_contig, days = cohort_meta[k]
        cohort_info.append((first, last, is_contig, days, members))
        if is_contig:
            cohort_mats.append(np.vstack([residuals_list[i] for i in members]))
        else:
            cohort_mats.append(None)

    total_corr_sum = 0.0
    overlapping_pairs = 0

    for g in range(n_cohorts):
        g_first, g_last, g_contig, g_days, g_members = cohort_info[g]
        g_len = (g_last - g_first + 1) if g_contig else len(g_days)
        if g_len < 2:
            continue

        # Within-cohort sum: 0.5 * (||sum u_i||^2 - count_nonzero).
        if len(g_members) >= 2:
            k_g = len(g_members)
            overlapping_pairs += k_g * (k_g - 1) // 2
            mat_g = cohort_mats[g] if g_contig else np.vstack([residuals_list[i] for i in g_members])
            centered_g = mat_g - mat_g.mean(axis=1, keepdims=True)
            norms_g = np.linalg.norm(centered_g, axis=1, keepdims=True)
            valid_g = (norms_g[:, 0] > 0.0) & np.isfinite(norms_g[:, 0])
            if np.any(valid_g):
                u_g = centered_g[valid_g] / norms_g[valid_g]
                sum_u = u_g.sum(axis=0)
                total_corr_sum += 0.5 * (float(np.dot(sum_u, sum_u)) - int(valid_g.sum()))

        # Cross-cohort pairs (g < h).
        for h in range(g + 1, n_cohorts):
            h_first, h_last, h_contig, h_days, h_members = cohort_info[h]
            h_len = (h_last - h_first + 1) if h_contig else len(h_days)
            if h_len < 2 or g_last < h_first or h_last < g_first:
                continue

            if g_contig and h_contig:
                ov_start = max(g_first, h_first)
                ov_end = min(g_last, h_last)
                m_gh = ov_end - ov_start + 1
                if m_gh < 2:
                    continue
                overlapping_pairs += len(g_members) * len(h_members)
                mg = cohort_mats[g][:, ov_start - g_first : ov_end - g_first + 1]
                mh = cohort_mats[h][:, ov_start - h_first : ov_end - h_first + 1]
            else:
                _, pos_g, pos_h = np.intersect1d(g_days, h_days, assume_unique=True, return_indices=True)
                if len(pos_g) < 2:
                    continue
                overlapping_pairs += len(g_members) * len(h_members)
                mg = np.vstack([residuals_list[i][pos_g] for i in g_members])
                mh = np.vstack([residuals_list[j][pos_h] for j in h_members])

            cg = mg - mg.mean(axis=1, keepdims=True)
            ng = np.linalg.norm(cg, axis=1, keepdims=True)
            vg = (ng[:, 0] > 0.0) & np.isfinite(ng[:, 0])
            if not np.any(vg):
                continue
            sum_u = (cg[vg] / ng[vg]).sum(axis=0)

            ch = mh - mh.mean(axis=1, keepdims=True)
            nh = np.linalg.norm(ch, axis=1, keepdims=True)
            vh = (nh[:, 0] > 0.0) & np.isfinite(nh[:, 0])
            if not np.any(vh):
                continue
            sum_v = (ch[vh] / nh[vh]).sum(axis=0)

            total_corr_sum += float(np.dot(sum_u, sum_v))

    total_pairs = n * (n - 1) // 2
    mean_corr = total_corr_sum / float(total_pairs)
    return mean_corr, n_cohorts, overlapping_pairs


def kp_mean_corr_dense(
    residuals_list: list[np.ndarray],
    est_days_list: list[np.ndarray],
) -> tuple[float, np.ndarray]:
    """Explicit N x N pairwise Pearson residual correlation matrix (for parity verification)."""
    n = len(residuals_list)
    mat = np.eye(n, dtype=np.float64)
    # Fast path when all events have identical estimation window length and contiguous days.
    all_contig = all((d[-1] - d[0] + 1 == len(d)) for d in est_days_list)
    for i in range(n):
        di = est_days_list[i]
        ri = residuals_list[i]
        for j in range(i + 1, n):
            dj = est_days_list[j]
            rj = residuals_list[j]
            if all_contig:
                ov_s = max(int(di[0]), int(dj[0]))
                ov_e = min(int(di[-1]), int(dj[-1]))
                if ov_e - ov_s + 1 < 2:
                    rho = 0.0
                else:
                    xi = ri[ov_s - int(di[0]) : ov_e - int(di[0]) + 1]
                    xj = rj[ov_s - int(dj[0]) : ov_e - int(dj[0]) + 1]
                    ci = xi - xi.mean()
                    cj = xj - xj.mean()
                    ni = float(np.linalg.norm(ci))
                    nj = float(np.linalg.norm(cj))
                    rho = float(np.dot(ci, cj) / (ni * nj)) if (ni > 0.0 and nj > 0.0) else 0.0
            else:
                _, pi, pj = np.intersect1d(di, dj, assume_unique=True, return_indices=True)
                if len(pi) < 2:
                    rho = 0.0
                else:
                    ci = ri[pi] - ri[pi].mean()
                    cj = rj[pj] - rj[pj].mean()
                    ni = float(np.linalg.norm(ci))
                    nj = float(np.linalg.norm(cj))
                    rho = float(np.dot(ci, cj) / (ni * nj)) if (ni > 0.0 and nj > 0.0) else 0.0
            mat[i, j] = rho
            mat[j, i] = rho
    triu = mat[np.triu_indices(n, k=1)]
    return float(triu.mean()), mat


def run_calendar_time_alpha_py(
    panel: dict,
    x_full: np.ndarray,
    rf: np.ndarray,
    ev_start: int = EV_START,
    ev_end: int = EV_END,
) -> dict | None:
    """EW Calendar-Time Portfolio Alpha with OLS and Newey-West (1987) HAC via statsmodels."""
    n_days = panel["n_days"]
    returns = panel["returns"]
    ev_sec = panel["ev_sec_idx"]
    ev_day = panel["ev_day_idx"]
    k = x_full.shape[1]

    num = np.zeros(n_days, dtype=np.float64)
    cnt = np.zeros(n_days, dtype=np.int64)
    for s_i, d_i in zip(ev_sec, ev_day):
        t0 = max(0, int(d_i) + ev_start)
        t1 = min(n_days - 1, int(d_i) + ev_end)
        r_slice = returns[s_i, t0 : t1 + 1]
        fin = np.isfinite(r_slice)
        num[t0 : t1 + 1][fin] += r_slice[fin]
        cnt[t0 : t1 + 1][fin] += 1

    valid_days = (cnt >= 1) & np.all(np.isfinite(x_full), axis=1) & np.isfinite(rf)
    t_p = int(valid_days.sum())
    if t_p <= k:
        return None

    y_p = (num[valid_days] / cnt[valid_days]) - rf[valid_days]
    z_p = x_full[valid_days]
    nw_lag = min(math.floor(4.0 * ((t_p / 100.0) ** (2.0 / 9.0))), max(0, t_p - 1))

    ols_fit = sm.OLS(y_p, z_p).fit(
        method="qr",
        cov_type="HAC",
        cov_kwds={"maxlags": nw_lag, "use_correction": True},
    )
    dof = t_p - k
    coefs = ols_fit.params
    ses = ols_fit.bse
    t_stats = coefs / ses
    alpha_t = float(t_stats[0])
    alpha_p = float(2.0 * sp_stats.t.sf(abs(alpha_t), df=dof))

    return {
        "alpha": float(coefs[0]),
        "alpha_se": float(ses[0]),
        "alpha_t": alpha_t,
        "p_value": alpha_p,
        "r_squared": float(ols_fit.rsquared),
        "adj_r_squared": float(ols_fit.rsquared_adj),
        "n_periods": int(t_p),
        "dof": int(dof),
        "newey_west_lag": int(nw_lag),
        "coefficients": [float(v) for v in coefs],
        "std_errors": [float(v) for v in ses],
        "t_stats": [float(v) for v in t_stats],
    }


def run_event_study_py(
    panel: dict,
    est_start: int = EST_START,
    est_end: int = EST_END,
    ev_start: int = EV_START,
    ev_end: int = EV_END,
    include_events: bool = False,
    verify_dense_kp: bool = False,
    with_calendar_time: bool = False,
    bhar_bootstrap_reps: int = 0,
    bhar_seed: int = 42,
) -> dict:
    """Execute the full vectorized FF5 event-study pipeline on loaded panel arrays."""
    t_start = time.perf_counter()

    n_days = panel["n_days"]
    returns = panel["returns"]
    fac = panel["factors"]
    rf = fac["rf"]
    x_full = np.column_stack(
        [
            np.ones(n_days, dtype=np.float64),
            fac["mkt_rf"],
            fac["smb"],
            fac["hml"],
            fac["rmw"],
            fac["cma"],
        ]
    )
    k = x_full.shape[1]
    n_events = len(panel["event_ids"])
    ev_sec = panel["ev_sec_idx"]
    ev_day = panel["ev_day_idx"]

    l1_nom = est_end - est_start + 1
    l2_nom = ev_end - ev_start + 1
    day_valid = np.all(np.isfinite(x_full), axis=1) & np.isfinite(rf)

    # Group events by event_day_idx to batch identical estimation-window QR solves cleanly.
    day_groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n_events):
        day_groups[int(ev_day[i])].append(i)

    betas = np.empty((n_events, k), dtype=np.float64)
    beta_ses = np.empty((n_events, k), dtype=np.float64)
    n_ests = np.empty(n_events, dtype=np.int64)
    dofs = np.empty(n_events, dtype=np.int64)
    sse_arr = np.empty(n_events, dtype=np.float64)
    sigma_sq_arr = np.empty(n_events, dtype=np.float64)
    sigma_arr = np.empty(n_events, dtype=np.float64)
    r2_arr = np.empty(n_events, dtype=np.float64)
    adj_r2_arr = np.empty(n_events, dtype=np.float64)

    ar_mat = np.full((n_events, l2_nom), np.nan, dtype=np.float64)
    sar_mat = np.full((n_events, l2_nom), np.nan, dtype=np.float64)
    realized_mat = np.full((n_events, l2_nom), np.nan, dtype=np.float64)
    expected_mat = np.full((n_events, l2_nom), np.nan, dtype=np.float64)
    car_arr = np.empty(n_events, dtype=np.float64)
    car_vf_arr = np.empty(n_events, dtype=np.float64)
    car_se_arr = np.empty(n_events, dtype=np.float64)
    scar_arr = np.empty(n_events, dtype=np.float64)

    # Pre-allocated contiguous residual matrix for balanced fast path.
    all_balanced = True
    est_resid_mat = np.full((n_events, l1_nom), np.nan, dtype=np.float64)
    residuals_list: list[np.ndarray] = [None] * n_events  # type: ignore[list-item]
    est_days_list: list[np.ndarray] = [None] * n_events  # type: ignore[list-item]

    for d_idx, group_ev_idxs in day_groups.items():
        g_arr = np.asarray(group_ev_idxs, dtype=np.int64)
        s_arr = ev_sec[g_arr]
        es0, es1 = d_idx + est_start, d_idx + est_end
        ev0, ev1 = d_idx + ev_start, d_idx + ev_end

        in_bounds = (es0 >= 0) and (es1 < n_days) and (ev0 >= 0) and (ev1 < n_days)
        if in_bounds:
            est_fac_ok = bool(np.all(day_valid[es0 : es1 + 1]))
            ev_fac_ok = bool(np.all(day_valid[ev0 : ev1 + 1]))
            y_est_g = returns[s_arr, es0 : es1 + 1] - rf[None, es0 : es1 + 1]
            r_ev_g = returns[s_arr, ev0 : ev1 + 1]
            group_complete = (
                est_fac_ok
                and ev_fac_ok
                and bool(np.all(np.isfinite(y_est_g)))
                and bool(np.all(np.isfinite(r_ev_g)))
            )
        else:
            group_complete = False

        if group_complete:
            x_est = x_full[es0 : es1 + 1]  # (L1, K)
            x_ev = x_full[ev0 : ev1 + 1]  # (L2, K)
            rf_ev = rf[ev0 : ev1 + 1]
            # Vectorized QR solve across all events in this cohort in one BLAS call.
            q_mat, r_mat = np.linalg.qr(x_est, mode="reduced")
            b_g = sp_linalg.solve_triangular(r_mat, q_mat.T @ y_est_g.T, lower=False).T  # (G, K)
            y_hat_g = b_g @ x_est.T  # (G, L1)
            resid_g = y_est_g - y_hat_g
            sse_g = np.sum(resid_g * resid_g, axis=1)
            dof_val = l1_nom - k
            sig2_g = sse_g / float(dof_val)
            sig_g = np.sqrt(sig2_g)
            y_mean_g = np.mean(y_est_g, axis=1, keepdims=True)
            sst_g = np.sum((y_est_g - y_mean_g) ** 2, axis=1)
            r2_g = np.where(sst_g > 0.0, 1.0 - sse_g / sst_g, 0.0)
            adj_r2_g = np.where(
                sst_g > 0.0, 1.0 - (1.0 - r2_g) * float(l1_nom - 1) / float(dof_val), 0.0
            )

            # (X'X)^-1 = R^-1 R^-T computed cleanly via triangular solve (no squared kappa).
            r_inv = sp_linalg.solve_triangular(r_mat, np.eye(k), lower=False)
            xtx_inv = r_inv @ r_inv.T
            diag_xtx_inv = np.maximum(np.diag(xtx_inv), 0.0)

            # Event-window AR, C_tau, SAR, CAR, C_CAR, SCAR.
            fit_ex_ev = b_g @ x_ev.T  # (G, L2)
            exp_ev = rf_ev[None, :] + fit_ex_ev
            ar_g = (r_ev_g - rf_ev[None, :]) - fit_ex_ev
            z_tau = sp_linalg.solve_triangular(r_mat.T, x_ev.T, lower=True)  # (K, L2)
            c_tau = 1.0 + np.sum(z_tau * z_tau, axis=0)  # (L2,)
            sar_g = ar_g / (sig_g[:, None] * np.sqrt(c_tau)[None, :])

            car_g = np.sum(ar_g, axis=1)
            x_sum = np.sum(x_ev, axis=0)
            u_car = sp_linalg.solve_triangular(r_mat.T, x_sum, lower=True)
            c_car = float(l2_nom) + float(np.dot(u_car, u_car))
            car_se_g = sig_g * math.sqrt(c_car)
            scar_g = car_g / car_se_g

            betas[g_arr] = b_g
            beta_ses[g_arr] = sig_g[:, None] * np.sqrt(diag_xtx_inv)[None, :]
            n_ests[g_arr] = l1_nom
            dofs[g_arr] = dof_val
            sse_arr[g_arr] = sse_g
            sigma_sq_arr[g_arr] = sig2_g
            sigma_arr[g_arr] = sig_g
            r2_arr[g_arr] = r2_g
            adj_r2_arr[g_arr] = adj_r2_g
            est_resid_mat[g_arr] = resid_g

            ar_mat[g_arr] = ar_g
            sar_mat[g_arr] = sar_g
            realized_mat[g_arr] = r_ev_g
            expected_mat[g_arr] = exp_ev
            car_arr[g_arr] = car_g
            car_vf_arr[g_arr] = c_car
            car_se_arr[g_arr] = car_se_g
            scar_arr[g_arr] = scar_g

            days_vec = np.arange(es0, es1 + 1, dtype=np.int64)
            for pos, ev_i in enumerate(group_ev_idxs):
                residuals_list[ev_i] = resid_g[pos]
                est_days_list[ev_i] = days_vec
        else:
            all_balanced = False
            for ev_i in group_ev_idxs:
                s_i = int(ev_sec[ev_i])
                c0 = max(0, es0)
                c1 = min(n_days - 1, es1)
                e_days = np.arange(c0, c1 + 1, dtype=np.int64)
                r_e = returns[s_i, e_days]
                ok_e = day_valid[e_days] & np.isfinite(r_e)
                e_days = e_days[ok_e]
                y_e = r_e[ok_e] - rf[e_days]
                x_e = x_full[e_days]
                m_i = len(e_days)
                dof_i = m_i - k
                q_i, rm_i = np.linalg.qr(x_e, mode="reduced")
                b_i = sp_linalg.solve_triangular(rm_i, q_i.T @ y_e, lower=False)
                res_i = y_e - x_e @ b_i
                sse_i = float(np.dot(res_i, res_i))
                sig2_i = sse_i / float(dof_i)
                sig_i = math.sqrt(sig2_i)
                sst_i = float(np.sum((y_e - y_e.mean()) ** 2))
                r2_i = (1.0 - sse_i / sst_i) if sst_i > 0.0 else 0.0
                r_inv_i = sp_linalg.solve_triangular(rm_i, np.eye(k), lower=False)
                xtx_inv_i = r_inv_i @ r_inv_i.T

                w0 = max(0, ev0)
                w1 = min(n_days - 1, ev1)
                w_days = np.arange(w0, w1 + 1, dtype=np.int64)
                r_w = returns[s_i, w_days]
                ok_w = day_valid[w_days] & np.isfinite(r_w)
                w_days = w_days[ok_w]
                r_w = r_w[ok_w]
                x_w = x_full[w_days]
                rf_w = rf[w_days]
                fit_w = x_w @ b_i
                ar_w = (r_w - rf_w) - fit_w
                z_w = sp_linalg.solve_triangular(rm_i.T, x_w.T, lower=True)
                c_w = 1.0 + np.sum(z_w * z_w, axis=0)
                sar_w = ar_w / (sig_i * np.sqrt(c_w))
                x_sum_w = x_w.sum(axis=0)
                u_w = sp_linalg.solve_triangular(rm_i.T, x_sum_w, lower=True)
                c_car_i = float(len(w_days)) + float(np.dot(u_w, u_w))
                car_i = float(ar_w.sum())
                car_se_i = sig_i * math.sqrt(c_car_i)

                betas[ev_i] = b_i
                beta_ses[ev_i] = sig_i * np.sqrt(np.maximum(np.diag(xtx_inv_i), 0.0))
                n_ests[ev_i] = m_i
                dofs[ev_i] = dof_i
                sse_arr[ev_i] = sse_i
                sigma_sq_arr[ev_i] = sig2_i
                sigma_arr[ev_i] = sig_i
                r2_arr[ev_i] = r2_i
                adj_r2_arr[ev_i] = (
                    1.0 - (1.0 - r2_i) * float(m_i - 1) / float(dof_i) if sst_i > 0.0 else 0.0
                )
                taus = w_days - d_idx - ev_start
                ar_mat[ev_i, taus] = ar_w
                sar_mat[ev_i, taus] = sar_w
                realized_mat[ev_i, taus] = r_w
                expected_mat[ev_i, taus] = rf_w + fit_w
                car_arr[ev_i] = car_i
                car_vf_arr[ev_i] = c_car_i
                car_se_arr[ev_i] = car_se_i
                scar_arr[ev_i] = car_i / car_se_i
                residuals_list[ev_i] = res_i
                est_days_list[ev_i] = e_days

    # Cross-sectional aggregates (AAR, CAAR).
    aar = np.nanmean(ar_mat, axis=0)
    cum_aar = np.cumsum(aar)
    cs_std_daily = np.nanstd(ar_mat, axis=0, ddof=1)
    mean_sar_daily = np.nanmean(sar_mat, axis=0)

    caar = float(np.mean(car_arr))
    sum_of_aar = float(np.sum(aar))
    car_std_dev = float(np.std(car_arr, ddof=1))

    # 1. Cross-Sectional t.
    cs_t = float(caar / (car_std_dev / math.sqrt(n_events)))
    cs_p = float(2.0 * sp_stats.t.sf(abs(cs_t), df=n_events - 1))

    # 2. Brown-Warner (1980, 1985) CDA t.
    if all_balanced:
        aar_est_ts = est_resid_mat.mean(axis=0)
        l1_star = l1_nom
    else:
        est_sum = np.zeros(l1_nom, dtype=np.float64)
        est_cnt = np.zeros(l1_nom, dtype=np.int64)
        for ev_i in range(n_events):
            rel = est_days_list[ev_i] - int(ev_day[ev_i]) - est_start
            est_sum[rel] += residuals_list[ev_i]
            est_cnt[rel] += 1
        nz = est_cnt > 0
        aar_est_ts = est_sum[nz] / est_cnt[nz]
        l1_star = int(nz.sum())
    s_cda = float(np.std(aar_est_ts, ddof=1))
    cda_t = float(caar / (math.sqrt(l2_nom) * s_cda))
    cda_p = float(2.0 * sp_stats.t.sf(abs(cda_t), df=l1_star - 1))

    # 3. Patell (1976) Z (SumVariance convention).
    patell_var_terms = dofs / (dofs - 2.0)
    patell_z = float(np.sum(scar_arr) / math.sqrt(float(np.sum(patell_var_terms))))
    patell_p = float(math.erfc(abs(patell_z) / math.sqrt(2.0)))

    # 4. Boehmer-Musumeci-Poulsen (1991, BMP) t.
    scar_std = float(np.std(scar_arr, ddof=1))
    bmp_t = float(math.sqrt(n_events) * float(np.mean(scar_arr)) / scar_std)
    bmp_p = float(2.0 * sp_stats.t.sf(abs(bmp_t), df=n_events - 1))

    # 5. Kolari-Pynnonen (2010) exact residual correlation adjustment.
    r_bar, n_cohorts, overlapping_pairs = kp_mean_corr_cohort_sum(residuals_list, est_days_list)
    dense_diff = None
    if verify_dense_kp:
        r_bar_dense, _ = kp_mean_corr_dense(residuals_list, est_days_list)
        dense_diff = abs(r_bar - r_bar_dense)

    patell_vif = 1.0 + (n_events - 1) * r_bar
    bmp_adj = math.sqrt((1.0 - r_bar) / patell_vif)
    kp_patell_z = float(patell_z / math.sqrt(patell_vif))
    kp_patell_p = float(math.erfc(abs(kp_patell_z) / math.sqrt(2.0)))
    kp_bmp_t = float(bmp_t * bmp_adj)
    kp_bmp_p = float(2.0 * sp_stats.t.sf(abs(kp_bmp_t), df=n_events - 1))

    # 6. Corrado (1989) / Corrado-Zivney (1992) Rank Test.
    if all_balanced:
        combined = np.hstack([est_resid_mat, ar_mat])  # (N, L1 + L2)
        t_tot = l1_nom + l2_nom
        ranks = sp_stats.rankdata(combined, method="average", axis=1)
        u_cent = ranks / float(t_tot + 1) - 0.5
        u_tilde = u_cent.sum(axis=0) / math.sqrt(n_events)
        t_rel = t_tot
        s_u = float(np.sqrt(np.mean(u_tilde * u_tilde)))
        u_ev = u_tilde[l1_nom:]
        corrado_daily = u_ev / s_u
        corrado_z = float(np.sum(u_ev) / (math.sqrt(l2_nom) * s_u))
    else:
        min_rel = min(est_start, ev_start)
        max_rel = max(est_end, ev_end)
        span = max_rel - min_rel + 1
        u_sums = np.zeros(span, dtype=np.float64)
        u_cnts = np.zeros(span, dtype=np.int64)
        for ev_i in range(n_events):
            res_i = residuals_list[ev_i]
            e_rel = est_days_list[ev_i] - int(ev_day[ev_i]) - min_rel
            fin_w = np.isfinite(ar_mat[ev_i])
            w_rel = np.nonzero(fin_w)[0] + (ev_start - min_rel)
            pool = np.concatenate([res_i, ar_mat[ev_i, fin_w]])
            slots = np.concatenate([e_rel, w_rel])
            r_k = sp_stats.rankdata(pool, method="average")
            u_c = r_k / float(len(pool) + 1) - 0.5
            u_sums[slots] += u_c
            u_cnts[slots] += 1
        nz = u_cnts > 0
        u_tilde_full = np.zeros(span, dtype=np.float64)
        u_tilde_full[nz] = u_sums[nz] / np.sqrt(u_cnts[nz])
        t_rel = int(nz.sum())
        s_u = float(np.sqrt(np.sum(u_tilde_full[nz] ** 2) / float(t_rel)))
        ev_slots = np.arange(ev_start - min_rel, ev_end - min_rel + 1)
        corrado_daily = u_tilde_full[ev_slots] / s_u
        l2_star = int(np.sum(u_cnts[ev_slots] > 0))
        corrado_z = float(np.sum(u_tilde_full[ev_slots]) / (math.sqrt(l2_star) * s_u))
    corrado_p = float(math.erfc(abs(corrado_z) / math.sqrt(2.0)))

    # 7. Cowan (1992) Generalized Sign Test.
    if all_balanced:
        p_hat_i = np.mean(est_resid_mat > 0.0, axis=1)
    else:
        p_hat_i = np.array([float(np.mean(r > 0.0)) for r in residuals_list], dtype=np.float64)
    p_hat = float(np.mean(p_hat_i))
    w_pos = int(np.sum(car_arr > 0.0))
    cowan_z = float((w_pos - n_events * p_hat) / math.sqrt(n_events * p_hat * (1.0 - p_hat)))
    cowan_p = float(math.erfc(abs(cowan_z) / math.sqrt(2.0)))
    cowan_binom_p = float(sp_stats.binomtest(w_pos, n_events, p_hat).pvalue)

    # Daily parametric + Cowan stats.
    daily_out = []
    for d_off in range(l2_nom):
        tau = ev_start + d_off
        fin = np.isfinite(ar_mat[:, d_off])
        nt = int(fin.sum())
        sar_d = sar_mat[fin, d_off]
        d_pat_var = dofs[fin] / (dofs[fin] - 2.0)
        d_pat_z = float(np.sum(sar_d) / math.sqrt(float(np.sum(d_pat_var))))
        d_bmp_t = float(math.sqrt(nt) * float(np.mean(sar_d)) / float(np.std(sar_d, ddof=1)))
        if nt == n_events:
            d_kp_pat_z = float(d_pat_z / math.sqrt(patell_vif))
            d_kp_bmp_t = float(d_bmp_t * bmp_adj)
        else:
            sub_idx = np.nonzero(fin)[0].tolist()
            sub_r, _, _ = kp_mean_corr_cohort_sum(
                [residuals_list[idx] for idx in sub_idx],
                [est_days_list[idx] for idx in sub_idx],
            )
            sub_vif = 1.0 + (nt - 1) * sub_r
            sub_adj = math.sqrt((1.0 - sub_r) / sub_vif)
            d_kp_pat_z = float(d_pat_z / math.sqrt(sub_vif))
            d_kp_bmp_t = float(d_bmp_t * sub_adj)
        wt = int(np.sum(ar_mat[fin, d_off] > 0.0))
        pt = float(np.mean(p_hat_i[fin]))
        d_gsign_z = float((wt - nt * pt) / math.sqrt(nt * pt * (1.0 - pt)))
        daily_out.append(
            {
                "tau": int(tau),
                "n_events": nt,
                "aar": float(aar[d_off]),
                "cumulative_aar": float(cum_aar[d_off]),
                "cross_sectional_std": float(cs_std_daily[d_off]),
                "mean_sar": float(mean_sar_daily[d_off]),
                "patell_z": d_pat_z,
                "bmp_t": d_bmp_t,
                "kp_patell_z": d_kp_pat_z,
                "kp_bmp_t": d_kp_bmp_t,
                "corrado_rank_z": float(corrado_daily[d_off]),
                "cowan_gsign_z": d_gsign_z,
            }
        )

    # 8. BHAR & Lyon-Barber-Tsai (1999) skewness-adjusted t-statistic.
    if all_balanced:
        firm_gross = compound_gross_returns(realized_mat)
        bench_gross = compound_gross_returns(expected_mat)
        bhar_arr = firm_gross - bench_gross
    else:
        bhar_arr = np.empty(n_events, dtype=np.float64)
        for ev_i in range(n_events):
            fin = np.isfinite(realized_mat[ev_i])
            fg = float(compound_gross_returns(realized_mat[ev_i, fin][None, :])[0])
            bg = float(compound_gross_returns(expected_mat[ev_i, fin][None, :])[0])
            bhar_arr[ev_i] = fg - bg

    mean_bhar = float(np.mean(bhar_arr))
    median_bhar = float(np.median(bhar_arr))
    std_bhar = float(np.std(bhar_arr, ddof=1))
    m3_bhar = float(np.sum((bhar_arr - mean_bhar) ** 3))
    skew_lbt = float(m3_bhar / (n_events * (std_bhar**3)))
    s_bhar = mean_bhar / std_bhar
    bhar_t_unadj = float(math.sqrt(n_events) * s_bhar)
    bhar_t_sa = float(
        math.sqrt(n_events) * (s_bhar + (1.0 / 3.0) * skew_lbt * s_bhar * s_bhar + skew_lbt / (6.0 * n_events))
    )
    bhar_p_param = float(2.0 * sp_stats.t.sf(abs(bhar_t_sa), df=n_events - 1))

    bhar_p_boot = None
    if bhar_bootstrap_reps > 0:
        centered = bhar_arr - mean_bhar
        n_b = max(2, min(n_events, math.floor(n_events * 0.25)))
        rng = np.random.default_rng(bhar_seed)
        abs_t_obs = abs(bhar_t_sa)
        exceed = 0
        chunk = 100
        done = 0
        sqrt_nb = math.sqrt(n_b)
        while done < bhar_bootstrap_reps:
            reps = min(chunk, bhar_bootstrap_reps - done)
            idx = rng.integers(0, n_events, size=(reps, n_b))
            samp = centered[idx]
            bm = samp.mean(axis=1)
            diff = samp - bm[:, None]
            bs = np.sqrt(np.sum(diff * diff, axis=1) / float(n_b - 1))
            pos = bs > 0.0
            tb = np.zeros(reps, dtype=np.float64)
            if np.any(pos):
                bs_p = bs[pos]
                bm_p = bm[pos]
                diff_p = diff[pos]
                bg = np.sum(diff_p * diff_p * diff_p, axis=1) / (float(n_b) * bs_p * bs_p * bs_p)
                bs_ratio = bm_p / bs_p
                tb[pos] = sqrt_nb * (
                    bs_ratio + (1.0 / 3.0) * bg * bs_ratio * bs_ratio + bg / (6.0 * n_b)
                )
            exceed += int(np.sum(np.abs(tb) >= abs_t_obs))
            done += reps
        bhar_p_boot = float((1 + exceed) / (bhar_bootstrap_reps + 1))

    # 9. Optional Calendar-Time Portfolio Alpha (EW, OLS, Newey-West HAC).
    ct_res = run_calendar_time_alpha_py(panel, x_full, rf, ev_start, ev_end) if with_calendar_time else None

    compute_ms = (time.perf_counter() - t_start) * 1000.0

    out = {
        "model": "ff5",
        "n_included": int(n_events),
        "n_days": int(n_days),
        "n_securities": int(panel["n_sec"]),
        "compute_ms": compute_ms,
        "caar": caar,
        "sum_of_aar": sum_of_aar,
        "car_std_dev": car_std_dev,
        "cross_sectional_t": cs_t,
        "cross_sectional_p": cs_p,
        "cda_t": cda_t,
        "cda_p": cda_p,
        "patell_z": patell_z,
        "patell_p": patell_p,
        "bmp_t": bmp_t,
        "bmp_p": bmp_p,
        "kp_patell_z": kp_patell_z,
        "kp_patell_p": kp_patell_p,
        "kp_bmp_t": kp_bmp_t,
        "kp_bmp_p": kp_bmp_p,
        "kp_mean_correlation": r_bar,
        "kp_patell_vif": patell_vif,
        "kp_bmp_adjustment_factor": bmp_adj,
        "kp_n_cohorts": int(n_cohorts),
        "kp_overlapping_pairs": int(overlapping_pairs),
        "kp_dense_vs_cohort_diff": dense_diff,
        "corrado_rank_z": corrado_z,
        "corrado_rank_p": corrado_p,
        "corrado_rank_std_dev": s_u,
        "corrado_combined_days": int(t_rel),
        "cowan_gsign_z": cowan_z,
        "cowan_gsign_p": cowan_p,
        "cowan_positive_count": w_pos,
        "cowan_estimation_positive_fraction": p_hat,
        "cowan_exact_binomial_p": cowan_binom_p,
        "bhar": {
            "n_events": int(n_events),
            "mean_bhar": mean_bhar,
            "median_bhar": median_bhar,
            "std_bhar": std_bhar,
            "skewness": skew_lbt,
            "t_unadjusted": bhar_t_unadj,
            "t_skewness_adjusted": bhar_t_sa,
            "p_value_parametric": bhar_p_param,
            "p_value_bootstrap": bhar_p_boot,
        },
        "mean_bhar": mean_bhar,
        "bhar_t_sa": bhar_t_sa,
        "daily": daily_out,
        "calendar_time": ct_res,
    }

    if include_events:
        events_out = []
        for i in range(n_events):
            events_out.append(
                {
                    "event_id": panel["event_ids"][i],
                    "n_est": int(n_ests[i]),
                    "dof": int(dofs[i]),
                    "betas": [float(v) for v in betas[i]],
                    "beta_std_errors": [float(v) for v in beta_ses[i]],
                    "sigma": float(sigma_arr[i]),
                    "sigma_sq": float(sigma_sq_arr[i]),
                    "sse": float(sse_arr[i]),
                    "r_squared": float(r2_arr[i]),
                    "adj_r_squared": float(adj_r2_arr[i]),
                    "car": float(car_arr[i]),
                    "car_variance_factor": float(car_vf_arr[i]),
                    "car_std_error": float(car_se_arr[i]),
                    "scar": float(scar_arr[i]),
                    "bhar": float(bhar_arr[i]),
                }
            )
        out["events"] = events_out

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorized Python event-study benchmark/parity oracle")
    parser.add_argument("--parity-csv", type=Path, default=DEFAULT_PARITY_CSV)
    parser.add_argument("--scale-csv", type=Path, default=DEFAULT_SCALE_CSV)
    parser.add_argument("--runs", type=int, default=3, help="Number of warm compute runs for scale.csv")
    parser.add_argument("--bhar-reps", type=int, default=2000, help="BHAR bootstrap reps for scale.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    # 1. Parity dataset (includes dense N x N KP check, per-event output, and calendar-time alpha).
    p_panel = load_unified_panel(args.parity_csv)
    parity_res = run_event_study_py(
        p_panel,
        include_events=True,
        verify_dense_kp=True,
        with_calendar_time=True,
        bhar_bootstrap_reps=500,
    )
    parity_res["load_ms"] = p_panel["load_ms"]
    parity_res["elapsed_ms"] = p_panel["load_ms"] + parity_res["compute_ms"]
    parity_rss = peak_rss_mb()

    # 2. Scale dataset (cold run + median of `runs` warm compute runs).
    s_panel = load_unified_panel(args.scale_csv)
    cold_res = run_event_study_py(
        s_panel,
        include_events=False,
        verify_dense_kp=False,
        with_calendar_time=False,
        bhar_bootstrap_reps=args.bhar_reps,
    )
    warm_runs_ms = []
    last_scale = cold_res
    for _ in range(max(1, args.runs)):
        last_scale = run_event_study_py(
            s_panel,
            include_events=False,
            verify_dense_kp=False,
            with_calendar_time=False,
            bhar_bootstrap_reps=args.bhar_reps,
        )
        warm_runs_ms.append(last_scale["compute_ms"])

    median_ms = float(np.median(warm_runs_ms))
    scale_rss = peak_rss_mb()
    last_scale["load_ms"] = s_panel["load_ms"]
    last_scale["cold_compute_ms"] = cold_res["compute_ms"]
    last_scale["warm_runs_ms"] = warm_runs_ms
    last_scale["median_ms"] = median_ms
    last_scale["scale_ms_median"] = median_ms
    last_scale["min_ms"] = float(np.min(warm_runs_ms))
    last_scale["max_ms"] = float(np.max(warm_runs_ms))
    last_scale["total_ms"] = s_panel["load_ms"] + median_ms
    last_scale["events_per_sec"] = float(last_scale["n_included"] / (median_ms / 1000.0))
    last_scale["peak_rss_mb"] = scale_rss

    parity_res["peak_rss_mb"] = parity_rss

    payload = {
        "engine": "python_numpy_scipy_statsmodels",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "statsmodels_version": sm.__version__,
        "scale_ms_median": median_ms,
        "parity": parity_res,
        "scale": last_scale,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Compact summary to stdout (full details live in python_results.json).
    summary = {
        "output": str(args.output),
        "scale_ms_median": median_ms,
        "parity": {
            "n_included": parity_res["n_included"],
            "load_ms": round(parity_res["load_ms"], 3),
            "compute_ms": round(parity_res["compute_ms"], 3),
            "kp_dense_vs_cohort_diff": parity_res["kp_dense_vs_cohort_diff"],
            "caar": parity_res["caar"],
            "patell_z": parity_res["patell_z"],
            "bmp_t": parity_res["bmp_t"],
            "kp_patell_z": parity_res["kp_patell_z"],
            "kp_bmp_t": parity_res["kp_bmp_t"],
            "corrado_rank_z": parity_res["corrado_rank_z"],
            "cowan_gsign_z": parity_res["cowan_gsign_z"],
            "peak_rss_mb": round(parity_rss, 2),
        },
        "scale": {
            "n_included": last_scale["n_included"],
            "load_ms": round(last_scale["load_ms"], 3),
            "cold_compute_ms": round(last_scale["cold_compute_ms"], 3),
            "median_ms": round(last_scale["median_ms"], 3),
            "total_ms": round(last_scale["total_ms"], 3),
            "events_per_sec": round(last_scale["events_per_sec"], 1),
            "peak_rss_mb": round(scale_rss, 2),
            "caar": last_scale["caar"],
            "patell_z": last_scale["patell_z"],
            "bmp_t": last_scale["bmp_t"],
            "kp_patell_z": last_scale["kp_patell_z"],
            "kp_bmp_t": last_scale["kp_bmp_t"],
            "corrado_rank_z": last_scale["corrado_rank_z"],
            "cowan_gsign_z": last_scale["cowan_gsign_z"],
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
