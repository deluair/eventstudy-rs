"""Zero-dependency Python wrapper for the compiled ``eventstudy`` Rust CLI.

Marshals unified panels (pandas DataFrames, dicts of column sequences/arrays,
lists of row dicts, or CSV/directory paths) or separate ``(factors, returns,
events)`` tables to the compiled ``eventstudy`` binary (from crate
``eventstudy-cli``) and parses the JSON output into typed dataclasses backed
by ``numpy.ndarray`` fields.

No extra Rust crates, PyO3 bindings, or non-NumPy Python packages are required.

Quick Doctest Example
---------------------
>>> import numpy as np
>>> from eventstudy_py import run_demo, run_event_study
>>> demo = run_demo(events=20, days=320, threads=1)
>>> demo.n_included == 20 and demo.model == "ff5"
True
>>> isinstance(demo.daily.aar, np.ndarray) and demo.daily.aar.dtype == np.float64
True
>>> int(demo.daily.tau[0]), int(demo.daily.tau[-1])
(-5, 5)
>>> bool(np.isfinite(demo.caar) and np.isfinite(demo.kp_bmp_t))
True

Run with an in-memory dictionary panel (automatically marshaled via CSV):

>>> rng = np.random.default_rng(42)
>>> n_days, n_sec, ev_day = 120, 6, 110
>>> dates = [f"2022-{1 + d // 21:02d}-{1 + d % 21:02d}" for d in range(n_days)]
>>> mkt = rng.normal(0.0004, 0.01, size=n_days)
>>> rows = {
...     "date": [dates[t] for _ in range(n_sec) for t in range(n_days)],
...     "security_id": [f"FIRM_{s}" for s in range(n_sec) for _ in range(n_days)],
...     "return": [
...         float(
...             0.0001
...             + 1.0 * mkt[t]
...             + rng.normal(0.0, 0.01)
...             + (-0.03 if t == ev_day else 0.0)
...         )
...         for s in range(n_sec)
...         for t in range(n_days)
...     ],
...     "rf": [0.0001] * (n_sec * n_days),
...     "mkt_rf": [float(mkt[t]) for _ in range(n_sec) for t in range(n_days)],
...     "is_event": [1 if t == ev_day else 0 for _ in range(n_sec) for t in range(n_days)],
... }
>>> res = run_event_study(
...     rows,
...     model="mm_excess",
...     est_start=-100,
...     est_end=-11,
...     est_min=50,
...     ev_start=-2,
...     ev_end=2,
...     bhar_reps=100,
...     threads=1,
... )
>>> res.n_included == n_sec and res.events is not None
True
>>> res.events.car.shape == (n_sec,) and res.events.betas.shape == (n_sec, 2)
True
>>> bool(res.caar < 0.0)
True
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BharReport",
    "CalendarTimeReport",
    "CorrelationSummary",
    "DailySeries",
    "EventSeries",
    "EventStudyError",
    "EventStudyResult",
    "TestResult",
    "find_binary",
    "run_calendar_time",
    "run_demo",
    "run_event_study",
]

_VALID_MODELS = frozenset(
    {
        "mam",
        "market_adjusted",
        "cmr",
        "constant_mean",
        "mm",
        "market_model",
        "mm_excess",
        "market_model_excess",
        "ff3",
        "fama_french_3",
        "carhart4",
        "ff4",
        "ff5",
        "fama_french_5",
        "ff6",
        "fama_french_6",
    }
)
_VALID_SCAR = frozenset({"exact", "sum_of_sar"})
_VALID_PATELL = frozenset({"sum_variance", "unit_rescaled"})
_VALID_KP_OVERLAP = frozenset({"estimation", "event_window"})


class EventStudyError(RuntimeError):
    """Raised when the underlying ``eventstudy`` CLI fails or returns invalid output."""


def _as_float(value: Any) -> float:
    """Convert JSON scalar (including ``None``) to ``float`` (``nan`` on ``None``)."""
    return float("nan") if value is None else float(value)


def _as_opt_float(value: Any) -> float | None:
    """Convert JSON scalar to ``float`` or ``None``."""
    return None if value is None else float(value)


def _as_float_array(values: Sequence[Any]) -> np.ndarray:
    """Convert a JSON numeric list (preserving ``None`` as ``np.nan``) to ``float64``."""
    return np.asarray(
        [float("nan") if v is None else float(v) for v in values],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class TestResult:
    """Single hypothesis test statistic returned by ``eventstudy-cli``."""

    name: str
    statistic: float
    p_value: float
    p_value_normal: float
    df: float | None
    n_events: int

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TestResult:
        return cls(
            name=str(data["name"]),
            statistic=_as_float(data["statistic"]),
            p_value=_as_float(data["p_value"]),
            p_value_normal=_as_float(data["p_value_normal"]),
            df=_as_opt_float(data.get("df")),
            n_events=int(data["n_events"]),
        )


@dataclass(frozen=True)
class CorrelationSummary:
    """Kolari-Pynnonen (2010) cross-sectional residual correlation diagnostics."""

    n_events: int
    total_pairs: int
    overlapping_pairs: int
    n_cohorts: int
    mean_correlation: float
    patell_vif: float
    bmp_adjustment_factor: float

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> CorrelationSummary:
        return cls(
            n_events=int(data["n_events"]),
            total_pairs=int(data["total_pairs"]),
            overlapping_pairs=int(data["overlapping_pairs"]),
            n_cohorts=int(data["n_cohorts"]),
            mean_correlation=_as_float(data["mean_correlation"]),
            patell_vif=_as_float(data["patell_vif"]),
            bmp_adjustment_factor=_as_float(data["bmp_adjustment_factor"]),
        )


@dataclass(frozen=True)
class BharReport:
    """Buy-and-Hold Abnormal Return (BHAR) summary and Lyon-Barber-Tsai inference."""

    n_events: int
    mean_bhar: float
    median_bhar: float
    std_bhar: float
    skewness: float
    t_unadjusted: float
    t_skewness_adjusted: float
    p_value_parametric: float
    p_value_bootstrap: float | None

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> BharReport:
        return cls(
            n_events=int(data["n_events"]),
            mean_bhar=_as_float(data["mean_bhar"]),
            median_bhar=_as_float(data["median_bhar"]),
            std_bhar=_as_float(data["std_bhar"]),
            skewness=_as_float(data["skewness"]),
            t_unadjusted=_as_float(data["t_unadjusted"]),
            t_skewness_adjusted=_as_float(data["t_skewness_adjusted"]),
            p_value_parametric=_as_float(data["p_value_parametric"]),
            p_value_bootstrap=_as_opt_float(data.get("p_value_bootstrap")),
        )


@dataclass(frozen=True)
class DailySeries:
    """Event-window daily aggregates stored as aligned NumPy arrays."""

    tau: np.ndarray
    n_events: np.ndarray
    aar: np.ndarray
    cumulative_aar: np.ndarray
    cross_sectional_std: np.ndarray
    mean_sar: np.ndarray
    patell_z: np.ndarray
    bmp_t: np.ndarray
    kp_patell_z: np.ndarray
    kp_bmp_t: np.ndarray
    corrado_rank_z: np.ndarray
    cowan_gsign_z: np.ndarray

    @classmethod
    def from_json(cls, rows: Sequence[Mapping[str, Any]]) -> DailySeries:
        return cls(
            tau=np.asarray([int(r["tau"]) for r in rows], dtype=np.int64),
            n_events=np.asarray([int(r["n_events"]) for r in rows], dtype=np.int64),
            aar=_as_float_array([r.get("aar") for r in rows]),
            cumulative_aar=_as_float_array([r.get("cumulative_aar") for r in rows]),
            cross_sectional_std=_as_float_array([r.get("cross_sectional_std") for r in rows]),
            mean_sar=_as_float_array([r.get("mean_sar") for r in rows]),
            patell_z=_as_float_array([r.get("patell_z") for r in rows]),
            bmp_t=_as_float_array([r.get("bmp_t") for r in rows]),
            kp_patell_z=_as_float_array([r.get("kp_patell_z") for r in rows]),
            kp_bmp_t=_as_float_array([r.get("kp_bmp_t") for r in rows]),
            corrado_rank_z=_as_float_array([r.get("corrado_rank_z") for r in rows]),
            cowan_gsign_z=_as_float_array([r.get("cowan_gsign_z") for r in rows]),
        )


@dataclass(frozen=True)
class EventSeries:
    """Per-event OLS parameter estimates, CAR, SCAR, and BHAR as NumPy arrays."""

    event_id: np.ndarray
    n_est: np.ndarray
    dof: np.ndarray
    betas: np.ndarray
    beta_std_errors: np.ndarray
    sigma: np.ndarray
    sigma_sq: np.ndarray
    sse: np.ndarray
    r_squared: np.ndarray
    adj_r_squared: np.ndarray
    car: np.ndarray
    car_variance_factor: np.ndarray
    car_std_error: np.ndarray
    scar: np.ndarray
    bhar: np.ndarray

    @classmethod
    def from_json(cls, rows: Sequence[Mapping[str, Any]]) -> EventSeries:
        n = len(rows)
        if n == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            empty_2d = np.empty((0, 0), dtype=np.float64)
            return cls(
                event_id=np.empty(0, dtype=str),
                n_est=empty_i,
                dof=empty_i,
                betas=empty_2d,
                beta_std_errors=empty_2d,
                sigma=empty_f,
                sigma_sq=empty_f,
                sse=empty_f,
                r_squared=empty_f,
                adj_r_squared=empty_f,
                car=empty_f,
                car_variance_factor=empty_f,
                car_std_error=empty_f,
                scar=empty_f,
                bhar=empty_f,
            )

        k = max((len(r.get("betas", [])) for r in rows), default=0)
        betas = np.full((n, k), np.nan, dtype=np.float64)
        beta_se = np.full((n, k), np.nan, dtype=np.float64)
        for i, r in enumerate(rows):
            b_row = r.get("betas", [])
            se_row = r.get("beta_std_errors", [])
            if b_row:
                betas[i, : len(b_row)] = _as_float_array(b_row)
            if se_row:
                beta_se[i, : len(se_row)] = _as_float_array(se_row)

        return cls(
            event_id=np.asarray([str(r["event_id"]) for r in rows], dtype=str),
            n_est=np.asarray([int(r["n_est"]) for r in rows], dtype=np.int64),
            dof=np.asarray([int(r["dof"]) for r in rows], dtype=np.int64),
            betas=betas,
            beta_std_errors=beta_se,
            sigma=_as_float_array([r.get("sigma") for r in rows]),
            sigma_sq=_as_float_array([r.get("sigma_sq") for r in rows]),
            sse=_as_float_array([r.get("sse") for r in rows]),
            r_squared=_as_float_array([r.get("r_squared") for r in rows]),
            adj_r_squared=_as_float_array([r.get("adj_r_squared") for r in rows]),
            car=_as_float_array([r.get("car") for r in rows]),
            car_variance_factor=_as_float_array([r.get("car_variance_factor") for r in rows]),
            car_std_error=_as_float_array([r.get("car_std_error") for r in rows]),
            scar=_as_float_array([r.get("scar") for r in rows]),
            bhar=_as_float_array([r.get("bhar") for r in rows]),
        )


@dataclass(frozen=True)
class CalendarTimeReport:
    """Calendar-Time Portfolio Alpha (CTPA) regression with Newey-West HAC SEs."""

    alpha: float
    alpha_se: float
    alpha_t: float
    p_value: float
    r_squared: float
    adj_r_squared: float
    n_periods: int
    dof: int
    newey_west_lag: int | None
    coefficients: np.ndarray
    std_errors: np.ndarray
    t_stats: np.ndarray

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> CalendarTimeReport:
        lag = data.get("newey_west_lag")
        return cls(
            alpha=_as_float(data["alpha"]),
            alpha_se=_as_float(data["alpha_se"]),
            alpha_t=_as_float(data["alpha_t"]),
            p_value=_as_float(data["p_value"]),
            r_squared=_as_float(data["r_squared"]),
            adj_r_squared=_as_float(data["adj_r_squared"]),
            n_periods=int(data["n_periods"]),
            dof=int(data["dof"]),
            newey_west_lag=None if lag is None else int(lag),
            coefficients=_as_float_array(data.get("coefficients", [])),
            std_errors=_as_float_array(data.get("std_errors", [])),
            t_stats=_as_float_array(data.get("t_stats", [])),
        )


@dataclass(frozen=True)
class EventStudyResult:
    """Full structured output of an ``eventstudy-cli`` run with NumPy array series."""

    model: str
    n_requested: int
    n_included: int
    n_days: int
    n_securities: int
    threads: int
    estimation_window: tuple[int, int, int]
    event_window: tuple[int, int, int]
    elapsed_ms: float
    load_ms: float | None
    compute_ms: float | None
    caar: float
    sum_of_aar: float
    car_std_dev: float
    cross_sectional_t: float
    cda_t: float
    patell_z: float
    bmp_t: float
    kp_patell_z: float
    kp_bmp_t: float
    corrado_rank_z: float
    cowan_gsign_z: float
    mean_bhar: float
    bhar_t_sa: float
    kp_mean_correlation: float
    kp_patell_vif: float
    kp_bmp_adjustment_factor: float
    tests: dict[str, TestResult]
    corrado_rank_std_dev: float
    corrado_combined_days: int
    cowan_positive_count: int
    cowan_estimation_positive_fraction: float
    cowan_exact_binomial_p: float
    correlation: CorrelationSummary
    bhar: BharReport
    daily: DailySeries
    events: EventSeries | None
    calendar_time: CalendarTimeReport | None
    raw: dict[str, Any]

    @property
    def tau(self) -> np.ndarray:
        """Relative event days ``[ev_start, ..., ev_end]``."""
        return self.daily.tau

    @property
    def aar(self) -> np.ndarray:
        """Daily Average Abnormal Returns (AAR) over the event window."""
        return self.daily.aar

    @property
    def caar_path(self) -> np.ndarray:
        """Cumulative Average Abnormal Return path over the event window."""
        return self.daily.cumulative_aar

    @property
    def car(self) -> np.ndarray:
        """Per-event CAR vector (requires ``include_events=True``)."""
        if self.events is None:
            raise ValueError("Per-event arrays require include_events=True.")
        return self.events.car

    @property
    def scar(self) -> np.ndarray:
        """Per-event SCAR vector (requires ``include_events=True``)."""
        if self.events is None:
            raise ValueError("Per-event arrays require include_events=True.")
        return self.events.scar

    @property
    def betas(self) -> np.ndarray:
        """Per-event OLS coefficient matrix of shape ``(N, K)``."""
        if self.events is None:
            raise ValueError("Per-event arrays require include_events=True.")
        return self.events.betas

    @classmethod
    def from_json(
        cls,
        payload: dict[str, Any],
        *,
        keep_calendar_time: bool = True,
    ) -> EventStudyResult:
        tests_raw = payload["tests"]
        test_keys = (
            "cross_sectional_t",
            "cda_t",
            "patell_z",
            "bmp_t",
            "kp_patell_z",
            "kp_bmp_t",
            "corrado_rank_z",
            "cowan_gsign_z",
        )
        tests = {k: TestResult.from_json(tests_raw[k]) for k in test_keys}

        est_w = payload["estimation_window"]
        ev_w = payload["event_window"]
        events = (
            EventSeries.from_json(payload["events"])
            if "events" in payload and payload["events"] is not None
            else None
        )
        ct_raw = payload.get("calendar_time") if keep_calendar_time else None
        ct = CalendarTimeReport.from_json(ct_raw) if ct_raw is not None else None

        return cls(
            model=str(payload["model"]),
            n_requested=int(payload["n_requested"]),
            n_included=int(payload["n_included"]),
            n_days=int(payload["n_days"]),
            n_securities=int(payload["n_securities"]),
            threads=int(payload["threads"]),
            estimation_window=(
                int(est_w["start"]),
                int(est_w["end"]),
                int(est_w["min_observations"]),
            ),
            event_window=(
                int(ev_w["start"]),
                int(ev_w["end"]),
                int(ev_w["min_observations"]),
            ),
            elapsed_ms=_as_float(payload.get("elapsed_ms")),
            load_ms=_as_opt_float(payload.get("load_ms")),
            compute_ms=_as_opt_float(payload.get("compute_ms")),
            caar=_as_float(payload["caar"]),
            sum_of_aar=_as_float(payload["sum_of_aar"]),
            car_std_dev=_as_float(payload["car_std_dev"]),
            cross_sectional_t=_as_float(payload["cross_sectional_t"]),
            cda_t=_as_float(payload["cda_t"]),
            patell_z=_as_float(payload["patell_z"]),
            bmp_t=_as_float(payload["bmp_t"]),
            kp_patell_z=_as_float(payload["kp_patell_z"]),
            kp_bmp_t=_as_float(payload["kp_bmp_t"]),
            corrado_rank_z=_as_float(payload["corrado_rank_z"]),
            cowan_gsign_z=_as_float(payload["cowan_gsign_z"]),
            mean_bhar=_as_float(payload["mean_bhar"]),
            bhar_t_sa=_as_float(payload["bhar_t_sa"]),
            kp_mean_correlation=_as_float(payload["kp_mean_correlation"]),
            kp_patell_vif=_as_float(payload["kp_patell_vif"]),
            kp_bmp_adjustment_factor=_as_float(payload["kp_bmp_adjustment_factor"]),
            tests=tests,
            corrado_rank_std_dev=_as_float(tests_raw["corrado_rank_std_dev"]),
            corrado_combined_days=int(tests_raw["corrado_combined_days"]),
            cowan_positive_count=int(tests_raw["cowan_positive_count"]),
            cowan_estimation_positive_fraction=_as_float(
                tests_raw["cowan_estimation_positive_fraction"]
            ),
            cowan_exact_binomial_p=_as_float(tests_raw["cowan_exact_binomial_p"]),
            correlation=CorrelationSummary.from_json(payload["correlation_summary"]),
            bhar=BharReport.from_json(payload["bhar"]),
            daily=DailySeries.from_json(payload.get("daily", [])),
            events=events,
            calendar_time=ct,
            raw=payload,
        )

    def summary(self) -> str:
        """Format a concise publication-ready ASCII summary table."""
        lines = [
            (
                f"eventstudy-rs | model={self.model} | N={self.n_included}/{self.n_requested} "
                f"| est=[{self.estimation_window[0]}, {self.estimation_window[1]}] "
                f"| ev=[{self.event_window[0]}, {self.event_window[1]}] "
                f"| elapsed={self.elapsed_ms:.2f} ms"
            ),
            "-" * 74,
            (
                f"CAAR: {self.caar:+.6f} (SD={self.car_std_dev:.6f}) | "
                f"Mean BHAR: {self.mean_bhar:+.6f} (t_sa={self.bhar_t_sa:+.4f})"
            ),
            (
                f"KP r_bar: {self.kp_mean_correlation:+.6f} "
                f"(VIF={self.kp_patell_vif:.2f}, cohorts={self.correlation.n_cohorts})"
            ),
            "-" * 74,
            f"{'Test Statistic':<34} {'Stat':>12} {'Two-Sided p':>14} {'df':>10}",
            "-" * 74,
        ]
        labels = [
            ("cross_sectional_t", "Cross-Sectional t"),
            ("cda_t", "Brown-Warner CDA t"),
            ("patell_z", "Patell (1976) Z"),
            ("bmp_t", "BMP (1991) t"),
            ("kp_patell_z", "Kolari-Pynnonen Patell Z"),
            ("kp_bmp_t", "Kolari-Pynnonen BMP t"),
            ("corrado_rank_z", "Corrado (1989) Rank Z"),
            ("cowan_gsign_z", "Cowan (1992) Generalized Sign Z"),
        ]
        for key, label in labels:
            tr = self.tests[key]
            df_s = "-" if tr.df is None else f"{tr.df:.1f}"
            lines.append(f"{label:<34} {tr.statistic:>+12.4f} {tr.p_value:>14.6g} {df_s:>10}")
        if self.calendar_time is not None:
            ct = self.calendar_time
            lines.append("-" * 74)
            lines.append(
                f"Calendar-Time Alpha: {ct.alpha:+.6f} (NW SE={ct.alpha_se:.6f}, "
                f"t={ct.alpha_t:+.4f}, p={ct.p_value:.6g}, L={ct.newey_west_lag}, T={ct.n_periods})"
            )
        return "\n".join(lines)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``eventstudy`` Rust CLI binary.

    Resolution order:
      1. Explicit ``binary`` argument.
      2. ``EVENTSTUDY_BIN`` environment variable.
      3. ``CARGO_TARGET_DIR/{release,debug}/{eventstudy,eventstudy-cli}``.
      4. Repository-local ``target/{release,debug}/{eventstudy,eventstudy-cli}``.
      5. Current working directory ``target/{release,debug}/{eventstudy,eventstudy-cli}``.
      6. System ``PATH`` (``eventstudy`` or ``eventstudy-cli``).
    """
    if binary is not None:
        p = Path(binary).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        resolved = shutil.which(str(binary))
        if resolved:
            return Path(resolved)
        raise FileNotFoundError(f"Specified eventstudy binary is not executable: {p}")

    env_bin = os.environ.get("EVENTSTUDY_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"EVENTSTUDY_BIN does not point to an executable binary: {p}")

    suffix = ".exe" if os.name == "nt" else ""
    names = (f"eventstudy{suffix}", f"eventstudy-cli{suffix}")

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct_dir = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in names:
                candidates.append(ct_dir / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for base in (repo_root, Path.cwd()):
        for profile in ("release", "debug"):
            for name in names:
                candidates.append(base / "target" / profile / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    for name in ("eventstudy", "eventstudy-cli"):
        found = shutil.which(name)
        if found:
            return Path(found)

    raise FileNotFoundError(
        "Could not locate compiled `eventstudy` binary. Build it with "
        "`cargo build --release` or set EVENTSTUDY_BIN=/path/to/eventstudy."
    )


def _format_cell(val: Any) -> str:
    """Format a scalar Python/NumPy value for RFC-4180 CSV with full IEEE-754 precision."""
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "1" if bool(val) else "0"
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return "" if not math.isfinite(fval) else repr(fval)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    s = str(val)
    return "" if s in ("nan", "NaN", "None", "<NA>", "NaT") else s


def _write_table_csv(table: Any, dest: Path) -> Path:
    """Marshal a DataFrame, column mapping, or row-dict sequence into ``dest`` CSV."""
    if isinstance(table, (str, os.PathLike)):
        src = Path(table)
        if not src.exists():
            raise FileNotFoundError(f"Input path does not exist: {src}")
        return src

    # Duck-typed pandas / polars DataFrame support with zero hard dependency.
    to_csv = getattr(table, "to_csv", None)
    if callable(to_csv):
        try:
            to_csv(dest, index=False)
        except TypeError:
            # Polars DataFrame.write_csv / signature without index=
            to_csv(dest)
        return dest

    write_csv = getattr(table, "write_csv", None)
    if callable(write_csv):
        write_csv(dest)
        return dest

    if isinstance(table, Mapping):
        headers = [str(k) for k in table]
        if not headers:
            raise ValueError("Input column dictionary is empty.")
        cols = [list(v) for v in table.values()]
        n_rows = len(cols[0])
        if any(len(c) != n_rows for c in cols):
            raise ValueError("All columns in input mapping must have equal length.")
        with dest.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for i in range(n_rows):
                writer.writerow([_format_cell(col[i]) for col in cols])
        return dest

    if isinstance(table, Sequence) and not isinstance(table, (str, bytes, bytearray)):
        if len(table) == 0:
            raise ValueError("Input row sequence is empty.")
        first = table[0]
        if not isinstance(first, Mapping):
            raise TypeError(
                "Expected sequence of row mappings (dict[str, Any]), column mapping, "
                "DataFrame, or CSV path."
            )
        headers = [str(k) for k in first]
        with dest.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in table:
                writer.writerow([_format_cell(row.get(h)) for h in headers])
        return dest

    raise TypeError(
        f"Unsupported input type {type(table).__name__!r}. Provide a CSV/directory path, "
        "DataFrame, dict of columns, or sequence of row dicts."
    )


def _invoke_cli(cmd: list[str], output_json: Path | None = None) -> dict[str, Any]:
    """Execute the Rust CLI subprocess and decode JSON output."""
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise EventStudyError(f"eventstudy CLI failed ({proc.returncode}): {err}")

    raw_text = (
        output_json.read_text(encoding="utf-8")
        if output_json is not None and output_json.is_file()
        else proc.stdout
    )
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise EventStudyError(f"Failed to decode JSON from eventstudy CLI: {exc}") from exc


def run_event_study(
    data: Any = None,
    *,
    factors: Any = None,
    returns: Any = None,
    events: Any = None,
    model: str | None = None,
    est_start: int | None = None,
    est_end: int | None = None,
    est_min: int | None = None,
    ev_start: int | None = None,
    ev_end: int | None = None,
    scar: str = "exact",
    patell: str = "sum_variance",
    bmp_dof_rescale: bool = False,
    kp_overlap: str = "estimation",
    bhar_reps: int = 2000,
    bhar_seed: int = 20260101,
    threads: int | None = None,
    calendar_time: bool = False,
    include_events: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> EventStudyResult:
    """Run the compiled Rust event-study engine and return NumPy-backed results.

    Provide either a single unified panel via ``data`` (CSV path, directory path,
    DataFrame, column dict, or list of row dicts) OR separate ``factors``,
    ``returns``, and ``events`` tables.

    Parameters
    ----------
    data:
        Unified panel CSV/directory path, DataFrame, dict of columns, or list of dicts.
    factors, returns, events:
        Separate factor, security-return, and event-schedule tables (mutually exclusive
        with ``data``).
    model:
        Factor model name: ``mm``, ``mm_excess``, ``ff3``, ``carhart4``, ``ff5``,
        ``ff6``, ``cmr``, or ``mam``. ``None`` auto-detects from factor columns.
    est_start, est_end, est_min:
        Estimation window offsets and minimum required observations.
    ev_start, ev_end:
        Event window offsets (inclusive).
    scar:
        ``"exact"`` (default, exact forecast-error covariance) or ``"sum_of_sar"``.
    patell:
        ``"sum_variance"`` (default) or ``"unit_rescaled"``.
    bmp_dof_rescale:
        Apply Kolari-Pynnonen finite-sample DOF rescaling to BMP SCARs.
    kp_overlap:
        ``"estimation"`` (default) or ``"event_window"``.
    bhar_reps, bhar_seed:
        BHAR subsample bootstrap replications (``0`` disables) and deterministic seed.
    threads:
        Worker thread count (``None`` uses hardware parallelism).
    calendar_time:
        Include Calendar-Time Portfolio Alpha with Newey-West HAC standard errors.
    include_events:
        When ``True`` (default), returns per-event NumPy arrays (``events.car``,
        ``events.scar``, ``events.bhar``, ``events.betas``, etc.) via the CLI's
        ``parity`` subcommand. Set ``False`` on very large panels to skip per-event
        JSON serialization and invoke ``estimate``.
    binary:
        Optional explicit path to the compiled ``eventstudy`` binary.
    """
    has_unified = data is not None
    has_separate = any(x is not None for x in (factors, returns, events))
    if has_unified == has_separate:
        raise ValueError(
            "Provide either `data` (unified panel/path) OR all three of "
            "`factors`, `returns`, and `events`."
        )
    if has_separate and any(x is None for x in (factors, returns, events)):
        raise ValueError("Separate-panel mode requires `factors`, `returns`, and `events`.")

    if model is not None and model.lower() not in _VALID_MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {sorted(_VALID_MODELS)}")
    if scar not in _VALID_SCAR:
        raise ValueError(f"Invalid scar={scar!r}; expected one of {sorted(_VALID_SCAR)}")
    if patell not in _VALID_PATELL:
        raise ValueError(f"Invalid patell={patell!r}; expected one of {sorted(_VALID_PATELL)}")
    if kp_overlap not in _VALID_KP_OVERLAP:
        raise ValueError(
            f"Invalid kp_overlap={kp_overlap!r}; expected one of {sorted(_VALID_KP_OVERLAP)}"
        )
    if bhar_reps < 0:
        raise ValueError("bhar_reps must be >= 0")
    if threads is not None and threads < 1:
        raise ValueError("threads must be >= 1")

    bin_path = find_binary(binary)

    with tempfile.TemporaryDirectory(prefix="eventstudy_py_") as tmp:
        tmp_dir = Path(tmp)
        out_json = tmp_dir / "result.json"

        if has_unified:
            input_path = _write_table_csv(data, tmp_dir / "panel.csv")
        else:
            panel_dir = tmp_dir / "panel_dir"
            panel_dir.mkdir()
            for fname, obj in (
                ("factors.csv", factors),
                ("returns.csv", returns),
                ("events.csv", events),
            ):
                target = panel_dir / fname
                written = _write_table_csv(obj, target)
                if written != target:
                    shutil.copy2(written, target)
            input_path = panel_dir

        subcommand = "parity" if include_events else "estimate"
        cmd: list[str] = [
            str(bin_path),
            subcommand,
            "--input",
            str(input_path),
            "--output",
            str(out_json),
            "--scar",
            scar,
            "--patell",
            patell,
            "--kp-overlap",
            kp_overlap,
            "--bhar-reps",
            str(int(bhar_reps)),
            "--bhar-seed",
            str(int(bhar_seed)),
        ]
        if model is not None:
            cmd.extend(["--model", model])
        if est_start is not None:
            cmd.extend(["--est-start", str(int(est_start))])
        if est_end is not None:
            cmd.extend(["--est-end", str(int(est_end))])
        if est_min is not None:
            cmd.extend(["--est-min", str(int(est_min))])
        if ev_start is not None:
            cmd.extend(["--ev-start", str(int(ev_start))])
        if ev_end is not None:
            cmd.extend(["--ev-end", str(int(ev_end))])
        if bmp_dof_rescale:
            cmd.append("--bmp-dof-rescale")
        if threads is not None:
            cmd.extend(["--threads", str(int(threads))])
        if calendar_time and subcommand == "estimate":
            cmd.append("--calendar-time")

        payload = _invoke_cli(cmd, output_json=out_json)

    return EventStudyResult.from_json(payload, keep_calendar_time=calendar_time)


def run_calendar_time(
    factors: Any,
    returns: Any,
    events: Any,
    *,
    model: str = "ff5",
    ev_start: int = -5,
    ev_end: int = 5,
    binary: str | os.PathLike[str] | None = None,
) -> CalendarTimeReport:
    """Run standalone Calendar-Time Portfolio Alpha with Newey-West HAC SEs."""
    if model.lower() not in _VALID_MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {sorted(_VALID_MODELS)}")
    bin_path = find_binary(binary)

    with tempfile.TemporaryDirectory(prefix="eventstudy_ct_") as tmp:
        tmp_dir = Path(tmp)
        f_path = _write_table_csv(factors, tmp_dir / "factors.csv")
        r_path = _write_table_csv(returns, tmp_dir / "returns.csv")
        e_path = _write_table_csv(events, tmp_dir / "events.csv")
        out_json = tmp_dir / "ct.json"

        cmd = [
            str(bin_path),
            "calendar-time",
            "--factors",
            str(f_path),
            "--returns",
            str(r_path),
            "--events",
            str(e_path),
            "--model",
            model,
            "--ev-start",
            str(int(ev_start)),
            "--ev-end",
            str(int(ev_end)),
            "--output",
            str(out_json),
            "--json",
        ]
        payload = _invoke_cli(cmd, output_json=out_json)

    return CalendarTimeReport.from_json(payload)


def run_demo(
    *,
    events: int = 200,
    days: int = 500,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> EventStudyResult:
    """Run the built-in deterministic FF5 corporate finance event study demo."""
    bin_path = find_binary(binary)
    cmd = [
        str(bin_path),
        "demo",
        "--events",
        str(int(events)),
        "--days",
        str(int(days)),
        "--json",
    ]
    if threads is not None:
        cmd.extend(["--threads", str(int(threads))])
    payload = _invoke_cli(cmd)
    return EventStudyResult.from_json(payload, keep_calendar_time=True)


def _main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--doctest" in args:
        import doctest

        failures, attempted = doctest.testmod(verbose=True)
        print(f"Doctests: {attempted - failures}/{attempted} passed.")
        return 1 if failures else 0

    repo_root = Path(__file__).resolve().parents[2]
    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    if parity_csv.is_file():
        res = run_event_study(parity_csv, model="ff5", bhar_reps=200, calendar_time=True)
    else:
        res = run_demo(events=100, days=400)

    print(res.summary())
    print(
        f"\nNumPy daily.aar shape={res.daily.aar.shape}, "
        f"daily.cumulative_aar[-1]={res.daily.cumulative_aar[-1]:+.6f}"
    )
    if res.events is not None:
        print(
            f"NumPy events.car shape={res.events.car.shape}, "
            f"events.betas shape={res.events.betas.shape}, "
            f"mean(events.car)={float(np.mean(res.events.car)):+.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
