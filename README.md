# eventstudy-rs

**High-throughput corporate finance event study engine in pure base Rust — zero external dependencies, strict IEEE-754 `f64` accuracy, and cross-engine numerical parity verified to `≤ 1e-12` against Python, R 4.6.2, and StataNow 19.5 SE.**

`eventstudy-rs` eliminates the computational and numerical-reliability bottlenecks of large-scale, calendar-clustered corporate finance event studies (banking crises, regulatory announcements, M&A waves, earnings shocks). It executes multi-factor estimation-window OLS (Market Model, FF3, Carhart 4, FF5, FF6, custom $p$-factor), exact out-of-sample forecast-error covariance, Patell (1976), Boehmer–Musumeci–Poulsen (1991, BMP), **exact Kolari–Pynnönen (2010) cross-sectional residual correlation adjustment**, Corrado (1989) rank, Cowan (1992) generalized sign, Buy-and-Hold Abnormal Returns (BHAR) with Lyon–Barber–Tsai (1999) skewness-adjusted bootstrap inference, and Calendar-Time Portfolio Alpha with Newey–West (1987) HAC standard errors.

---

## Why Pure Base Rust

Most econometric packages pull dozens of transitive crates, C/Fortran BLAS/LAPACK bindings, or interpreter runtimes that complicate replication archives and introduce platform-dependent numerical drift. `eventstudy-rs` takes the minimal-surface approach:

- **Zero external dependencies:** `crates/eventstudy-core/Cargo.toml` has an **empty `[dependencies]` table**. `crates/eventstudy-cli/Cargo.toml` depends solely on `eventstudy-core` — no `clap`, `serde`, `rand`, `rayon`, or BLAS/LAPACK crates. All linear algebra, special functions, CSV/JSON I/O, CLI parsing, deterministic PRNG, and multi-core scheduling (`std::thread::scope`) live in Rust `std`.
- **No unsafe code or panic paths:** Both crates enforce `#![forbid(unsafe_code)]`. Zero `unwrap()`, `expect()`, or panic macros exist in library or CLI source; every failure returns `Result<T, EventstudyError>`.
- **Numerical discipline:** Column-pivoted Householder QR factorization avoids squaring the design-matrix condition number on correlated factors (e.g., HML/CMA in FF5); Neumaier compensated summation and two-pass/Welford moments prevent cancellation; special functions use Cody (1969) rational `erfc`, cancellation-free Lanczos `ln_gamma` ratios, and modified Lentz continued-fraction incomplete beta.
- **Bit-for-bit cross-architecture reproducibility:** On the 10,000-event benchmark, `rust_m5` (Apple M5) and `rust_mm4` (Apple M4) match to `0.000e+00` across all 12 headline statistics.

---

## Live Measured Benchmarks (`benchmarks/results.json`)

Measured `2026-12-29T05:02:24Z` on `benchmarks/data/scale.csv`: **10,000 corporate events** across **2,500 real Cboe VIX trading days** (`2007-01-03` to `2016-12-05`), **50 crisis clusters × 200 real FDIC-insured banks**, Fama–French 5-Factor model ($K = 6$), estimation window `[-250, -11]`, event window `[-5, +5]`, exact Kolari–Pynnönen correlation adjustment (`11,675,000` overlapping pairs), Corrado rank, Cowan generalized sign, and `2,000` BHAR bootstrap replications.

| Engine & Version | Host / CPU | Threads | Warm Runs | CSV Load (ms) | Compute Median (ms) | Total (ms) | Throughput (events/s) | Speedup vs Rust (Compute) | Max Abs Diff vs `rust_m5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rust (`eventstudy-rs`)** | `dulalm5` (Apple M5) | 10 | 3 | `177.41` | **`37.45`** | `214.86` | `267,005` | `1.00x` (M5 baseline) | `0.000e+00` |
| **Rust (`eventstudy-rs`)** | `macmini` (`mm4`, Apple M4) | 10 | 3 | `213.16` | **`45.57`** | `258.73` | `219,460` | `1.00x` (M4 baseline) | `0.000e+00` |
| **R 4.6.2** (`data.table 1.18.6.1`, `sandwich 3.1.3`) | `dulalm5` (Apple M5) | — | 3 | `96.00` | `423.00` | `519.00` | `23,641` | **`11.29x` slower** (same-host M5) | `6.608e-13` |
| **Python 3.12.3** (`NumPy 2.6.0`, `Pandas 3.1.2`, `statsmodels 0.15.0`) | `agentbox3` (`b3`, Ryzen 7 6800H) | — | 3 | `611.12` | `693.41` | `1,304.53` | `14,421` | `18.51x` vs M5 / `15.22x` vs M4 *(cross-host)* | `2.842e-14` |
| **StataNow 19.5 SE** (`regress` loop + Mata) | `macmini` (`mm4`, Apple M4) | — | 1\* | `1,046.00` | `38,578.00` | `39,624.00` | `259` | **`846.6x` slower** (same-host M4) | `3.553e-14` |

**Raw timing & fleet notes (exclusively from `benchmarks/results.json`):**
- **Warm run vectors (ms):** `rust_m5` `[39.896, 37.452, 35.944]` (cold `36.029 ms`); `rust_mm4` `[45.566, 47.957, 45.089]` (cold `39.235 ms`); `r_m5` `[453.0, 423.0, 400.0]`; `python_b3` `[757.073, 657.385, 693.414]` (cold `802.356 ms`, peak RSS `417.94 MiB`); `stata_mm4` `[38578]` (\*capped at 1 iteration instead of 3 to stay within the 60 s batch timeout, per `scale_note` in `benchmarks/results.json`).
- **Same-host total-time speedups (load + compute):** Rust vs R 4.6.2 on M5 = **`2.42x`** (`519.00 / 214.86 ms`); Rust vs StataNow 19.5 SE on M4 = **`153.1x`** (`39,624.00 / 258.73 ms`). Cross-host compute ratio vs StataNow (`mm4`) on `rust_m5` = `1,030.1x`.
- **Skipped / uncaptured fleet slots:** `rust_b3`, `rust_parity`, `rust_m4`, `python_m4`, and `rust_ms5` are `null` in `benchmarks/results.json` (`m4_rc = -1`, `ms5_rc = -1`; the Stage 8 sweep did not populate `rust_b3` or `rust_parity`). Consequently, Python comparisons against `rust_m5`/`rust_mm4` are explicitly labeled cross-host. (The separate Stage 7 audit in `docs/AUDIT_REPORT.md` ran `compare_parity.py` live on `b3` and verified Rust vs Python on `parity.csv` to `max_abs_diff = 4.263e-14`.)
- **Benchmark fairness note:** On `scale.csv`, `bench_python.py` and `bench_r.R` group events by crisis date and run only **50** batched QR factorizations, whereas `eventstudy-rs` executes all **10,000** full per-event column-pivoted Householder QR factorizations and $(X^\top X)^{-1}$ inversions — yet still delivers **`11.29x`** compute speedup over R on the same M5 host and **`846.6x`** over StataNow on the same M4 host.

### Empirical Result Snapshot: Why Kolari–Pynnönen (2010) Matters

Both benchmark panels exhibit calendar clustering and correlated cross-sectional residuals. Naive independence-based tests severely over-reject the null; the exact Kolari–Pynnönen adjustment inflates variance appropriately.

| Metric | `scale.csv` (10,000 events, `rust_m5`) | `parity.csv` (200 events, fall 2008 Lehman era) |
|---|---:|---:|
| `CAAR` | `-0.025811` (`-2.581%`) | `-0.038345` (`-3.834%`) |
| Cross-Sectional `t` | `-42.2415` | `-8.7907` |
| Brown–Warner `CDA t` | `-5.8994` | `-4.1876` |
| Patell `Z` | `-47.0984` | `-9.7179` |
| BMP `t` | `-44.6987` | `-9.1425` |
| Mean residual corr. $\bar{r}$ | `0.066439` (`11,675,000` pairs, `50` cohorts) | `0.241714` (`19,900` pairs, `10` cohorts) |
| KP Patell VIF $1 + (N-1)\bar{r}$ | `665.33` | `49.10` |
| **KP-Patell `Z`** (*p*-value) | **`-1.8259`** (`0.0679`) | **`-1.3868`** (`0.1655`) |
| **KP-BMP `t`** (*p*-value) | **`-1.6744`** (`0.0941`) | **`-1.1362`** (`0.2573`) |
| Corrado Rank `Z` (*p*-value) | `-3.9302` (`8.49e-5`) | `-3.2053` (`0.00135`) |
| Cowan GSign `Z` | `-36.6215` | `-6.5985` |
| Mean `BHAR` / Skewness-Adj. $t_{\text{sa}}$ | `-0.026075` / `-41.5693` | `-0.038838` / `-8.8753` |
| Calendar-Time $\hat{\alpha}_p$ (NW `L=3`, `T=66`) | — | `-0.003240` (`SE = 0.001179`, `t = -2.7480`, `p = 0.00791`, $R^2 = 0.9666$) |

*`scale.csv` values from `engines.rust_m5` (KP p-values and VIF from `engines.python_b3.scale`); `parity.csv` values from `engines.python_b3.parity` (`r_m5` and `stata_mm4` agree to `≤ 1.60e-14`).*

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, degrees-of-freedom conventions, edge-case guards, and complexity bounds are documented in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

### 1. Normal-Return Models (Estimation-Window OLS)

For each event $i$ over valid estimation-window dates $\mathcal{E}_i$ ($M_i = |\mathcal{E}_i|$, strictly preceding the event window $\mathcal{W}_i$ of size $W_i = |\mathcal{W}_i|$):

$$y_{i,t} = \mathbf{x}_{i,t}^\top \boldsymbol{\theta}_i + \varepsilon_{i,t}, \qquad \hat{\sigma}_{\varepsilon_i}^2 = \frac{\|\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\theta}}_i\|_2^2}{M_i - K}.$$

Implemented models (9 variants): `MarketAdjusted` ($K=0$), `ConstantMean` ($K=1$), `MarketModel` ($K=2$), `MarketModelExcess` ($K=2$), `FamaFrench3` ($K=4$), `Carhart4` ($K=5$), `FamaFrench5` ($K=6$), `FamaFrench6` ($K=7$), and `Custom(p)` ($K=p+1$).

All regressions with $K \ge 1$ are solved via **column-pivoted Householder QR**:

$$\mathbf{X}_i \mathbf{P}_i = \mathbf{Q}_i \begin{bmatrix} \mathbf{R}_i \\ \mathbf{0} \end{bmatrix}, \qquad \mathbf{v}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{v} = \|\mathbf{z}\|_2^2 \ge 0 \quad (\mathbf{R}_i^\top \mathbf{z} = \mathbf{P}_i^\top \mathbf{v}),$$

guaranteeing strict non-negativity of forecast-error variance factors without ever forming $\mathbf{X}_i^\top \mathbf{X}_i$.

### 2. Abnormal Returns & Exact Forecast-Error Covariance

With event-window abnormal returns $\widehat{\mathbf{AR}}_i = \mathbf{y}_i^* - \mathbf{X}_i^* \hat{\boldsymbol{\theta}}_i$ and regressor sum $\mathbf{s}_i = {\mathbf{X}_i^*}^\top \mathbf{1}_{W_i}$:

$$C_{i,\tau} = 1 + \mathbf{x}_{i,\tau}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{x}_{i,\tau}, \qquad C_i^{\text{CAR}} = W_i + \mathbf{s}_i^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{s}_i,$$

$$CAR_i = \sum_{t \in \mathcal{W}_i} AR_{i,t}, \qquad SCAR_i^{\text{exact}} = \frac{CAR_i}{\hat{\sigma}_{\varepsilon_i} \sqrt{C_i^{\text{CAR}}}}, \qquad CAAR = \frac{1}{N} \sum_{i=1}^N CAR_i.$$

Both `ScarMethod::ExactCovariance` (default; Mikkelson & Partch 1988, Salinger 1992, Kolari & Pynnönen 2010 Eq. 4) and classical Patell `ScarMethod::SumOfSar` are supported.

### 3. Buy-and-Hold Abnormal Returns (BHAR)

$$BHAR_i = \prod_{t \in \mathcal{W}_i} (1 + R_{i,t}) - \prod_{t \in \mathcal{W}_i} (1 + E[R_{i,t}]),$$

evaluated via compensated log-space $1 + \operatorname{expm1}(\sum \operatorname{ln1p}(r_t))$ with exact direct-multiplication fallback when any $r_t \le -1.0$ (e.g., equity wipeouts in bank failures). Inference implements Johnson (1978) / Lyon, Barber & Tsai (1999, Eq. 5):

$$t_{\text{sa}} = \sqrt{N} \left( S + \frac{1}{3} \hat{\gamma} S^2 + \frac{1}{6 N} \hat{\gamma} \right), \qquad S = \frac{\overline{BHAR}}{s_{BHAR}}, \quad \hat{\gamma} = \frac{\sum (BHAR_i - \overline{BHAR})^3}{N s_{BHAR}^3},$$

alongside deterministic `Xoshiro256PlusPlus` subsample bootstrapping ($n_b = \lfloor 0.25 N \rfloor$, Phipson–Smyth $p$-value $(1 + \text{exceed}) / (B + 1)$).

### 4. Calendar-Time Portfolio Alpha (CTPA)

Active event firms on each calendar date $t$ with $N_t \ge N_{\min}$ form Equal-Weighted or Value-Weighted portfolios regressed on factor excess returns:

$$R_{p,t} - R_{f,t} = \alpha_p + \mathbf{f}_t^\top \boldsymbol{\beta}_p + u_t,$$

via OLS, WLS($N_t$), or WLS($\sqrt{N_t}$). Standard errors support classical homoskedastic or Newey–West (1987, 1994) Bartlett-kernel HAC covariance with automatic lag $L = \lfloor 4 (T_p / 100)^{2/9} \rfloor$, exact weighted score vectors $\tilde{u}_t \tilde{\mathbf{z}}_t = \omega_t \hat{u}_t \mathbf{z}_t$, and finite-sample scaling $T_p / (T_p - K)$.

### 5. Parametric Test Battery

- **Cross-Sectional $t$** ($df = N - 1$) and **Brown–Warner (1980, 1985) CDA $t$** (using relative-day estimation portfolio series $\hat{S}_{\text{CDA}}$).
- **Patell (1976) $Z$** (`SumVariance` and `UnitRescaled`, requiring $\nu_i = M_i - K > 2$):
  $$Z_{\text{Patell}} = \frac{\sum_{i=1}^N SCAR_i}{\sqrt{\sum_{i=1}^N \frac{M_i - K}{M_i - K - 2}}}.$$
- **Boehmer, Musumeci & Poulsen (1991, BMP) $t$:** Robust to event-induced variance shifts ($t_{\text{BMP}} = \sqrt{N}\,\bar{z} / S_z$, optional finite-sample DOF rescaling).
- **Kolari & Pynnönen (2010, RFS) cross-sectional correlation adjustment:**
  $$t_{\text{KP-BMP}} = t_{\text{BMP}} \sqrt{\frac{1 - \bar{r}}{1 + (N - 1)\bar{r}}}, \qquad Z_{\text{KP-Patell}} = \frac{Z_{\text{Patell}}}{\sqrt{1 + (N - 1)\bar{r}}}.$$
  Rather than materializing an $O(N^2)$ dense correlation matrix (`~800 MB` at $N = 10{,}000$), `eventstudy-core` partitions events into calendar-mask cohorts $C_1, \dots, C_G$ and computes $\bar{r}$ **identically** via normalized residual cohort-sum dot products in $O(NM)$ memory — matching explicit dense $\binom{N}{2}$ enumeration to machine precision (`5.551e-17` Python, `4.441e-16` R, `3.886e-16` StataNow on `parity.csv`).

### 6. Non-Parametric Test Battery

- **Corrado (1989) & Corrado–Zivney (1992) Rank Test:** Ascending mid-ranks $K_{i,t}$ over combined window $\mathcal{E}_i \cup \mathcal{W}_i$, $U_{i,t} = K_{i,t} / (T_i + 1)$, time-series standard deviation $S(U)$ with divisor $T_{\text{rel}}$, and multi-day Campbell & Wasley (1993, Eq. 9) statistic $Z_{\text{Corrado}}(\tau_1, \tau_2) = \sum_\tau \tilde{U}_\tau / (\sqrt{L_2^*} S(U))$.
- **Cowan (1992) Generalized Sign Test:** Estimates baseline positive-return frequency $\hat{p} = \frac{1}{N} \sum \hat{p}_i$ from estimation windows; reports $Z_{\text{GSign}} = (w - N\hat{p}) / \sqrt{N\hat{p}(1-\hat{p})}$ and exact two-sided binomial $p$-value via the regularized incomplete beta function.

### Primary Academic References

- **MacKinlay, A. C. (1997).** Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13–39.
- **Boehmer, E., Musumeci, J., & Poulsen, A. B. (1991).** Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2), 253–272.
- **Kolari, J. W., & Pynnonen, S. (2010).** Event study testing with cross-sectional correlation of abnormal returns. *The Review of Financial Studies*, 23(11), 3996–4025.
- **Corrado, C. J. (1989).** A nonparametric test for abnormal security-price performance in event studies. *Journal of Financial Economics*, 23(2), 385–395.
- Additional estimators: Patell (1976, *JAR*); Brown & Warner (1980, 1985, *JFE*); Mikkelson & Partch (1988, *JFQA*); Salinger (1992, *JFQA*); Corrado & Zivney (1992, *JFQA*); Cowan (1992, *RQFA*); Campbell & Wasley (1993, *JFE*); Fama & French (1993, *JFE*; 2015, *JFE*; 2018, *JFE*); Carhart (1997, *JF*); Barber & Lyon (1997, *JFE*); Fama (1998, *JFE*); Lyon, Barber & Tsai (1999, *JF*); Mitchell & Stafford (2000, *JB*); Newey & West (1987, *Econometrica*; 1994, *REStud*).

---

## Quick Start

### Build from Source (Zero Dependencies, Offline)

Requires only a standard Rust toolchain (`rustc` / `cargo`, edition 2021). No network access or crate registry download is needed:

```bash
cargo build --release
# Produces target/release/eventstudy
```

### CLI Usage

```bash
# Self-contained synthetic corporate finance event study
target/release/eventstudy demo --events 200 --days 500

# Full FF5 event study + Calendar-Time Portfolio Alpha (Newey-West HAC)
target/release/eventstudy estimate \
  --input benchmarks/data/parity.csv \
  --model ff5 \
  --calendar-time \
  --output out.json

# Exact parity JSON output (coefficients, SEs, daily aggregates, all tests, per-event rows)
target/release/eventstudy parity \
  --input benchmarks/data/parity.csv \
  --output parity_out.json

# End-to-end cold + warm timing benchmark (10,000 events, 2,000 BHAR bootstrap reps)
target/release/eventstudy bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --bhar-reps 2000
```

Separate factor/return/event CSV panels are supported directly via `eventstudy run` and `eventstudy calendar-time` (`--factors`, `--returns`, `--events`). Run `target/release/eventstudy help` for the complete flag reference.

### Rust Library API

```rust
use std::path::Path;
use eventstudy_core::io::load_study_input;
use eventstudy_core::{
    CalendarTimeConfig, EstimationWindow, EventStudyEngine, EventWindow, FactorModel, StudyConfig,
};

fn main() -> eventstudy_core::Result<()> {
    let data = load_study_input(Path::new("benchmarks/data/parity.csv"))?;
    let config = StudyConfig {
        model: FactorModel::FamaFrench5,
        estimation_window: EstimationWindow::new(-250, -11, 60),
        event_window: EventWindow::new(-5, 5, 1),
        ..StudyConfig::default()
    };

    let report = EventStudyEngine::new(config)?
        .with_calendar_time(CalendarTimeConfig::default())
        .run(&data.events, &data.returns, &data.factors)?;

    println!(
        "CAAR={:.6} PatellZ={:.4} BMPt={:.4} KP_BMPt={:.4} r_bar={:.4}",
        report.caar,
        report.parametric.patell_z.statistic,
        report.parametric.bmp_t.statistic,
        report.parametric.kp_bmp_t.statistic,
        report.parametric.correlation_summary.mean_correlation,
    );
    println!(
        "CorradoZ={:.4} GSignZ={:.4} BHAR_t_sa={:.4}",
        report.nonparametric.corrado_rank.cumulative.statistic,
        report.nonparametric.cowan_gsign.cumulative.statistic,
        report.bhar.t_skewness_adjusted,
    );
    if let Some(ct) = report.calendar_time {
        println!(
            "CTPA alpha={:.6} (SE={:.6}, t={:.4}, NW lag={:?}, T={})",
            ct.alpha, ct.alpha_std_error, ct.alpha_test.statistic, ct.newey_west_lag, ct.n_periods
        );
    }
    Ok(())
}
```

---

## Foreign Language Wrappers (Python, R & Stata)

Call the compiled `eventstudy` binary (`cargo build --release`) directly from Python, R, or Stata with **zero extra Rust crates** (no PyO3, extendr, or C plugins) and automatic CSV/JSON marshaling. Each wrapper locates `target/release/eventstudy` automatically, or honors `EVENTSTUDY_BIN=/path/to/eventstudy` (and an explicit binary path argument).

### Python (`wrappers/python/eventstudy_py.py`)

Marshals pandas/polars DataFrames, column dictionaries, row-dict sequences, CSV paths, or separate `(factors, returns, events)` tables and returns frozen dataclasses backed by `numpy.ndarray` series (`daily.tau`, `daily.aar`, `daily.cumulative_aar`, `events.car`, `events.scar`, `events.betas`, `events.bhar`). Requires only `numpy` and Python stdlib.

```python
import sys
sys.path.insert(0, "wrappers/python")
from eventstudy_py import run_event_study, run_calendar_time

res = run_event_study(
    "benchmarks/data/parity.csv",   # or a pandas DataFrame / dict of arrays
    model="ff5",
    est_start=-250,
    est_end=-11,
    ev_start=-5,
    ev_end=5,
    calendar_time=True,
)
print(res.summary())
print(res.daily.aar.shape, res.events.car.shape, res.events.betas.shape)
```

Verify with the built-in doctest suite and example runner:

```bash
python3 wrappers/python/eventstudy_py.py --doctest
python3 wrappers/python/eventstudy_py.py
```

### R (`wrappers/r/eventstudy.R`)

Marshals `data.frame` / `data.table` panels via `data.table::fwrite()` (with base `utils::write.csv()` fallback) and parses JSON output with `jsonlite` when installed or an embedded pure base-R RFC-8259 parser otherwise. Returns an S3 `"eventstudy_result"` list containing tidy data frames (`summary`, `tests`, `daily`, `events`) and structured `bhar`, `correlation`, and `calendar_time` components.

```r
source("wrappers/r/eventstudy.R")

res <- eventstudy(
  "benchmarks/data/parity.csv",   # or an in-memory data.frame / data.table
  model = "ff5",
  est_start = -250L,
  est_end = -11L,
  ev_start = -5L,
  ev_end = 5L,
  calendar_time = TRUE
)
print(res)
head(res$daily)
head(res$events)
```

Also provides `eventstudy_calendar_time(factors, returns, events, ...)` and `eventstudy_demo()`. Run `Rscript wrappers/r/eventstudy.R` for a standalone self-test.

### Stata (`wrappers/stata/eventstudy.ado`)

Exports the active dataset (respecting `[if]` / `[in]`) to a temporary CSV, calls the compiled `eventstudy` binary via `shell`, parses JSON in pure Mata (zero external SSC packages required), and posts all estimates, test statistics, p-values, and matrices into both `e()` and `r()`.

```stata
adopath ++ "wrappers/stata"
import delimited "benchmarks/data/parity.csv", clear

eventstudy, model(ff5) calendartime
ereturn list          // e(caar), e(kp_bmp_t), e(kp_bmp_p), e(kp_rbar), e(ct_alpha), ...
return list           // mirrored headline scalars in r()
matrix list e(tests)  // 8x5 table of parametric & non-parametric test statistics
matrix list e(daily)  // event-window daily AAR, CAAR, and daily test paths

* Custom CRSP/Compustat column names and subsamples:
eventstudy if year >= 2007, date(caldt) security(permno) return(ret) ///
    event(ann_flag) rf(rf) mkt(mktrf) smb(smb) hml(hml) ///
    model(ff3) eststart(-250) estend(-11) evstart(-5) evend(5)
```

---

## Numerical Parity, Data Provenance & Local Verification

### Cross-Engine Parity Summary (Target: `≤ 1e-10`)

| Comparison | Dataset | Source | Max Abs Diff | Worst Metric |
|---|---|---|---:|---|
| Rust (`rust_m5`) vs Rust (`rust_mm4`) | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`0.000e+00`** | exact across 12 headline stats |
| Rust (`rust_m5`/`mm4`) vs Python 3.12 (`python_b3`) | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`2.842e-14`** | `bmp_t` |
| Rust (`rust_m5`/`mm4`) vs StataNow 19.5 SE (`stata_mm4`) | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`3.553e-14`** | `cross_sectional_t` |
| Rust (`rust_m5`/`mm4`) vs R 4.6.2 (`r_m5`) | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`6.608e-13`** | `patell_z` |
| Python 3.12 vs StataNow 19.5 SE | `parity.csv` (200 events, full) | `benchmarks/results.json` | **`7.994e-15`** | `ev.scar` |
| Python 3.12 vs R 4.6.2 | `parity.csv` (200 events, full) | `benchmarks/results.json` | **`1.243e-14`** | `patell_z` |
| R 4.6.2 vs StataNow 19.5 SE | `parity.csv` (200 events, full) | `benchmarks/results.json` | **`1.599e-14`** | `patell_z` |
| Rust vs Python 3.12 (Stage 7 audit, incl. p-val rel. err) | `parity.csv` (200 events, full) | [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | **`4.263e-14`** | `max_pvalue_rel_diff = 1.497e-13` |
| Rust vs StataNow 19.5 SE (Stage 7 audit, incl. p-val rel. err) | `parity.csv` (200 events, full) | [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | **`8.527e-14`** | `max_pvalue_rel_diff = 2.122e-13` |

Exact Kolari–Pynnönen cohort-sum vs dense $N \times N$ correlation matrix checks on `parity.csv`: `5.551e-17` (Python), `4.441e-16` (R), `3.886e-16` (StataNow).

### Empirical Data Provenance

Benchmark trading calendars, bank cross-sections, risk-free rates, and crisis event schedules are anchored to primary public sources documented in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md): **Cboe Global Markets** daily VIX trading calendar (`5,823` days), **FDIC** Quarterly Call Reports (`20,000` rows, `502` institutions), **FinObservatory** crisis compilation (`6,622` events across Reinhart–Rogoff, IMF Laeven–Valencia, ESRB, JST, and GMD), **U.S. Treasury** daily par yield curve (`15,000` rows), and **Robert J. Shiller** *Irrational Exuberance* GS10 series (`1,867` months). Generated CSV panels (`benchmarks/data/*.csv`) are gitignored.

### Running Local Verification

CI runs 100% locally with zero `.github/workflows/`:

```bash
# 4-stage local CI: no .github/, rustfmt check, clippy -D warnings, release test suite (50 tests)
bash scripts/verify.sh

# Regenerate & verify full Rust vs Python (and StataNow if present) numerical parity
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Compute vs. CSV I/O:** On `scale.csv` (`93.5 MB`, 10,000 events), pure-std CSV parsing takes `177.41 ms` on M5 (`213.16 ms` on M4) while the entire econometric + test + bootstrap compute takes `37.45 ms` (`45.57 ms` on M4). Single-shot CLI invocations are I/O-bound (`2.42x` total speedup vs R's `data.table::fread`); embedding `eventstudy-core` in memory or sweeping specifications/bootstraps captures the full `11.29x`–`846.6x` compute advantage.
- **Single-core vs. multi-core scaling:** `std::thread::scope` parallelizes per-event QR OLS, Corrado mid-rank sorting, KP cohort-pair accumulation, and BHAR bootstrap across `num_threads` (default `available_parallelism()`). Calendar-Time Portfolio Alpha runs single-threaded because $T_p \le 2{,}500$ finishes in `< 1 ms`. Pass `--threads 1` for deterministic single-core runs on small panels ($N \le 50$).
- **Algorithmic trade-off:** `eventstudy-core` executes full per-event column-pivoted Householder QR rather than assuming shared cluster design matrices. This handles arbitrary per-event missing dates and custom window overrides identically without special-case assumptions, while still outperforming cluster-batched Python and R.
- **Non-PSD partial overlaps:** Under arbitrary partial estimation-window overlap, pairwise-complete residual correlation matrices need not be positive semi-definite. If $1 + (N - 1)\bar{r} \le 0$ or $1 - \bar{r} \le 0$, the engine returns `EventstudyError::InvalidVariance` rather than emitting silent `NaN`.
- **Dense correlation matrix memory:** Materializing the full explicit $\hat{\mathbf{R}} \in \mathbb{R}^{N \times N}$ (`compute_full_correlation_matrix = true`) uses $O(N^2)$ memory (`~800 MB` at $N = 10{,}000$) and is intended only for $N \le 2{,}000$ diagnostics. Default `r_bar` computation uses the exact $O(NM)$ cohort-sum path.
- **Staggered KP daily weighting:** Under optional `KpOverlapWeighting::EventWindowOverlap`, daily KP reuses event-window overlap weights $w_{ij} / \sqrt{W_i W_j}$ per `docs/MATH_SPEC.md`; default `EstimationOnly` matches Kolari & Pynnönen (2010) identically.
- **Fleet coverage gaps:** `rust_b3`, `rust_parity`, `rust_m4`, `python_m4`, and `rust_ms5` are `null` in `benchmarks/results.json`; those slots are reported transparently rather than estimated or interpolated.

---

## Repository Layout

```text
eventstudy-rs/
├── Cargo.toml                  # Workspace manifest (release: opt-level=3, fat LTO, codegen-units=1)
├── crates/
│   ├── eventstudy-core/        # Pure base Rust library ([dependencies] empty, #![forbid(unsafe_code)])
│   │   ├── src/                # linalg, ols, returns, tests_parametric, tests_nonparametric,
│   │   │                       # calendar_time, stats, rng, io, engine, types, error
│   │   └── tests/              # Core verification & 37 integration/edge-case tests
│   └── eventstudy-cli/         # Zero-dependency CLI binary (depends only on eventstudy-core)
├── benchmarks/                 # Python, R 4.6.2, StataNow 19.5 SE oracles, parity runner, results.json
├── wrappers/                   # Zero-extra-crate Python (NumPy), R (data.table), & Stata (.ado/Mata) wrappers
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical specification & academic references
│   ├── AUDIT_REPORT.md         # Stage 7 adversarial audit & 12 fixed defects
│   └── DATA_PROVENANCE.md      # Empirical dataset sources & row counts
└── scripts/verify.sh           # Local 4-stage CI gate (zero .github/workflows/)
```

## License

MIT — see [LICENSE](LICENSE).
