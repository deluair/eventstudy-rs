# eventstudy-rs

**High-throughput corporate finance event study engine in pure base Rust — zero external dependencies, strict IEEE-754 `f64` accuracy, and cross-engine numerical parity verified to `≤ 6.61e-13` across Rust, Python, R 4.6.2, and StataNow 19.5 SE.**

`eventstudy-rs` solves the computational and numerical-stability bottleneck of large-scale, calendar-clustered corporate finance event studies (banking crises, FDIC failure waves, regulatory announcements, earnings shocks). In a single compiled binary or zero-dependency Rust library, it executes multi-factor estimation-window OLS (Market Model, FF3, Carhart 4, FF5, FF6, custom $p$-factor), exact out-of-sample forecast-error covariance, Patell (1976), Boehmer–Musumeci–Poulsen (1991, BMP), **exact Kolari–Pynnönen (2010) cross-sectional residual correlation adjustment**, Corrado (1989) rank, Cowan (1992) generalized sign, Buy-and-Hold Abnormal Returns (BHAR) with Lyon–Barber–Tsai (1999) skewness-adjusted bootstrap inference, and Calendar-Time Portfolio Alpha with Newey–West (1987) HAC standard errors.

---

## Why Pure Base Rust

Most econometric pipelines pull dozens of transitive crates, external BLAS/LAPACK shared libraries, or interpreter runtimes that complicate replication archives and introduce platform-dependent numerical drift. `eventstudy-rs` takes a minimal, auditable surface:

- **Zero external dependencies:** [`crates/eventstudy-core/Cargo.toml`](crates/eventstudy-core/Cargo.toml) has an **empty `[dependencies]` table**. [`crates/eventstudy-cli/Cargo.toml`](crates/eventstudy-cli/Cargo.toml) depends solely on `eventstudy-core` — no `clap`, `serde`, `rand`, `rayon`, or BLAS/LAPACK crates. All linear algebra, special functions, CSV/JSON I/O, CLI parsing, deterministic PRNG (`Xoshiro256PlusPlus`), and multi-core parallelism (`std::thread::scope`) are implemented in pure Rust `std`.
- **No unsafe code or panic paths:** Both crates enforce `#![forbid(unsafe_code)]`. Zero `unwrap()`, `expect()`, or panic macros exist in library or CLI code; every failure returns `Result<T, EventstudyError>`.
- **Numerical stability:** Column-pivoted Householder QR factorization avoids squaring the design-matrix condition number on correlated multi-factor panels (e.g., HML and CMA in FF5); Neumaier compensated summation and Welford/two-pass moments prevent cancellation; special functions use Cody (1969) rational `erfc`, cancellation-free Lanczos `ln_gamma` ratios, and modified Lentz continued-fraction incomplete beta.
- **Bit-for-bit cross-architecture reproducibility:** Across all four benchmarked Rust hosts (`rust_ms5`, `rust_m5`, `rust_m4`, `rust_mm4`), all 12 headline statistics on the 10,000-event panel agree to **`0.000e+00`**.

---

## Live Measured Benchmarks (`benchmarks/results.json`)

Measured `2026-12-29T17:23:12Z` on `benchmarks/data/scale.csv`: **10,000 corporate events** across **2,500 real Cboe VIX trading days** (`2007-01-03` to `2016-12-05`), **50 crisis clusters × 200 real FDIC-insured banks**, Fama–French 5-Factor model ($K = 6$), estimation window `[-250, -11]`, event window `[-5, +5]`, exact Kolari–Pynnönen correlation adjustment (`11,675,000` overlapping pairs), Corrado rank, Cowan generalized sign, and `2,000` BHAR bootstrap replications.

### 10,000-Event Scale Benchmark & Multi-Host Fleet Table

| Engine & Version | Host / CPU | Threads | Runs | CSV Load (ms) | Compute Median (ms) | Total (Load + Med., ms) | Speedup vs Same-Host Rust (Compute / Total) | Max Abs Diff vs `rust_ms5` |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **Rust (`eventstudy-rs`)** | `ms5` | 18 | 3 | `157.52` | **`16.42`** | `173.94` | `1.00x` (`ms5` baseline) | `0.000e+00` |
| **Rust (`eventstudy-rs`)** | `dulalm5` (`m5`, Apple M5) | 10 | 3 | `164.50` | **`18.36`** | `182.86` | `1.00x` (`m5` baseline) | `0.000e+00` |
| **Rust (`eventstudy-rs`)** | `dulalm4` (`m4`, Apple M4) | 10 | 3 | `170.12` | **`21.07`** | `191.19` | `1.00x` (`m4` baseline) | `0.000e+00` |
| **Rust (`eventstudy-rs`)** | `macmini` (`mm4`, Apple M4) | 10 | 3 | `219.40` | **`50.53`** | `269.93` | `1.00x` (`mm4` baseline) | `0.000e+00` |
| **Python 3.12.13** (`NumPy 2.6.0`, `Pandas 3.1.2`, `statsmodels 0.15.0`) | `dulalm4` (`m4`, Apple M4) | — | 3 | `296.11` | `160.63` | `456.74` | **`7.62x`** compute / **`2.39x`** total (`m4`) | `3.553e-14` |
| **R 4.6.2** (`data.table 1.18.6.1`, `sandwich 3.1.3`) | `dulalm5` (`m5`, Apple M5) | — | 3 | `98.00` | `435.00` | `533.00` | **`23.69x`** compute / **`2.91x`** total (`m5`) | `6.608e-13` |
| **Python 3.12.3** (`NumPy 2.6.0`, `Pandas 3.1.2`, `statsmodels 0.15.0`) | `agentbox3` (`b3`, Ryzen 7 6800H) | — | 3 | `950.63` | `1,217.78` | `2,168.41` | `74.18x` compute / `12.47x` total vs `ms5` *(cross-host; `rust_b3` is `null`)* | `3.553e-14` |
| **StataNow 19.5 SE** (`regress` loop + Mata) | `macmini` (`mm4`, Apple M4) | — | 1\* | `1,288.00` | `45,618.00` | `46,906.00` | **`902.9x`** compute / **`173.8x`** total (`mm4`) | `4.263e-14` |

**Exact unrounded & supplementary telemetry from `benchmarks/results.json`:**
- **Rust warm compute vectors (ms), cold compute (ms), throughput (events/s), & thread scaling:**
  - `rust_ms5` (`18` threads): warm `[19.936792, 16.125333, 16.416292]`, cold `15.381459 ms` (`172.903875 ms` cold total), `609,150.96 events/s`; `1`-thread `50.768708 ms` → `18`-thread `16.416292 ms` (**`3.09x`** scaling).
  - `rust_m5` (`10` threads): warm `[21.365958, 18.358875, 17.208583]`, cold `17.276208 ms` (`181.796458 ms` cold total), `544,695.69 events/s`; `1`-thread `50.095542 ms` → `10`-thread `18.358875 ms` (**`2.73x`** scaling).
  - `rust_m4` (`10` threads): warm `[23.270834, 21.0745, 19.671459]`, cold `19.44375 ms` (`189.564417 ms` cold total), `474,507.11 events/s`; `1`-thread `60.266667 ms` → `10`-thread `21.0745 ms` (**`2.86x`** scaling).
  - `rust_mm4` (`10` threads): warm `[38.922583, 55.225625, 50.526167]`, cold `29.308709 ms` (`248.716667 ms` cold total), `197,917.25 events/s`; `1`-thread `79.091125 ms` → `10`-thread `50.526167 ms` (**`1.57x`** scaling).
- **Reference engine vectors & peak RSS:**
  - `python_m4`: warm `[159.110041, 160.630125, 161.480708]`, cold `165.551916 ms`, `62,254.82 events/s`, peak RSS `520.75 MiB`.
  - `r_m5`: warm `[463.0, 435.0, 407.0]` (median `435.0 ms`).
  - `python_b3`: warm `[1296.573050, 1217.780167, 567.258753]`, cold `1276.688101 ms`, `8,211.66 events/s`, peak RSS `417.35 MiB`.
  - `stata_mm4`: `[45618]` ms (\*capped at 1 iteration instead of 3 to stay within the 60 s batch timeout, per `scale_note` in `benchmarks/results.json`).
- **200-event `parity.csv` timings (in `benchmarks/results.json`):** `python_m4` load `64.77 ms` + compute `92.60 ms` (`157.37 ms` total, `198.84 MiB` RSS); `r_m5` load `33.00 ms` + compute `200.00 ms` (`233.00 ms` total); `python_b3` load `103.27 ms` + compute `338.57 ms` (`441.84 ms` total, `198.89 MiB` RSS); `stata_mm4` load `536.00 ms` + compute `869.00 ms` (`1,405.00 ms` total).
- **Skipped / null slots in `benchmarks/results.json`:** `engines.rust_b3` and `engines.rust_parity` are `null`, and the top-level `cross_arch`, `parity`, and `speedups` summary maps are empty `{}`. All Rust speedups and `max_abs_diff` values above are computed directly from the populated engine records in `benchmarks/results.json` (with `rust_b3` / `rust_parity` gaps explicitly noted; see [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) for the standalone Stage 7 `parity.csv` Rust-vs-Python and Rust-vs-StataNow comparison).
- **Algorithmic parity across engines:** On `scale.csv`, `eventstudy-core`, `bench_python.py`, and `bench_r.R` all batch events sharing an identical calendar estimation window (`50` cohorts on `scale.csv`) for Householder QR, while `bench_stata.do` loops per event via built-in `regress`. On `rust_m5` (`18.36 ms`) vs `r_m5` (`435.00 ms`), pure compiled Rust outperforms vectorized R/C by `23.69x`; on `rust_m4` (`21.07 ms`) vs `python_m4` (`160.63 ms`), Rust outperforms NumPy/SciPy/statsmodels by `7.62x`; on `rust_mm4` (`50.53 ms`) vs `stata_mm4` (`45,618.00 ms`), Rust outperforms StataNow 19.5 SE by `902.9x`.

### Empirical Result Snapshot: Why Kolari–Pynnönen (2010) Matters

Both benchmark panels exhibit calendar-date clustering and cross-sectionally correlated residuals. Unadjusted independence tests severely over-reject the null; the exact Kolari–Pynnönen variance inflation factor restores calibrated inference.

| Metric | `scale.csv` (10,000 events, `rust_ms5`) | `parity.csv` (200 events, fall 2008 Lehman era) |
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

*`scale.csv` values from `engines.rust_ms5` (KP p-values and VIF from `engines.python_m4.scale` / `engines.python_b3.scale`); `parity.csv` values from `engines.python_m4.parity` (`python_b3`, `r_m5`, and `stata_mm4` agree to `≤ 1.28e-13`).*

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, degrees-of-freedom rules, edge-case guards, and complexity bounds are documented in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

### 1. Normal-Return Models (Estimation-Window OLS)

For each event $i$ over valid estimation-window dates $\mathcal{E}_i$ ($M_i = |\mathcal{E}_i|$, strictly preceding the event window $\mathcal{W}_i$ of size $W_i = |\mathcal{W}_i|$):

$$y_{i,t} = \mathbf{x}_{i,t}^\top \boldsymbol{\theta}_i + \varepsilon_{i,t}, \qquad \hat{\sigma}_{\varepsilon_i}^2 = \frac{\|\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\theta}}_i\|_2^2}{M_i - K}, \qquad \nu_i = M_i - K.$$

Implemented `FactorModel` variants (9): `MarketAdjusted` ($K=0$), `ConstantMean` ($K=1$), `MarketModel` ($K=2$), `MarketModelExcess` ($K=2$), `FamaFrench3` ($K=4$), `Carhart4` ($K=5$), `FamaFrench5` ($K=6$), `FamaFrench6` ($K=7$), and `Custom` ($K = p + 1$).

All models with $K \ge 1$ are solved via **column-pivoted Householder QR**:

$$\mathbf{X}_i \mathbf{P}_i = \mathbf{Q}_i \begin{bmatrix} \mathbf{R}_i \\ \mathbf{0} \end{bmatrix}, \qquad \mathbf{v}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{v} = \|\mathbf{z}\|_2^2 \ge 0 \quad (\mathbf{R}_i^\top \mathbf{z} = \mathbf{P}_i^\top \mathbf{v}),$$

guaranteeing non-negative forecast-error variance factors without ever squaring the condition number via $\mathbf{X}_i^\top \mathbf{X}_i$.

### 2. Abnormal Returns & Exact Forecast-Error Covariance

With event-window abnormal returns $\widehat{\mathbf{AR}}_i = \mathbf{y}_i^* - \mathbf{X}_i^* \hat{\boldsymbol{\theta}}_i$ and regressor sum $\mathbf{s}_i = {\mathbf{X}_i^*}^\top \mathbf{1}_{W_i}$:

$$C_{i,\tau} = 1 + \mathbf{x}_{i,\tau}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{x}_{i,\tau}, \qquad C_i^{\text{CAR}} = W_i + \mathbf{s}_i^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{s}_i,$$

$$CAR_i = \sum_{t \in \mathcal{W}_i} AR_{i,t}, \qquad SCAR_i^{\text{exact}} = \frac{CAR_i}{\hat{\sigma}_{\varepsilon_i} \sqrt{C_i^{\text{CAR}}}}, \qquad CAAR = \frac{1}{N} \sum_{i=1}^N CAR_i.$$

Both `ScarMethod::ExactCovariance` (default; Mikkelson & Partch 1988; Salinger 1992; Kolari & Pynnönen 2010 Eq. 4) and classical Patell `ScarMethod::SumOfSar` are supported.

### 3. Buy-and-Hold Abnormal Returns (BHAR)

$$BHAR_i = \prod_{t \in \mathcal{W}_i} (1 + R_{i,t}) - \prod_{t \in \mathcal{W}_i} (1 + E[R_{i,t}]),$$

evaluated via compensated log-space $1 + \operatorname{expm1}(\sum \operatorname{ln1p}(r_t))$ with exact direct-product fallback when any $r_t \le -1.0$ (e.g., total equity wipeouts in bank failures). Inference implements Johnson (1978) / Lyon, Barber & Tsai (1999, Eq. 5):

$$t_{\text{sa}} = \sqrt{N} \left( S + \frac{1}{3} \hat{\gamma} S^2 + \frac{1}{6 N} \hat{\gamma} \right), \qquad S = \frac{\overline{BHAR}}{s_{BHAR}}, \quad \hat{\gamma} = \frac{\sum (BHAR_i - \overline{BHAR})^3}{N s_{BHAR}^3},$$

alongside deterministic `Xoshiro256PlusPlus` subsample bootstrapping ($n_b = \lfloor 0.25 N \rfloor$, Phipson–Smyth $p$-value $(1 + \text{exceed}) / (B + 1)$).

### 4. Calendar-Time Portfolio Alpha (CTPA)

Active event firms on each calendar date $t$ with $N_t \ge N_{\min}$ form Equal-Weighted or Value-Weighted portfolios regressed on factor excess returns:

$$R_{p,t} - R_{f,t} = \alpha_p + \mathbf{f}_t^\top \boldsymbol{\beta}_p + u_t,$$

via OLS, WLS($N_t$), or WLS($\sqrt{N_t}$). Covariance supports classical homoskedastic or Newey–West (1987, 1994) Bartlett-kernel HAC with automatic lag $L = \lfloor 4 (T_p / 100)^{2/9} \rfloor$, exact weighted score vectors $\tilde{u}_t \tilde{\mathbf{z}}_t = \omega_t \hat{u}_t \mathbf{z}_t$, and finite-sample scaling $T_p / (T_p - K)$.

### 5. Parametric Event-Window Test Battery

- **Cross-Sectional $t$** ($\text{df} = N - 1$) and **Brown–Warner (1980, 1985) CDA $t$** (using relative-day estimation portfolio series $\hat{S}_{\text{CDA}}$).
- **Patell (1976) $Z$** (`SumVariance` and `UnitRescaled`, requiring $\nu_i = M_i - K > 2$):
  $$Z_{\text{Patell}} = \frac{\sum_{i=1}^N SCAR_i}{\sqrt{\sum_{i=1}^N \frac{M_i - K}{M_i - K - 2}}}.$$
- **Boehmer, Musumeci & Poulsen (1991, BMP) $t$:** Robust to event-induced variance shifts ($t_{\text{BMP}} = \sqrt{N}\,\bar{z} / S_z$, optional finite-sample DOF rescaling).
- **Kolari & Pynnönen (2010, RFS) cross-sectional correlation adjustment:**
  $$t_{\text{KP-BMP}} = t_{\text{BMP}} \sqrt{\frac{1 - \bar{r}}{1 + (N - 1)\bar{r}}}, \qquad Z_{\text{KP-Patell}} = \frac{Z_{\text{Patell}}}{\sqrt{1 + (N - 1)\bar{r}}}.$$
  Instead of materializing an $O(N^2)$ dense correlation matrix (`~800 MB` at $N = 10{,}000$), `eventstudy-core` partitions events into calendar-mask cohorts $C_1, \dots, C_G$ and computes $\bar{r}$ **identically** via normalized residual cohort-sum dot products in $O(NM)$ memory — matching explicit dense $\binom{N}{2}$ enumeration to machine precision (`5.551e-17` Python, `4.441e-16` R, `3.886e-16` StataNow on `parity.csv`).

### 6. Non-Parametric Event-Window Test Battery

- **Corrado (1989) & Corrado–Zivney (1992) Rank Test:** Ascending mid-ranks $K_{i,t}$ over combined window $\mathcal{E}_i \cup \mathcal{W}_i$, $U_{i,t} = K_{i,t} / (T_i + 1)$, time-series standard deviation $S(U)$ with divisor $T_{\text{rel}}$, and multi-day Campbell & Wasley (1993, Eq. 9) statistic $Z_{\text{Corrado}}(\tau_1, \tau_2) = \sum_\tau \tilde{U}_\tau / (\sqrt{L_2^*} S(U))$.
- **Cowan (1992) Generalized Sign Test:** Estimates baseline positive-return frequency $\hat{p} = \frac{1}{N} \sum \hat{p}_i$ from estimation windows; reports $Z_{\text{GSign}} = (w - N\hat{p}) / \sqrt{N\hat{p}(1-\hat{p})}$ and exact two-sided binomial $p$-value via the regularized incomplete beta function.

### Key Academic Citations

- **MacKinlay, A. C. (1997).** Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13–39.
- **Boehmer, E., Musumeci, J., & Poulsen, A. B. (1991).** Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2), 253–272.
- **Kolari, J. W., & Pynnonen, S. (2010).** Event study testing with cross-sectional correlation of abnormal returns. *The Review of Financial Studies*, 23(11), 3996–4025.
- **Corrado, C. J. (1989).** A nonparametric test for abnormal security-price performance in event studies. *Journal of Financial Economics*, 23(2), 385–395.
- Additional estimators: Patell (1976, *JAR*); Brown & Warner (1980, 1985, *JFE*); Mikkelson & Partch (1988, *JFQA*); Salinger (1992, *JFQA*); Corrado & Zivney (1992, *JFQA*); Cowan (1992, *RQFA*); Campbell & Wasley (1993, *JFE*); Fama & French (1993, *JFE*; 2015, *JFE*; 2018, *JFE*); Carhart (1997, *JF*); Barber & Lyon (1997, *JFE*); Fama (1998, *JFE*); Lyon, Barber & Tsai (1999, *JF*); Mitchell & Stafford (2000, *JB*); Newey & West (1987, *Econometrica*; 1994, *REStud*).

---

## Quick Start

### Build from Source (Zero Dependencies, Offline)

Requires only a standard Rust toolchain (`rustc` / `cargo`, edition 2021). Zero crates are fetched from crates.io:

```bash
cargo build --release
# Produces target/release/eventstudy
```

### CLI Commands

```bash
# 1. Self-contained synthetic corporate finance event study
target/release/eventstudy demo --events 200 --days 500

# 2. Full FF5 event study + Calendar-Time Portfolio Alpha (Newey-West HAC)
target/release/eventstudy estimate \
  --input benchmarks/data/parity.csv \
  --model ff5 \
  --calendar-time \
  --output out.json

# 3. Full parity JSON report (per-event betas/SEs, daily aggregates, all tests, BHAR, CTPA)
target/release/eventstudy parity \
  --input benchmarks/data/parity.csv \
  --output parity_out.json

# 4. End-to-end cold + warm timing benchmark (10,000 events, 2,000 BHAR bootstrap reps)
target/release/eventstudy bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --bhar-reps 2000
```

Separate factor/return/event CSV panels are supported directly via `eventstudy run` and `eventstudy calendar-time` (`--factors`, `--returns`, `--events`). Run `target/release/eventstudy help` for all options.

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

### Foreign Language Wrappers & Worked Empirical Examples

Thin, zero-extra-crate wrappers invoke the compiled `eventstudy` binary (`EVENTSTUDY_BIN` or `target/release/eventstudy`):
- **Python (`wrappers/python/eventstudy_py.py`):** Marshals pandas/polars DataFrames, dict panels, or CSV paths into NumPy-backed dataclasses (`python3 wrappers/python/eventstudy_py.py --doctest`).
- **R (`wrappers/r/eventstudy.R`):** Uses `data.table::fwrite()` (with `utils::write.csv()` fallback) and returns an S3 `"eventstudy_result"` object (`Rscript wrappers/r/eventstudy.R`).
- **Stata (`wrappers/stata/eventstudy.ado`):** Pure Mata JSON parser + `e()`/`r()` results with `[if]`/`[in]` and custom CRSP column support (`adopath ++ "wrappers/stata"`).
- **Worked PhD Replication & Real-Data Studies:**
  - `cargo run --release --example phd_replication` — Monte Carlo finite-sample size/power/coverage study + policy replication ([docs/PHD_GUIDE.md](docs/PHD_GUIDE.md)).
  - `python3 examples/real_data_analysis.py` — Three empirical event studies on public U.S. Treasury, Cboe VIX, NY Fed ACM, World Bank Pink Sheet, Shiller S&P 500, FinObservatory Crises, and FDIC Call Report datasets ([docs/EMPIRICAL_RESULTS.md](docs/EMPIRICAL_RESULTS.md)).

---

## Numerical Parity & Verification

### Cross-Engine Parity Summary (Target: `≤ 1e-10`)

| Comparison | Dataset | Source | Max Abs Diff | Worst Metric |
|---|---|---|---:|---|
| Rust (`rust_ms5`, `rust_m5`, `rust_m4`, `rust_mm4`) pairwise | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`0.000e+00`** | exact across 12 headline stats |
| Rust (`rust_*`) vs Python 3.12 (`python_m4` & `python_b3`) | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`3.553e-14`** | `bmp_t` |
| Rust (`rust_*`) vs StataNow 19.5 SE (`stata_mm4`) | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`4.263e-14`** | `cross_sectional_t` |
| Rust (`rust_*`) vs R 4.6.2 (`r_m5`) | `scale.csv` (10,000 events) | `benchmarks/results.json` | **`6.608e-13`** | `patell_z` |
| Python (`python_m4`) vs R 4.6.2 (`r_m5`) | `parity.csv` (200 events, full) | `benchmarks/results.json` | **`2.132e-14`** | `ct.t_stats` |
| R 4.6.2 (`r_m5`) vs StataNow 19.5 SE (`stata_mm4`) | `parity.csv` (200 events, full) | `benchmarks/results.json` | **`2.842e-14`** | `ct.t_stats` |
| Python (`python_m4`) vs StataNow 19.5 SE (`stata_mm4`) | `parity.csv` (200 events, full) | `benchmarks/results.json` | **`4.974e-14`** | `ct.t_stats` |
| Python (`python_b3`) vs StataNow 19.5 SE (`stata_mm4`) | `parity.csv` (200 events, full) | `benchmarks/results.json` | **`1.279e-13`** | `ct.t_stats` |
| Rust vs Python 3.12 (Stage 7 audit, incl. p-val rel. err) | `parity.csv` (200 events, full) | [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | **`4.263e-14`** | `max_pvalue_rel_diff = 1.497e-13` |
| Rust vs StataNow 19.5 SE (Stage 7 audit, incl. p-val rel. err) | `parity.csv` (200 events, full) | [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | **`8.527e-14`** | `max_pvalue_rel_diff = 2.122e-13` |

Exact Kolari–Pynnönen cohort-sum vs dense $N \times N$ correlation matrix checks on `parity.csv`: `5.551e-17` (`python_b3`), `8.327e-17` (`python_m4`), `4.441e-16` (`r_m5`), `3.886e-16` (`stata_mm4`).

### Empirical Data Provenance

Trading calendars, bank cross-sections, risk-free rates, and crisis event schedules are anchored to primary public sources documented in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md): **Cboe Global Markets** VIX daily series (`5,823` VIX trading days), **FDIC** Quarterly Call Reports (`20,000` rows, `502` institutions), **FinObservatory** crisis compilation (`6,622` events across Reinhart–Rogoff, IMF Laeven–Valencia, ESRB, JST, and GMD), **U.S. Treasury** daily par yield curve (`15,000` rows), and **Robert J. Shiller** *Irrational Exuberance* GS10/S&P 500 series (`1,867` months). Generated CSV panels (`benchmarks/data/*.csv`) are gitignored.

### Running Local Verification

CI runs 100% locally with zero `.github/workflows/`:

```bash
# 4-stage local CI: no .github/, rustfmt check, clippy -D warnings, release test suite
bash scripts/verify.sh

# Live cross-engine parity & scale check against Python (and StataNow if present)
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Compute vs. CSV I/O:** On `scale.csv` (`93.5 MB`, 10,000 events), pure-std CSV parsing takes `157.52 ms`–`219.40 ms` across the four Rust hosts (`ms5`, `m5`, `m4`, `mm4`), while the complete econometric + test + 2,000-rep bootstrap compute finishes in `16.42 ms`–`50.53 ms`. Single-shot CLI calls are therefore I/O-bound (`2.39x`–`2.91x` total speedup vs Python/R on the same machine), whereas embedding `eventstudy-core` in memory or sweeping specifications captures the full **`7.62x`–`902.9x`** compute advantage.
- **Single-core vs. multi-core scaling:** `std::thread::scope` parallelizes cohort/per-event QR OLS, abnormal-return estimation, Corrado mid-rank sorting, KP cohort-pair accumulation, and BHAR bootstrap across `num_threads`. Across `benchmarks/results.json`, multi-core compute scaling on `scale.csv` is `3.09x` (`ms5`, 18 threads: `50.77 -> 16.42 ms`), `2.73x` (`m5`, 10 threads: `50.10 -> 18.36 ms`), `2.86x` (`m4`, 10 threads: `60.27 -> 21.07 ms`), and `1.57x` (`mm4`, 10 threads: `79.09 -> 50.53 ms`). Calendar-Time Portfolio Alpha runs single-threaded because $T_p \le 2{,}500$ completes in `< 1 ms`. Pass `--threads 1` when benchmarking tiny panels ($N \le 50$) to avoid thread-spawn overhead.
- **Cohort QR batching & general fallback:** `EventStudyEngine` groups default-window events sharing the same `event_day_idx` to factor Householder QR and forecast variance factors once per cohort and solve 4-event register-blocked tiles in parallel (matching `bench_python.py` and `bench_r.R`), seamlessly falling back to full per-event QR whenever an event carries custom window overrides or $K \cdot L_1 > 65{,}536$.
- **Non-PSD partial overlaps:** Under arbitrary partial estimation-window overlap, pairwise-complete residual correlation matrices need not be positive semi-definite. If $1 + (N - 1)\bar{r} \le 0$ or $1 - \bar{r} \le 0$, the engine returns `EventstudyError::InvalidVariance` instead of producing silent `NaN`.
- **Dense correlation matrix memory:** Setting `compute_full_correlation_matrix = true` materializes the full explicit $\hat{\mathbf{R}} \in \mathbb{R}^{N \times N}$ ($O(N^2)$ memory, `~800 MB` at $N = 10{,}000$) and is intended only for $N \le 2{,}000$ diagnostics; default `r_bar` uses the exact $O(NM)$ cohort-sum path.
- **Staggered KP daily weighting:** Under optional `KpOverlapWeighting::EventWindowOverlap`, daily KP reuses event-window overlap weights $w_{ij} / \sqrt{W_i W_j}$ per `docs/MATH_SPEC.md`; default `EstimationOnly` matches Kolari & Pynnönen (2010) identically.
- **Fleet coverage gaps in `benchmarks/results.json`:** `rust_b3` and `rust_parity` are `null` in `benchmarks/results.json`, and `stata_mm4` ran 1 scale iteration instead of 3 due to the 60 s batch timeout. Cross-host comparisons involving `python_b3` are labeled explicitly rather than extrapolated.

---

## Repository Layout

```text
eventstudy-rs/
├── Cargo.toml                  # Workspace manifest (release: opt-level=3, fat LTO, codegen-units=1)
├── crates/
│   ├── eventstudy-core/        # Pure base Rust library ([dependencies] empty, #![forbid(unsafe_code)])
│   │   ├── src/                # linalg, ols, returns, tests_parametric, tests_nonparametric,
│   │   │                       # calendar_time, stats, rng, io, engine, types, error
│   │   └── tests/              # Core verification & integration/edge-case test suites
│   └── eventstudy-cli/         # Zero-dependency CLI binary (depends only on eventstudy-core)
├── benchmarks/                 # Python, R 4.6.2, StataNow 19.5 SE oracles, parity runner, results.json
├── wrappers/                   # Zero-extra-crate Python (NumPy), R (data.table), & Stata (.ado/Mata) wrappers
├── examples/                   # phd_replication.rs & real_data_analysis.py
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical specification & academic references
│   ├── AUDIT_REPORT.md         # Stage 7 adversarial audit & 12 fixed defects
│   ├── DATA_PROVENANCE.md      # Empirical dataset sources & row counts
│   ├── EMPIRICAL_RESULTS.md    # Real-data Treasury/VIX, Global Crises, & FDIC bank stress findings
│   └── PHD_GUIDE.md            # Econometric guide & Monte Carlo size/power tables
└── scripts/verify.sh           # Local 4-stage CI gate (zero .github/workflows/)
```

## License

MIT — see [LICENSE](LICENSE).
