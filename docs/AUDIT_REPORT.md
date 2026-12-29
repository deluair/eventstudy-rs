# Stage 7 Adversarial Audit Report: `eventstudy-rs`

**Date:** 2026-12-29  
**Scope:** Full line-by-line mathematical, econometric, numerical-stability, zero-dependency, safety, and benchmark-fairness audit across `docs/MATH_SPEC.md`, `crates/eventstudy-core/src/*.rs`, `crates/eventstudy-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`.

---

## 1. Executive Summary

- **Zero external dependencies (`PASS`):** `crates/eventstudy-core/Cargo.toml` has an empty `[dependencies]` section; `crates/eventstudy-cli/Cargo.toml` depends exclusively on `eventstudy-core`. Both crates enforce `#![forbid(unsafe_code)]`.
- **Zero `unwrap()` / `expect()` / panic macros (`PASS`):** Audited all files under `crates/eventstudy-core/src/` and `crates/eventstudy-cli/src/` — zero occurrences of `unwrap(`, `expect(`, `panic!(`, `todo!(`, `unimplemented!(`, or `unreachable!(`.
- **Local CI hygiene (`PASS`):** Zero `.github/` or `.github/workflows/` files; all checks run locally via `scripts/verify.sh`. No file > 500 KB outside gitignored `/target/` and `/benchmarks/data/`.
- **Defects identified and fixed:** **12** concrete numerical, validation, CLI, and oracle defects were discovered and fixed directly in code, accompanied by 3 new audit regression tests (`50` total tests passing in release mode).
- **Post-fix cross-engine numerical parity (`PASS`, target `<= 1e-10`):**
  - **Rust vs Python (`parity.csv`, 200 events):** max abs diff **`4.263e-14`** (was `4.702e-12`), max p-value relative diff **`1.497e-13`** (was **`1.00`** / 100% on `patell_p`, `bmp_p`, `bhar_p_parametric` before JSON fix).
  - **Rust vs Python (`scale.csv`, 10,000 events):** max abs diff **`2.842e-14`**.
  - **Rust vs StataNow 19.5 SE (`benchmarks/stata_results.json`):** parity max abs diff **`8.527e-14`**, parity max p-value relative diff **`2.122e-13`**, scale max abs diff **`3.553e-14`**.

---

## 2. Mathematical & Econometric Verification

Every core estimator and test statistic was audited equation-by-equation against `docs/MATH_SPEC.md` and the primary finance papers:

| Component | Primary Reference | Verified Formula / DOF / Sign / Edge Condition | Status |
|---|---|---|---|
| Estimation-window OLS (`linalg.rs`, `ols.rs`) | MacKinlay (1997); Golub & Van Loan (2013, Alg. 5.4.1) | Column-pivoted Householder QR (`alpha = ±norm` avoiding cancellation, `beta = -v0/alpha`), unbiased $\hat{\sigma}^2 = \text{SSE}/(M_i - K)$, exact $(X'X)^{-1} = P R^{-1} R^{-T} P'$, centered $R^2$ and $\bar{R}^2$. | PASS |
| Forecast covariance (`ols.rs`, `returns.rs`) | Patell (1976, Eq. 4); Salinger (1992); MacKinlay (1997, Eq. 11–16) | $C_{i,\tau} = 1 + \|R^{-T} P' x_{i,\tau}\|_2^2$, $C_i^{\text{CAR}} = W_i + \|R^{-T} P' s_i\|_2^2$, non-zero off-diagonal terms in $V_i$, exact $SCAR^{\text{exact}}$ and Patell `SumOfSar`. | PASS |
| Cross-Sectional $t$ & Brown-Warner CDA $t$ (`tests_parametric.rs`) | Brown & Warner (1980, 1985) | $N - 1$ divisor for CS $t$; relative-day estimation portfolio series $\overline{AR}_r$, $L_1^* - 1$ divisor for $\hat{S}_{\text{CDA}}$, $\sqrt{L_2}\,\hat{S}_{\text{CDA}}$ scaling. | PASS |
| Patell (1976) $Z$ & BMP (1991) $t$ (`tests_parametric.rs`) | Patell (1976, Eq. 9, 12); BMP (1991, Eq. 3); KP (2010, Eq. 5–7) | Requires $\nu_i = M_i - K > 2$; exact `SumVariance` $\sum SCAR_i / \sqrt{\sum \nu_i / (\nu_i - 2)}$ and `UnitRescaled`; BMP $t = \sqrt{N}\bar{z}/S_z$ with $N-1$ DOF; invariant to common event-variance scaling $c > 0$. | PASS |
| Kolari-Pynnonen (2010) (`tests_parametric.rs`) | Kolari & Pynnonen (2010, RFS, Thm. 1, Eq. 10–11) | Exact cohort-sum $\bar{r}$ verified against explicit $N \times N$ residual correlation matrix (`diff = 5.55e-17` Python, `3.89e-16` Stata, `< 1e-13` Rust); $\text{VIF} = 1 + (N-1)\bar{r}$; $t_{\text{KP-BMP}} = t_{\text{BMP}}\sqrt{(1-\bar{r})/\text{VIF}}$. Guards non-PSD partial overlap (`VIF <= 0` or `1 - r_bar <= 0`). Note: under optional `EventWindowOverlap`, daily KP reuses event-window overlap weight $w_{ij}/\sqrt{W_i W_j}$ per spec; default `EstimationOnly` matches KP (2010) identically. | PASS |
| Corrado Rank & Cowan GSign (`tests_nonparametric.rs`) | Corrado (1989); Corrado & Zivney (1992); Cowan (1992); Campbell & Wasley (1993, Eq. 9) | Ascending mid-ranks over $\mathcal{E}_i \cup \mathcal{W}_i$ (handles `-0.0 == +0.0` ties cleanly), $U_{i,t} = K_{i,t}/(T_i+1)$, $T_{\text{rel}}$ divisor (exact zero mean), $Z_{\text{cum}} = \sum \tilde{U}_\tau / (\sqrt{L_2^*} S(U))$; Cowan $\hat{p} = \frac{1}{N}\sum \hat{p}_i$ and exact two-sided binomial p-value. | PASS |
| BHAR & LBT Skewness-Adjusted $t$ (`returns.rs`, `tests_parametric.rs`) | Barber & Lyon (1997); Johnson (1978); Lyon, Barber & Tsai (1999, Eq. 5) | Log-space `1 + expm1(sum(ln1p(r)))` with exact direct-product wipeout fallback ($r \le -1$); $\hat{\gamma} = M_3 / (N s^3)$ with $N-1$ std dev; $t_{\text{sa}} = \sqrt{N}(S + \frac{1}{3}\hat{\gamma} S^2 + \frac{1}{6N}\hat{\gamma})$; deterministic thread-invariant subsample bootstrap ($n_b = \lfloor 0.25 N \rfloor$, Phipson-Smyth `(1 + exceed)/(B + 1)`). | PASS |
| Calendar-Time Portfolio Alpha (`calendar_time.rs`) | Fama (1998); Mitchell & Stafford (2000); Newey & West (1987, 1994) | EW & VW portfolios; OLS, WLS($N_t$), WLS($\sqrt{N_t}$) with exact weighted score $\mathbf{g}_t = \tilde{u}_t \tilde{\mathbf{z}}_t = \omega_t \hat{u}_t \mathbf{z}_t$; Bartlett weights $1 - \ell/(L+1)$; automatic lag $\lfloor 4(T_p/100)^{2/9} \rfloor$; exact finite-sample scaling $T_p/(T_p - K)$ matching `statsmodels`, R `sandwich::NeweyWest(..., adjust=TRUE)`, and Stata `newey`. | PASS |

---

## 3. Defects Found & Fixes Applied

### A. Critical Numerical Precision & Serialization Bugs

1. **Lossy fixed-point JSON float formatting (`crates/eventstudy-core/src/io.rs`, `json_format_f64`)**
   - **Defect:** `format!("{value:.15}")` formatted every `f64` in fixed-point with 15 decimal places, truncating small p-values to `0.000000000000000` (`100%` relative error on `patell_p = 2.528e-22`, `bmp_p = 7.209e-17`, and `bhar_p_parametric = 4.068e-16`; `42.7%` error on `cross_sectional_p = 7.006e-16`; `7.8e-6` error on `cowan_gsign_p = 4.153e-11`) and losing significant digits on small variances (`sigma_sq ~ 1e-4`).
   - **Fix:** Switched `json_format_f64` to lossless IEEE-754 round-trip formatting (`{value:e}` outside `[1e-4, 1e15)`, `{value}` inside, `"0.0"` for `±0.0`, `"null"` for non-finite). All p-value relative errors dropped from up to `1.0` down to `<= 1.50e-13`.

2. **Catastrophic cancellation in `student_t_two_sided_p` (`crates/eventstudy-core/src/stats.rs`)**
   - **Defect:** Passing only `x = 1 / (1 + t^2 / df)` into `regularized_incomplete_beta` suffered two cancellations: (i) `1 - x` cancellation for small `t^2 / df` (producing **`3.59e-9`** error at `df = 9999, t = 1e-5` — failing the `1e-10` target on `scale.csv`'s exact DOF — and **`7.98e-7`** error at `df = 1e6, t = 1e-6`); and (ii) `ln_gamma(a + 0.5) - ln_gamma(a)` cancellation for large `a = df/2` (producing `7.44e-14` error on `parity.csv`'s `kp_bmp_p` at `df = 199` and `1.97e-11` at `df = 1e6, t = 1.96`).
   - **Fix:** Implemented cancellation-free `ln_gamma_ratio_lanczos(a, b)` via the exact Lanczos difference identity with Horner evaluation of $\ln(1 + u) - u$; passed exact `(x, 1 - x)` and cancellation-free `(ln_x, ln_omx)` into `betacf_pair` (with cancellation-free leading term `((a + 1)*omx + (1 - b)*x) / (a + 1)` and `MAX_ITER = 2000` for large-$N$ `binomial_cdf`); added Fisher's (1925) / A&S 26.7.5 3-term asymptotic expansion for `df >= 1e5 && t^4 < 0.01 * df`. Error dropped to **`0.0`** at `df = 9999, t = 1e-5`, **`2.22e-16`** (1 ULP) on `kp_bmp_p` (`df = 199`), and `< 1e-14` up to `df = 1e9`.

3. **Overflow/underflow to `NaN` in `sample_moments_finite` skewness (`crates/eventstudy-core/src/stats.rs`)**
   - **Defect:** `m3 / (nf * std_dev^3)` overflowed to `inf / inf = NaN` for large scales (`|x| ~ 1e150`) and underflowed to `0 / 0 = NaN` for tiny scales (`|x| ~ 1e-150`). Also guarded `normal_inv_cdf` Halley refinement against subnormal `pdf <= f64::MIN_POSITIVE`.
   - **Fix:** Added a scale-invariant `max_abs_dev` rescaling fallback triggered only when `std_dev` leaves `[1e-100, 1e100]` or `m2`/`m3` is non-finite (zero overhead on the bootstrap hot path).

4. **Underflow/overflow in `pearson_corr_unrolled4` and `NaN`-swallowing `.max(0.0)` (`crates/eventstudy-core/src/linalg.rs`)**
   - **Defect:** `(vx * vy).sqrt()` underflowed to `0.0` at `|x| ~ 1e-80` and overflowed to `inf` at `|x| ~ 1e80`, silently returning `0.0` correlation; `mean_and_norm_sq_centered_unrolled4` used `.max(0.0)` which in IEEE-754 silently turns `NaN` into `0.0`.
   - **Fix:** Computed `vx.sqrt() * vy.sqrt()` after checking finite positive `vx, vy` (extending dynamic range by 154 orders of magnitude) and replaced `.max(0.0)` with `if raw < 0.0 { 0.0 } else { raw }` so `NaN` is preserved rather than masked.

### B. Validation, Safety & CLI Bugs

5. **Unchecked per-event overlapping window overrides (`crates/eventstudy-core/src/engine.rs`, `returns.rs`)**
   - **Defect:** When `EventSpec::estimation_window` or `EventSpec::event_window` was overridden per event, `EventStudyEngine::run` and `compute_event_returns_prepared` did not enforce `ev_win.validate(est_win)?`, allowing overlapping estimation and event windows to bypass `EventstudyError::InvalidWindowSpec`.
   - **Fix:** Validated effective `(est_win, ev_win)` pairs per event in `engine.rs` and added `ev_win.min_observations` + calendar non-overlap (`est_last < ev_first`) enforcement in `returns.rs`.

6. **`MarketAdjusted` `EstimationWindow::validate` mismatch (`crates/eventstudy-core/src/types.rs`)**
   - **Defect:** Allowed `min_observations = 1` for `MarketAdjusted` (`K = 0`), whereas `ols.rs` requires `M >= 2` for unbiased sample variance (`M - 1` divisor).
   - **Fix:** Enforced `(model.param_count() + 1).max(2)` in `EstimationWindow::validate`.

7. **Unsorted-index / silent-`NaN` guards in parametric & non-parametric tests (`tests_parametric.rs`, `tests_nonparametric.rs`)**
   - **Defect:** `compute_cda_std` and `corrado_rank_test` computed `min_rel`/`max_rel` from only `first()`/`last()`, risking out-of-bounds indexing if a caller manually supplied unsorted indices; `cowan_generalized_sign_test` evaluated `NaN > 0.0` as `false` instead of returning `NonFiniteInput`; `kolari_pynnonen_correlation_summary` omitted `!cg.ev_days.is_empty()` on `g == h` under `EventWindowOverlap`.
   - **Fix:** Scanned all indices for `[min_rel, max_rel]`, added slice length and `is_finite()` checks in `corrado_rank_test` and `cowan_generalized_sign_test`, and guarded empty `ev_days` in `kolari_pynnonen_correlation_summary`.

8. **Invalid inferred `min_observations` on short unified CSVs (`crates/eventstudy-core/src/io.rs`)**
   - **Defect:** `est_len.clamp(10, 60)` produced `min_observations = 10 > est_len` whenever `est_len < 10`.
   - **Fix:** Replaced with `est_len.min(60)`.

9. **Silent override of explicit `--bhar-reps 2000` in `eventstudy parity` (`crates/eventstudy-cli/src/main.rs`)**
   - **Defect:** `execute_parity` checked `if config.bhar_bootstrap_reps == StudyConfig::default().bhar_bootstrap_reps { config.bhar_bootstrap_reps = 500; }`, silently clobbering an explicit `--bhar-reps 2000`.
   - **Fix:** Set `bhar_bootstrap_reps: 500` as the `parse_parity_args` default prior to flag parsing and removed the post-hoc override.

### C. Benchmark Fairness & Oracle Fixes

10. **`statsmodels` default `pinv` vs QR mismatch in Calendar-Time OLS (`benchmarks/bench_python.py`)**
    - **Defect:** `sm.OLS(y_p, z_p).fit(...)` defaulted to SVD pseudoinverse (`method="pinv"`), causing `4.702e-12` discrepancy on `alpha_t` against both Rust QR and Stata `newey` (which agreed with each other to `0.0`).
    - **Fix:** Passed `method="qr"` to `sm.OLS(...).fit(method="qr", cov_type="HAC", ...)`. Calendar-Time `alpha_t` diff vs Rust fell from `4.702e-12` to **`2.220e-15`** (`alpha` diff `8.67e-19`, `r_squared` diff `0.0`).

11. **Zero-variance bootstrap draw guards across Python, R, and Stata oracles (`bench_python.py`, `bench_r.R`, `bench_stata.do`)**
    - **Defect:** A constant bootstrap draw (`bs == 0`) divided by zero in Python (`NaN`), R (`NA` propagating into `bhar_p_boot = null`), and Stata (missing `.`, which compares `abs(.) >= abs(t_sa)` as **true** in Stata because `.` is $+\infty$).
    - **Fix:** Guarded `bs > 0` cleanly in all three oracles, matching Rust's behavior.

12. **P-value relative-error and StataNow cross-checks in parity runner (`benchmarks/compare_parity.py`)**
    - **Defect:** Checked only absolute differences (allowing truncated tiny p-values like `2.53e-22 -> 0.0` to pass `<= 1e-10`) and did not cross-check `benchmarks/stata_results.json`.
    - **Fix:** Added mandatory `pvalue_rel_diff <= tol` gating across all 10 analytical p-values and automatic `stata_parity` verification whenever `benchmarks/stata_results.json` is present.

---

## 4. Benchmark Fairness Assessment

All four engines (`eventstudy-rs`, `bench_python.py`, `bench_r.R`, `bench_stata.do`) were verified on the exact same `parity.csv` (200 events × 400 real Cboe VIX trading days, 200 real FDIC banks, Shiller 10Y $R_f$) and `scale.csv` (10,000 events × 2,500 days, 50 crisis clusters × 200 banks) with identical model (`FF5`, $K=6$), windows (`[-250, -11]` estimation, `[-5, +5]` event), SCAR definition (`ExactCovariance`), Patell scaling (`SumVariance`), KP weighting (`EstimationOnly`), Newey-West lag rule & finite-sample $T_p/(T_p - K)$ scaling, and BHAR bootstrap replications (`500` on parity, `2,000` on scale, `subsample_ratio = 0.25`):

- **Algorithmic note (favorable to Python & R, not Rust):** On `scale.csv`, `bench_python.py` and `bench_r.R` group events by calendar date and perform only **50** batched cluster QR factorizations, whereas `eventstudy-core` performs **10,000** full column-pivoted per-event Householder QR factorizations and $(X'X)^{-1}$ inversions across 16 threads. Rust still delivers **`4.24x`** compute speedup over vectorized NumPy/SciPy (`81.5 ms` vs `345.7 ms`), **`3.27x`** lower peak RSS (`127.9 MiB` vs `417.9 MiB`), and **`487x`** compute speedup over StataNow 19.5 SE (`39,692 ms`).
- **Execution status on this host:** Rust (`cargo test` / `verify.sh` / CLI) and Python (`bench_python.py`, `compare_parity.py`) ran live after all edits; `Rscript` and `stata-se` are not installed on this Linux host, so `bench_r.R` and `bench_stata.do` edits were verified statically (balanced delimiters and exact semantic equivalence) and `benchmarks/stata_results.json` (generated on StataNow 19.5 SE) was re-verified against the updated Rust release binary (`max_abs_diff = 8.53e-14`, `max_pvalue_rel_diff = 2.12e-13`).

---

## 5. Final Verification Results

| Gate | Command / Check | Result |
|---|---|---|
| Local CI (`verify.sh`) | Zero `.github/`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace --release` | **PASS** (5 CLI + 8 core + 37 integration = **50 tests, 0 failures**) |
| Parity (`parity.csv`, Rust vs Python) | `$BENCH_PY benchmarks/compare_parity.py` | **PASS** (`max_abs_diff = 4.263e-14`, `max_pvalue_rel_diff = 1.497e-13`) |
| Scale Parity (`scale.csv`, Rust vs Python) | `$BENCH_PY benchmarks/compare_parity.py` | **PASS** (`max_abs_diff = 2.842e-14` across 10,000 events) |
| StataNow Parity (Rust vs `stata_results.json`) | `$BENCH_PY benchmarks/compare_parity.py` | **PASS** (parity `max_abs_diff = 8.527e-14`, `max_pval_rel = 2.122e-13`; scale `3.553e-14`) |
| Zero-dependency & safety audit | `Cargo.toml` inspection + regex grep for `unwrap`/`expect`/`panic!` | **PASS** (0 external crates in core/cli; 0 panic macros) |
