# PhD Econometrics & Empirical Finance Guide: `eventstudy-rs`

A rigorous, replication-ready handbook for running short-horizon and long-horizon event studies with `eventstudy-rs` (crate `eventstudy-core`, CLI `eventstudy`, and Python/R/Stata wrappers).

Every equation matches `crates/eventstudy-core/src/` and [docs/MATH_SPEC.md](MATH_SPEC.md) verbatim. Every empirical and Monte Carlo number in Section 6 is copied directly from running `cargo run --release --example phd_replication` (`2.11s` total wall-clock for 9,600 Monte Carlo studies + policy replication).

---

## 1. Econometric Architecture & Design Choices

An event study asks whether corporate, regulatory, or macroeconomic events generate returns that differ from an asset-pricing benchmark. Choose the estimator family to match the horizon and correlation structure of your design:

| Research Horizon | Primary Estimand | Recommended Inference | `eventstudy-core` API |
|---|---|---|---|
| Short horizon (`1–21` trading days), staggered dates, homoskedastic | `CAAR` | `Patell Z`, `BMP t`, `Corrado Z` | `EventStudyEngine` (`ScarMethod::ExactCovariance`) |
| Short horizon, event-induced volatility ($c > 1$) | `CAAR` | `BMP t`, `Cowan GSign Z` | `StudyConfig { bmp_dof_rescale, .. }` |
| Short horizon, **calendar-clustered** dates ($\rho > 0$) | `CAAR` | **`KP-BMP t`**, `KP-Patell Z`, `CDA t`, KP-adjusted 95% CI | `KpOverlapWeighting::EstimationOnly` (default) |
| Medium/long horizon (`20–1,250` days), investor experience | `BHAR` | Skewness-adjusted $t_{\text{sa}}$ + bootstrap $p_{\text{boot}}$ | `BharBenchmark::MatchedSeries`, `bhar_bootstrap_reps: 2_000` |
| Long horizon (`60–1,250` days), clustered waves (Fama 1998) | Calendar-time $\hat{\alpha}_p$ | WLS($N_t$) or OLS with Newey–West (1987, 1994) HAC | `run_calendar_time_alpha` + `CovarianceEstimator::NeweyWest` |

### Core Configuration Mapping

```rust
use eventstudy_core::{
    BharBenchmark, CalendarTimeConfig, CalendarTimeRegression, CovarianceEstimator,
    EstimationWindow, EventStudyEngine, EventWindow, FactorModel, KpOverlapWeighting,
    PatellScaling, PortfolioWeighting, ScarMethod, StudyConfig,
};

let config = StudyConfig {
    model: FactorModel::FamaFrench5,                  // K = 6 (intercept + 5 factors)
    estimation_window: EstimationWindow::new(-250, -11, 120),
    event_window: EventWindow::new(-5, 5, 11),
    scar_method: ScarMethod::ExactCovariance,         // Kolari & Pynnonen (2010, Eq. 4)
    patell_scaling: PatellScaling::SumVariance,       // Patell (1976, Eq. 9 & 12)
    bmp_dof_rescale: false,                           // true => KP (2010, Eq. 7)
    kp_overlap_weighting: KpOverlapWeighting::EstimationOnly,
    kp_min_overlap: 2,
    bhar_benchmark: BharBenchmark::MatchedSeries,
    bhar_bootstrap_reps: 2_000,
    bhar_bootstrap_subsample_ratio: 0.25,             // Lyon, Barber & Tsai (1999)
    bhar_seed: 20_260_515,
    ..StudyConfig::default()
};
```

---

## 2. Exact Mathematical Specification & Equations

### 2.1 Normal-Return Benchmark Models (`ols.rs`)

Let $\mathcal{E}_i$ ($M_i = |\mathcal{E}_i|$) be the valid estimation-window trading dates for event $i$, strictly preceding the valid event-window dates $\mathcal{W}_i$ ($W_i = |\mathcal{W}_i|$), with $\tau_{\text{est,end}} < \tau_1$. Over $t \in \mathcal{E}_i$:

$$y_{i,t} = \mathbf{x}_{i,t}^\top \boldsymbol{\theta}_i + \varepsilon_{i,t}, \qquad \hat{\sigma}_{\varepsilon_i}^2 = \frac{\|\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\theta}}_i\|_2^2}{M_i - K}, \qquad \nu_i = M_i - K.$$

| `FactorModel` Variant | $K$ | Dependent Variable $y_{i,t}$ | Regressor Row $\mathbf{x}_{i,t}^\top$ |
|---|---:|---|---|
| `MarketAdjusted` | $0$ | $R_{i,t} - R_{m,t}$ | none ($\alpha_i=0, \beta_i=1$ imposed; variance uses $M_i - 1$) |
| `ConstantMean` | $1$ | $R_{i,t}$ | $[1]$ |
| `MarketModel` | $2$ | $R_{i,t}$ | $[1, \; R_{m,t}]$ |
| `MarketModelExcess` | $2$ | $R_{i,t} - R_{f,t}$ | $[1, \; R_{m,t} - R_{f,t}]$ |
| `FamaFrench3` | $4$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t]$ |
| `Carhart4` | $5$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t, \; \text{UMD}_t]$ |
| `FamaFrench5` | $6$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t, \; \text{RMW}_t, \; \text{CMA}_t]$ |
| `FamaFrench6` | $7$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t, \; \text{RMW}_t, \; \text{CMA}_t, \; \text{UMD}_t]$ |
| `Custom { factor_count: p, use_excess_returns }` | $p+1$ | $R_{i,t}$ or $R_{i,t}-R_{f,t}$ | $[1, \; f_{1,t}, \dots, f_{p,t}]$ |

**Numerical conditioning (`linalg.rs`):** Rather than forming normal equations $\mathbf{X}_i^\top \mathbf{X}_i$ (which squares the condition number $\kappa(\mathbf{X}_i)^2$ under correlated factors such as HML and CMA, where empirical $\rho \approx 0.65$), `eventstudy-core` executes column-pivoted Householder QR:

$$\mathbf{X}_i \mathbf{P}_i = \mathbf{Q}_i \begin{bmatrix} \mathbf{R}_i \\ \mathbf{0} \end{bmatrix}, \qquad \mathbf{v}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{v} = \|\mathbf{z}\|_2^2 \ge 0 \quad (\mathbf{R}_i^\top \mathbf{z} = \mathbf{P}_i^\top \mathbf{v}).$$

This guarantees strict non-negativity of forecast-error variance factors in IEEE-754 `f64` and traps rank-deficient windows via `EventstudyError::SingularDesignMatrix`.

### 2.2 Abnormal Returns & Exact Forecast-Error Covariance (`returns.rs`)

Because every day in $\mathcal{W}_i$ shares the same estimated parameter vector $\hat{\boldsymbol{\theta}}_i$, the out-of-sample abnormal return vector $\widehat{\mathbf{AR}}_i = \mathbf{y}_i^* - \mathbf{X}_i^* \hat{\boldsymbol{\theta}}_i$ has non-diagonal conditional covariance (MacKinlay 1997; Salinger 1992):

$$\mathbf{V}_i = \sigma_{\varepsilon_i}^2 \left( \mathbf{I}_{W_i} + \mathbf{X}_i^* (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} {\mathbf{X}_i^*}^\top \right).$$

Defining $\mathbf{s}_i = {\mathbf{X}_i^*}^\top \mathbf{1}_{W_i} = \sum_{t \in \mathcal{W}_i} \mathbf{x}_{i,t}$, the exact single-day and cumulative variance factors are:

$$C_{i,\tau} = 1 + \mathbf{x}_{i,\tau}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{x}_{i,\tau}, \qquad C_i^{\text{CAR}} = \mathbf{1}_{W_i}^\top \left(\mathbf{I}_{W_i} + \mathbf{X}_i^* (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} {\mathbf{X}_i^*}^\top\right) \mathbf{1}_{W_i} = W_i + \mathbf{s}_i^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{s}_i.$$

- **`ScarMethod::ExactCovariance` (default):**
  $$SCAR_i^{\text{exact}} = \frac{CAR_i}{\hat{\sigma}_{\varepsilon_i} \sqrt{C_i^{\text{CAR}}}} \sim t_{\nu_i} \text{ under } H_0.$$
- **`ScarMethod::SumOfSar` (legacy Patell 1976 Eq. 11):**
  $$CSAR_i^{\text{Patell}} = \frac{1}{\sqrt{W_i}} \sum_{t \in \mathcal{W}_i} \frac{AR_{i,t}}{\hat{\sigma}_{\varepsilon_i}\sqrt{C_{i,t}}}.$$
  *(Omits off-diagonal forecast-error covariances across days inside $\mathcal{W}_i$.)*
- **Unit-variance finite-sample rescaling (Kolari & Pynnönen 2010 Eq. 5, for $\nu_i > 2$):**
  $$SCAR_i^* = SCAR_i \sqrt{\frac{\nu_i - 2}{\nu_i}}, \qquad \operatorname{Var}(SCAR_i^*) = 1 \text{ under } H_0.$$

Cross-sectional aggregation reports $AAR_\tau = N_\tau^{-1} \sum_{i \in \mathcal{I}_\tau} AR_{i,\tau}$ and $CAAR = N^{-1} \sum_{i=1}^N CAR_i$ (identically equal to $\sum_\tau AAR_\tau$ when the event window is balanced).

### 2.3 Parametric Test Battery (`tests_parametric.rs`)

1. **Cross-Sectional $t$-Test** ($\text{df} = N - 1$):
   $$t_{\text{CS}} = \frac{\sqrt{N} \, CAAR}{s_{CAR}}, \qquad s_{CAR}^2 = \frac{1}{N-1}\sum_{i=1}^N (CAR_i - CAAR)^2.$$
2. **Brown & Warner (1980, 1985) CDA $t$-Test** ($\text{df} = L_1^* - 1$):
   $$t_{\text{CDA}}(\tau_1, \tau_2) = \frac{CAAR(\tau_1, \tau_2)}{\sqrt{L_2}\,\hat{S}_{\text{CDA}}}, \qquad \hat{S}_{\text{CDA}} = \sqrt{\frac{1}{L_1^*-1}\sum_{r} (\overline{AR}_r - \overline{\overline{AR}})^2}.$$
3. **Patell (1976) $Z$-Test** (requires $\nu_i = M_i - K > 2$, evaluated against $\mathcal{N}(0, 1)$):
   $$Z_{\text{Patell}}^{\text{SumVar}} = \frac{\sum_{i=1}^N SCAR_i}{\sqrt{\sum_{i=1}^N \frac{\nu_i}{\nu_i - 2}}}, \qquad Z_{\text{Patell}}^{\text{UnitRescaled}} = \frac{1}{\sqrt{N}}\sum_{i=1}^N SCAR_i^*.$$
4. **Boehmer, Musumeci & Poulsen (1991, BMP) $t$-Test** ($\text{df} = N - 1$, robust to event-induced variance $\operatorname{Var}(AR_{i,\tau}) = c \cdot \sigma_{\varepsilon_i}^2 C_{i,\tau}$):
   $$t_{\text{BMP}} = \frac{\sqrt{N}\,\bar{z}}{S_z}, \qquad z_i = SCAR_i \text{ (or } SCAR_i^* \text{ if } \texttt{bmp\_dof\_rescale = true}).$$
5. **Kolari & Pynnönen (2010, *RFS*) Cross-Sectional Correlation Adjustment:**
   Let $\hat{\rho}_{ij}^{\text{est}}$ be the sample Pearson correlation of estimation-window OLS residuals $\hat{e}_{i,t}, \hat{e}_{j,t}$ over overlapping calendar dates $\mathcal{O}_{ij} = \mathcal{E}_i \cap \mathcal{E}_j$ (when $|\mathcal{O}_{ij}| \ge m_{\min}$), with mean off-diagonal correlation $\bar{r} = \frac{2}{N(N-1)}\sum_{i<j}\hat{\rho}_{ij}$:
   $$\text{VIF}_{\text{Patell}} = 1 + (N - 1)\bar{r}, \qquad Z_{\text{KP-Patell}} = \frac{Z_{\text{Patell}}}{\sqrt{1 + (N-1)\bar{r}}}, \qquad t_{\text{KP-BMP}} = t_{\text{BMP}} \sqrt{\frac{1 - \bar{r}}{1 + (N-1)\bar{r}}}.$$
   - **Exact $O(NM)$ cohort-sum identity:** Events sharing the exact same calendar-date mask $\mathcal{E}_{C_g}$ are grouped into cohorts $C_1, \dots, C_G$. Using demeaned, unit-$\ell_2$-normalized residual vectors $\tilde{\mathbf{u}}_i^{(gh)}$,
     $$\sum_{i \in C_g, j \in C_h} \hat{\rho}_{ij}^{\text{est}} = \left(\sum_{i \in C_g} \tilde{\mathbf{u}}_i^{(gh)}\right)^\top \left(\sum_{j \in C_h} \tilde{\mathbf{v}}_j^{(gh)}\right).$$
     This avoids $O(N^2)$ memory (`~800 MB` at $N=10{,}000$) while matching explicit pairwise enumeration to machine precision ($\sim 10^{-16}$).
   - **KP-Adjusted 95% Confidence Interval** (used in `examples/phd_replication.rs` Panel C):
     $$\widehat{CAAR} \pm t_{N-1,\,0.975} \cdot \frac{s_{CAR}}{\sqrt{N}} \cdot \sqrt{\frac{1 + (N - 1)\bar{r}}{1 - \bar{r}}}.$$

### 2.4 Non-Parametric Test Battery (`tests_nonparametric.rs`)

1. **Corrado (1989) / Corrado–Zivney (1992) / Campbell–Wasley (1993) Rank Test:**
   Pool $\mathcal{C}_i = \mathcal{E}_i \cup \mathcal{W}_i$ ($T_i = M_i + W_i$), assign ascending average mid-ranks $K_{i,t} \in [1, T_i]$, transform to $U_{i,t} = K_{i,t} / (T_i + 1)$ (exact mean $0.5$), and compute:
   $$\tilde{U}_r = \frac{1}{\sqrt{N_r}}\sum_{i \in \mathcal{I}_r} \left(U_{i,t_i^*+r} - \frac{1}{2}\right), \qquad S(U) = \sqrt{\frac{1}{T_{\text{rel}}}\sum_r \tilde{U}_r^2}, \qquad Z_{\text{Corrado}}(\tau_1, \tau_2) = \frac{\sum_{\tau=\tau_1}^{\tau_2} \tilde{U}_\tau}{\sqrt{L_2^*}\,S(U)}.$$
2. **Cowan (1992) Generalized Sign Test:**
   Estimate baseline positive-return frequency $\hat{p} = N^{-1}\sum_{i=1}^N \hat{p}_i$ from estimation-window residuals ($\hat{p}_i = M_i^{-1}\sum_{t \in \mathcal{E}_i} \mathbb{I}(\hat{e}_{i,t} > 0)$). Letting $w = \sum_{i=1}^N \mathbb{I}(CAR_i > 0)$:
   $$Z_{\text{GSign}} = \frac{w - N\hat{p}}{\sqrt{N\hat{p}(1 - \hat{p})}},$$
   paired with the exact two-sided finite-sample binomial $p$-value computed via the regularized incomplete beta function $I_{1-\hat{p}}(N-k, k+1)$.

### 2.5 Long-Horizon BHAR & Calendar-Time Portfolio Alpha (`returns.rs`, `calendar_time.rs`)

- **Buy-and-Hold Abnormal Returns (Barber & Lyon 1997; Lyon, Barber & Tsai 1999):**
  $$BHAR_i = \prod_{t \in \mathcal{W}_i}(1 + R_{i,t}) - \prod_{t \in \mathcal{W}_i}(1 + E[R_{i,t}]).$$
  Evaluated via Neumaier-compensated log-space $1 + \operatorname{expm1}(\sum \operatorname{ln1p}(r_t))$ with exact direct-multiplication fallback when any $r_t \le -1.0$ (preventing `NaN`/`-inf` on equity wipeouts). Inference uses the Johnson (1978) / Lyon–Barber–Tsai (1999, Eq. 5) skewness-adjusted $t$-statistic:
  $$t_{\text{sa}} = \sqrt{N}\left(S + \frac{1}{3}\hat{\gamma} S^2 + \frac{1}{6N}\hat{\gamma}\right), \qquad S = \frac{\overline{BHAR}}{s_{BHAR}}, \quad \hat{\gamma} = \frac{\sum (BHAR_i - \overline{BHAR})^3}{N s_{BHAR}^3},$$
  plus deterministic `Xoshiro256PlusPlus` subsample bootstrapping ($n_b = \lfloor 0.25 N \rfloor$, Phipson–Smyth $p_{\text{boot}} = (1 + \#\{|t_{\text{sa}}^{(b)}| \ge |t_{\text{sa}}|\}) / (B + 1)$).
- **Calendar-Time Portfolio Alpha (Fama 1998; Mitchell & Stafford 2000):**
  On each calendar date $t$ with $N_t \ge N_{\min}$ active event firms, form EW or VW portfolio return $R_{p,t}$ and estimate:
  $$R_{p,t} - R_{f,t} = \alpha_p + \mathbf{f}_t^\top \boldsymbol{\beta}_p + u_t$$
  via OLS ($\omega_t=1$), WLS($N_t$), or WLS($\sqrt{N_t}$). Newey–West (1987, 1994) HAC uses Bartlett weights $w(\ell, L) = 1 - \ell/(L+1)$, automatic lag $L = \lfloor 4(T_p/100)^{2/9}\rfloor$, exact weighted score vectors $\tilde{u}_t \tilde{\mathbf{z}}_t = \omega_t \hat{u}_t \mathbf{z}_t$, and finite-sample multiplier $T_p / (T_p - K)$.

---

## 3. Formal Identification Assumptions (A1–A6)

| ID | Assumption | What Breaks It in Practice | Diagnostic / Test |
|---|---|---|---|
| **A1** | **Unanticipated Event Timing & Market Efficiency.** $\tau = 0$ captures the first public arrival of the shock; no prior leakage or confounding concurrent news. | Pre-announcement rumors, press leaks, overlapping earnings/guidance dates, or delayed market reaction. | Placebo window `[-10, -6]`; inspect daily `AAR` profile `[-5, +5]` for pre-event drift. |
| **A2** | **Strict Window Separation & Parameter Stability.** $\mathcal{E}_i \cap \mathcal{W}_i = \emptyset$ and $\boldsymbol{\theta}_i$ is stable across $\mathcal{E}_i \cup \mathcal{W}_i$. | Estimation window touches $\tau_1$; structural regime shifts (e.g., GFC volatility, M&A leverage jump). | `EventWindow::validate` enforces $\tau_{\text{est,end}} < \tau_1$; test sensitivity across `[-180,-11]` vs `[-250,-11]`. |
| **A3** | **Correct Normal-Return Model (Bad-Model Problem).** $\mathbb{E}[\varepsilon_{i,t}\mid \mathbf{X}_i] = 0$. | Omitting size/value/profitability/investment/momentum tilts (especially acute at long horizons; Fama 1998). | Compare `MarketAdjusted`, `MarketModel`, `FF3`, `Carhart4`, `FF5`, `FF6`; check stability of `CAAR` and $\bar{r}$. |
| **A4** | **Cross-Sectional Independence (Naive Tests).** $\operatorname{Cov}(\varepsilon_{i,t}, \varepsilon_{j,t}) = 0$ for $i \ne j$. | Regulatory rulings, banking crises, industry shocks, or same-day macro announcements. | Inspect $\bar{r}$ and $\text{VIF} = 1 + (N-1)\bar{r}$; use **`KP-BMP t`**, **`KP-Patell Z`**, **`CDA t`**, or **Calendar-Time Portfolio Alpha**. |
| **A5** | **Constant Event-Window Variance (Patell / CDA).** $\operatorname{Var}(\varepsilon_{i,\tau}) = \sigma_{\varepsilon_i}^2$. | High-uncertainty announcements routinely double or triple return volatility ($c \in [2, 5]$). | Compare `Patell Z` vs `BMP t`. Large divergence signals $c \ne 1$; rely on **`BMP t`** / **`KP-BMP t`**. |
| **A6** | **Distributional Regularity (Normality / Symmetry).** Thin tails and symmetric cross-section. | Fat-tailed daily returns, micro-cap outliers, compounding skewness in multi-year BHAR. | Compare `BMP t` vs `Corrado Z` & `GSign Z`; use **`t_sa` + `p_boot`** for BHAR. |

---

## 4. Common Pitfalls & Referee-2 Defense Matrix

| Pitfall | Failure Mode / Bias | `eventstudy-rs` Safeguard |
|---|---|---|
| **Reporting `Patell Z` or `CS t` on regulatory/crisis dates** | Naive 5% false-positive rate explodes to **35%–73%** when $\rho = 0.15$ (see Table 1 Panel C). | Always report `KP-BMP t`, $\bar{r}$, and `VIF = 1 + (N-1)\bar{r}` alongside `BMP t`. |
| **Using `Patell Z` or `CDA t` under event-induced variance** | Under $c = 3.0$, `Patell Z` and `CDA t` reject **25.8%–29.5%** under $H_0$ (Table 1 Panel B). | Default to `BMP t` (or `KP-BMP t` when clustered). |
| **Normal-equation OLS on correlated FF5/FF6 factors** | Squaring $\kappa(\mathbf{X})$ degrades accuracy when HML & CMA correlate at $\sim 0.65$. | Column-pivoted Householder QR in `linalg.rs`; `condition_proxy` exposed per event. |
| **Ignoring off-diagonal forecast-error covariance in `SCAR`** | `SumOfSar` understates multi-day `CAR` variance when $\sum_{t \in \mathcal{W}_i} \mathbf{x}_{i,t}$ is extreme. | Default `ScarMethod::ExactCovariance` uses exact $C_i^{\text{CAR}} = W_i + \mathbf{s}_i^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1}\mathbf{s}_i$. |
| **Naive log-return BHAR on distressed firms** | `ln(1 + R)` produces `-inf`/`NaN` if a failing bank experiences $R_{i,t} = -100\%$. | Automatic direct-multiplication fallback yielding exact gross return `0.0`. |
| **Unadjusted BHAR $t$-stat on skewed long-run returns** | Right-skewness biases standard $t$ negatively on positive shifts and mis-sizes tails. | Reports Johnson (1978) / LBT (1999) $t_{\text{sa}}$ and deterministic subsample bootstrap $p_{\text{boot}}$. |
| **Over-interpreting a single `[-5,+5]` window** | Masks pre-event leakage or post-event reversal. | Always run a pre-event placebo (`[-10,-6]`), narrow window (`[-1,+1]`), and daily `AAR` table. |
| **Wrong score scaling in WLS Newey–West HAC** | Using $\omega_t^{1/2}\hat{u}_t \mathbf{z}_t$ instead of $\omega_t \hat{u}_t \mathbf{z}_t$ biases HAC SEs in calendar-time regressions. | `calendar_time.rs` uses exact weighted score $\tilde{u}_t \tilde{\mathbf{z}}_t = \omega_t \hat{u}_t \mathbf{z}_t$. |
| **Non-PSD partial-overlap correlation matrix** | Pairwise-complete $\hat{\mathbf{R}}$ under partial overlap can produce $1 + (N-1)\bar{r} \le 0$. | Returns `EventstudyError::InvalidVariance` rather than silent `NaN`. |

---

## 5. Diagnostic Interpretation Playbook

Use this decision table when test statistics in a single study disagree:

| Observed Pattern | Likely Econometric Diagnosis | Action / Reporting Rule |
|---|---|---|
| `\|Patell Z\| >> \|BMP t\|` (and `\|CDA t\| >> \|BMP t\|`) | **Event-induced variance** ($c > 1$): abnormal volatility increased around $\tau = 0$. | Discard `Patell Z` and `CDA t`; cite **`BMP t`** (and `KP-BMP t` if $\bar{r} > 0$). |
| `\|BMP t\| >> \|KP-BMP t\|` with $\bar{r} > 0.02$ | **Calendar clustering / latent sector factor**: residual correlation inflates naive $t$-stats by $\sqrt{(1+(N-1)\bar{r})/(1-\bar{r})}$. | Lead with **`KP-BMP t`**, report $\bar{r}$ and `VIF`, and verify with **Calendar-Time Alpha** or a **matched control group**. |
| `\|BMP t\|` large, `\|Corrado Z\|` & `\|GSign Z\|` small | **Extreme outliers** driving the mean `CAR` while the median firm did not move. | Inspect cross-sectional quantiles of `CAR_i`, run winsorization check, and report both parametric and non-parametric tests. |
| `Placebo [-10,-6]` significant on `BMP t`, insignificant on `KP-BMP t` | **Common-shock false alarm** across clustered dates (exactly what occurs in Section 6.2 Panel B!). | Report `KP-BMP t` for the placebo; do not discard the design solely due to a naive `BMP t`. |
| Strong `CAR` in `[-1,+1]`, weak `CTPA alpha` in `[0,+60]` | **Power dilution / correlation**: event shock diluted across 61 daily periods + higher portfolio variance from $\rho > 0$. | State both horizons transparently: announcement-effect magnitude from short-window `CAR` and post-event drift test from `CTPA`. |
| `MarketModel` $\bar{r}$ much higher than `FF5` $\bar{r}$ | **Omitted style factors** (e.g., bank SMB/HML loadings) masquerading as idiosyncratic correlation. | Upgrade benchmark to `FF3`/`FF5` (Section 6.2 Panel A shows $\bar{r}$ dropping from `0.2043` to `0.1240`). |

---

## 6. Worked Walkthrough of `examples/phd_replication.rs`

Run the entire Monte Carlo power study and empirical-style policy replication locally with zero external crates:

```bash
cargo run --release --example phd_replication
```

Observed runtime: **`2.11s`** total (`2.08s` for `24 cells × 400 reps = 9,600` full FF5 event studies + `0.02s` for the banking-policy replication including `2,000`-rep BHAR bootstraps).

### 6.1 Part I — Monte Carlo Finite-Sample Size, Power, Bias, RMSE & 95% CI Coverage

DGP: Fama–French 5-Factor daily returns ($M_i = 240$ over `[-250, -11]`, $W_i = 5$ over `[-2, +2]`, HML–CMA correlation `0.65`, heterogeneous $\sigma_{\varepsilon_i} \in [0.010, 0.028]$, event profile `[0.10, 0.20, 0.40, 0.20, 0.10]` summing to $\text{CAAR}_0$, $R = 400$ deterministic `Xoshiro256PlusPlus` replications per cell, two-sided $\alpha = 5\%$):

| Panel | $N$ | $\text{CAAR}_0$ (%) | Bias (bp) | RMSE (bp) | CS 95% Cov. (%) | KP 95% Cov. (%) | $\bar{r}$ | CS $t$ (%) | CDA $t$ (%) | Patell (%) | BMP $t$ (%) | KP-BMP (%) | Corrado (%) | GSign (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Clean i.i.d.** ($c=1, \rho=0$) | 25 | 0.00 | -8.29 | 83.43 | 96.5 | -- | -0.0003 | 3.5 | 3.2 | 3.5 | 4.0 | 3.2 | 2.2 | 2.5 |
| A | 25 | 0.50 | +5.29 | 93.09 | 93.8 | -- | -0.0001 | 9.2 | 10.8 | 12.0 | 10.8 | 11.0 | 9.2 | 7.0 |
| A | 25 | 1.00 | +0.63 | 93.33 | 95.2 | -- | 0.0000 | 19.8 | 22.8 | 24.8 | 21.2 | 22.5 | 21.8 | 17.2 |
| A | 25 | 2.00 | -1.09 | 90.22 | 94.5 | -- | -0.0002 | 60.2 | 61.5 | 70.0 | 66.8 | 67.5 | 66.5 | 46.5 |
| A | 50 | 0.00 | +0.70 | 60.85 | 96.0 | -- | -0.0003 | 4.0 | 4.2 | 4.5 | 4.2 | 4.0 | 5.5 | 5.5 |
| A | 50 | 0.50 | -4.87 | 66.05 | 96.0 | -- | -0.0002 | 13.0 | 12.0 | 13.2 | 13.5 | 14.8 | 13.2 | 13.5 |
| A | 50 | 1.00 | +1.32 | 65.34 | 94.8 | -- | 0.0001 | 37.5 | 39.2 | 42.8 | 41.8 | 42.0 | 40.2 | 28.8 |
| A | 50 | 2.00 | +2.41 | 63.61 | 95.0 | -- | 0.0001 | 87.8 | 89.5 | 94.8 | 94.2 | 93.0 | 93.0 | 79.8 |
| A | 100 | 0.00 | -2.69 | 45.68 | 94.0 | -- | 0.0000 | 6.0 | 6.2 | 5.8 | 6.2 | 6.8 | 6.2 | 3.5 |
| A | 100 | 0.50 | -3.07 | 45.08 | 96.0 | -- | -0.0000 | 16.5 | 17.5 | 21.2 | 21.2 | 21.8 | 20.0 | 15.2 |
| A | 100 | 1.00 | -1.08 | 45.88 | 95.0 | -- | 0.0000 | 58.5 | 62.2 | 70.0 | 69.2 | 70.0 | 68.0 | 52.2 |
| A | 100 | 2.00 | -4.13 | 44.85 | 95.2 | -- | 0.0000 | 99.5 | 99.2 | 99.8 | 99.8 | 99.8 | 99.8 | 98.0 |
| **B: Event Var.** ($c=3, \rho=0$) | 25 | 0.00 | -4.16 | 157.32 | 94.8 | -- | -0.0001 | 5.2 | **29.5** | **27.0** | **6.0** | **6.0** | 12.8 | 4.8 |
| B | 25 | 1.00 | -5.23 | 150.60 | 95.5 | -- | -0.0001 | 9.5 | 32.8 | 35.8 | 11.2 | 11.5 | 18.5 | 8.8 |
| B | 50 | 0.00 | -8.12 | 109.07 | 96.0 | -- | -0.0000 | 4.0 | **26.2** | **25.8** | **3.5** | **4.2** | 10.8 | 5.8 |
| B | 50 | 1.00 | -9.35 | 103.64 | 96.5 | -- | -0.0001 | 10.8 | 39.8 | 43.5 | 12.8 | 14.0 | 23.0 | 11.0 |
| B | 100 | 0.00 | -7.13 | 76.49 | 95.8 | -- | 0.0001 | 4.2 | **27.2** | **25.8** | **3.8** | **4.5** | 11.0 | 7.0 |
| B | 100 | 1.00 | -3.59 | 81.75 | 93.8 | -- | 0.0000 | 26.5 | 57.5 | 61.5 | 29.2 | 30.8 | 44.2 | 19.5 |
| **C: Clustered** ($c=2, \rho=0.15$) | 25 | 0.00 | -6.56 | 251.83 | **66.2** | **95.2** | 0.1488 | **33.8** | 15.2 | **48.5** | **35.2** | **5.2** | 8.5 | 27.2 |
| C | 25 | 2.00 | -9.76 | 264.51 | 60.5 | 96.5 | 0.1498 | 48.2 | 30.8 | 61.8 | 50.5 | 13.5 | 21.2 | 40.8 |
| C | 50 | 0.00 | +11.23 | 262.19 | **43.8** | **95.0** | 0.1486 | **56.2** | 19.8 | **67.0** | **57.2** | **6.0** | 10.2 | 49.0 |
| C | 50 | 2.00 | +4.40 | 235.49 | 50.8 | 97.0 | 0.1485 | 64.8 | 30.2 | 75.0 | 67.5 | 13.2 | 20.5 | 58.8 |
| C | 100 | 0.00 | -14.90 | 229.09 | **35.2** | **96.5** | 0.1508 | **64.8** | 13.2 | **73.0** | **67.0** | **4.2** | 8.5 | 58.0 |
| C | 100 | 2.00 | +0.09 | 230.77 | 41.2 | 97.5 | 0.1493 | 74.0 | 29.5 | 83.8 | 77.5 | 14.5 | 20.5 | 71.0 |

**Key quantitative takeaways:**
- **Panel A (baseline):** Unbiased (`|Bias| <= 8.29 bp`), RMSE scales accurately as $1/\sqrt{N}$ (`83.43 -> 60.85 -> 45.68 bp` under $H_0$), empirical 95% CI coverage sits at `94.0%–96.5%`, and power at $\text{CAAR}_0 = +2.00\%$ reaches `99.8%` for Patell/BMP/KP-BMP/Corrado at $N = 100$.
- **Panel B (event-induced variance $c=3$):** Under $H_0$, `CDA t` (`26.2%–29.5%`) and `Patell Z` (`25.8%–27.0%`) reject at >5× nominal size, while `BMP t` (`3.5%–6.0%`) and `KP-BMP t` (`4.2%–6.0%`) preserve exact 5% size and `94.8%–96.0%` CI coverage.
- **Panel C (calendar clustering $\rho=0.15$, $c=2$):** As $N$ grows from `25` to `100`, naive `CS 95%` coverage collapses from `66.2%` to **`35.2%`** and naive `BMP t` false rejections climb from `35.2%` to **`67.0%`** (`Patell Z` reaches **`73.0%`**). Exact `KP-BMP t` recovers **`4.2%–6.0%`** size and the KP-adjusted 95% CI restores **`95.0%–96.5%`** coverage. Notice also that `RMSE` barely falls with $N$ (`251.83 -> 262.19 -> 229.09 bp`) — an exact empirical illustration of the irreducible $\rho \sigma^2$ cross-sectional correlation floor!

### 6.2 Part II — Worked Bank Capital Surcharge Exercise (Synthetic Replication Panel)

Deterministic synthetic panel (`seed = 20260515`) modeled on FDIC-style bank cross-sections: `120` banks (`60` Capital-Constrained SIFI-tier with `-2.40%` announcement shock over `[-1, +1]`, `-0.04%/d` drift over `[+2, +20]`, and $c=2.5$; `60` Well-Capitalized Regional controls with `-0.15%` shock, `0%` drift, and $c=1.2$), `650` trading days, `3` clustered regulatory milestone dates (`t = 310, 410, 510`), and banking-sector residual correlation $\rho \approx 0.12$.

- **Model Sensitivity (`N=120`, `[-5, +5]`):**
  - Moving from `Market-Adjusted` (`r_bar = 0.2022`, `KP-BMP = -0.598`) and `Market Model` (`r_bar = 0.2043`, `KP-BMP = -0.669`) to `FF3–FF6` reduces residual correlation sharply to **`0.1236–0.1243`** by absorbing shared bank SMB/HML tilts, while `CAAR` stays remarkably stable (`-2.020%` to `-2.179%`).
- **Event Windows, Placebo & BHAR (`FF5`, `N=120`):**
  - `Placebo [-10, -6]`: `CAAR = -1.104%`, naive `BMP t = -3.364***` (false alarm under clustering!), **`KP-BMP t = -0.793`** (correctly insignificant).
  - `Announcement [-1, +1]`: `CAAR = -0.807%`, `BMP t = -2.124**`, `KP-BMP t = -0.501`, `BHAR = -0.783%`, `t_sa = -2.403`, `p_boot = 0.0190`.
  - `Baseline [-5, +5]`: `CAAR = -2.132%`, `BMP t = -3.919***`, `KP-BMP t = -0.924`, `BHAR = -2.059%`, `t_sa = -4.149`, `p_boot = 0.0005`.
  - `Post-Drift [+2, +20]`: `CAAR = -0.813%`, `BMP t = -1.732*`, `KP-BMP t = -0.408`, matched `BHAR = -1.311%`, `t_sa = -2.440`, `p_boot = 0.0290`.
- **Subsample Heterogeneity (`FF5`, Matched-Benchmark BHAR):**
  - `Constrained [-1, +1]` ($N=60$): `CAAR = -1.592%`, `KP-BMP = -0.917`, `Corrado = -1.679*`, `BHAR = -1.557%`, `p_boot = 0.0085`.
  - `Well-Capitalized [-1, +1]` ($N=60$): `CAAR = -0.022%`, `KP-BMP = 0.001`, `Corrado = 0.105`, `BHAR = -0.091%`, `p_boot = 0.8056`.
  - Welch diff `[-1, +1]`: **`-1.570%` (`t = -2.328`, `df = 106.3`, `p = 0.02180`)**; `[-5, +5]`: **`-2.140%` (`t = -2.084`, `df = 108.5`, `p = 0.03954`)**.
  - *Methodological caveat for Referee 2:* When treated and control firms share the exact same milestone dates, both the cross-sectional Welch test and single-sample `p_boot` ignore cross-firm residual correlation; pair them with difference-portfolio regressions (long Constrained minus short Well-Capitalized) in calendar time.
- **Calendar-Time Portfolio Alpha (`Constrained`, `[0, +60]`, `FF5`, `T_p = 183`, NW automatic lag `L = 4`):**
  - `EW-OLS (NW HAC)`: `+0.27 bp/d` (`SE = 6.15 bp/d`, `t_NW = 0.044`, `p_NW = 0.9646`, `R^2 = 0.8180`).
  - `EW-WLS(N_t) (NW HAC)`: `+0.27 bp/d` (`SE = 6.15 bp/d`, `t_NW = 0.044`, `p_NW = 0.9646`, `R^2 = 0.8180`) — identical to `EW-OLS` because the 3 non-overlapping 61-day windows each hold exactly $N_t = 20$ banks.
  - `VW-WLS(N_t) (NW HAC)`: `-0.53 bp/d` (`SE = 6.63 bp/d`, `t_NW = -0.080`, `p_NW = 0.9362`, `R^2 = 0.8078`).
  - *Power lesson:* Averaging the injected `-180 bp` day-`[0,+1]` impact plus `-76 bp` drift across 61 trading days yields only `-4.2 bp/d` true average alpha — smaller than 1 Newey–West standard error (`6.15 bp/d`), illustrating why calendar-time regressions have low power on short-lived shocks relative to event-time windows.

LaTeX output (`\begin{table}` with `booktabs` and `threeparttable`) is emitted directly to stdout as Tables 1, 2, and 3; include `\usepackage{booktabs,threeparttable,amsmath}` in your paper preamble.

---

## 7. Migrating Existing Stata, R & Python Code to `eventstudy-rs`

Build the zero-dependency binary once (offline, no crates downloaded):

```bash
cargo build --release   # produces target/release/eventstudy
```

All three wrappers auto-discover `target/release/eventstudy` (or honor `EVENTSTUDY_BIN=/path/to/eventstudy`).

### 7.1 Stata → `wrappers/stata/eventstudy.ado`

**Before (legacy `statsby` / `regress` loop — `38.58s` on 10,000 events on M4):**

```stata
statsby _b _se (e(rmse)), by(event_id) saving(est, replace): ///
    regress exret mktrf smb hml rmw cma if inrange(rel_day, -250, -11)
* Manually merge back, predict AR, compute SAR, SCAR, KP rho_bar in Mata...
```

**After (compiled Rust backend via pure Mata JSON parser — `45.57 ms` compute on M4, `846.6x` faster):**

```stata
adopath ++ "wrappers/stata"
import delimited "crsp_ff5_panel.csv", clear

* Works directly with CRSP/Compustat variable names and [if]/[in] filters
eventstudy if year >= 2007, ///
    date(caldt) security(permno) return(ret) event(ann_flag) ///
    rf(rf) mkt(mktrf) smb(smb) hml(hml) rmw(rmw) cma(cma) ///
    model(ff5) eststart(-250) estend(-11) evstart(-5) evend(5) ///
    bharreps(2000) calendartime

ereturn list                 // e(caar), e(patell_z), e(bmp_t), e(kp_bmp_t), e(kp_rbar), e(ct_alpha)
return list                  // mirrored scalars in r()
matrix list e(tests)         // 8x5 parametric & non-parametric test matrix
matrix list e(daily)         // daily AAR, cumulative AAR, and test statistics
```

### 7.2 R → `wrappers/r/eventstudy.R`

**Before (`data.table` + `lm` + `sandwich` — `423 ms` compute on 10,000 events on M5):**

```r
# Per-cluster lm() / qr() fits, manual S_i'(X'X)^(-1)S_i, manual KP correlation loop
```

**After (uses `data.table::fwrite` + embedded RFC-8259 parser — `37.45 ms` compute on M5, `11.29x` faster):**

```r
source("wrappers/r/eventstudy.R")

res <- eventstudy(
  df,                         # data.frame, data.table, or CSV path
  model = "ff5",
  est_start = -250L, est_end = -11L,
  ev_start = -5L,    ev_end = 5L,
  bhar_reps = 2000L,
  calendar_time = TRUE
)
print(res)
res$tests                     # tidy data.frame of all parametric & non-parametric tests
res$daily                     # daily AAR, CAAR, BMP, KP-BMP, Corrado
res$events                    # per-event CAR, SCAR, BHAR, betas, R^2
res$calendar_time             # CTPA alpha, SE, t_NW, p_NW, lag, R^2
```

### 7.3 Python → `wrappers/python/eventstudy_py.py` (or direct Rust)

**Before (`pandas` / `statsmodels` loop — `693 ms` compute on 10,000 events on `agentbox3`):**

```python
for eid, g in df.groupby("event_id"):
    res = sm.OLS(y_est, X_est).fit()
    ...
```

**After (typed dataclasses backed by `numpy.ndarray`):**

```python
import sys
sys.path.insert(0, "wrappers/python")
from eventstudy_py import run_event_study, run_calendar_time

res = run_event_study(
    df,                       # pandas/polars DataFrame, dict of arrays, or CSV path
    model="ff5",
    est_start=-250, est_end=-11,
    ev_start=-5,    ev_end=5,
    bhar_reps=2000,
    calendar_time=True,
)
print(res.summary())
car_array = res.events.car    # np.ndarray (float64)
betas = res.events.betas      # np.ndarray (N, K)
```

For large Monte Carlo simulations, specification sweeps, or zero-I/O latency (like `examples/phd_replication.rs` completing `9,600` FF5 studies in `2.08s`), embed `eventstudy-core` directly as a local path dependency in Cargo.

### 7.4 CLI & Replication Archive Parity Protocol

Before submitting a replication package to a journal (e.g., *JFE*, *RFS*, *JF*, *AER*), certify numerical equivalence against legacy scripts and verify zero external dependencies:

```bash
# 1. Generate exact parity JSON (coefficients, SEs, daily aggregates, all tests, per-event rows)
target/release/eventstudy parity --input my_panel.csv --model ff5 --output parity_out.json

# 2. Verify cross-engine parity against Python / Stata oracles (target <= 1e-10)
python3 benchmarks/compare_parity.py

# 3. Run full offline verification gate (no .github/, rustfmt, clippy -D warnings, release tests)
bash scripts/verify.sh
```

Verified cross-engine parity on `benchmarks/data/parity.csv` and `scale.csv` (see [README.md](../README.md) and [AUDIT_REPORT.md](AUDIT_REPORT.md)): max absolute difference `2.842e-14` vs Python 3.12, `3.553e-14` vs StataNow 19.5 SE, `6.608e-13` vs R 4.6.2, and `0.000e+00` bit-for-bit across Apple M4 and M5.

---

## 8. Primary References

- Barber, B. M., & Lyon, J. D. (1997). Detecting long-run abnormal stock returns. *Journal of Financial Economics*, 43(3), 341–372.
- Boehmer, E., Musumeci, J., & Poulsen, A. B. (1991). Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2), 253–272.
- Brown, S. J., & Warner, J. B. (1985). Using daily stock returns: The case of event studies. *Journal of Financial Economics*, 14(1), 3–31.
- Campbell, C. J., & Wasley, C. E. (1993). Measuring security price performance using daily NASDAQ returns. *Journal of Financial Economics*, 33(1), 73–92.
- Corrado, C. J. (1989). A nonparametric test for abnormal security-price performance in event studies. *Journal of Financial Economics*, 23(2), 385–395.
- Corrado, C. J., & Zivney, T. L. (1992). The specification and power of the sign test in event study hypothesis tests. *Journal of Financial and Quantitative Analysis*, 27(3), 465–478.
- Cowan, A. R. (1992). Nonparametric event study tests. *Review of Quantitative Finance and Accounting*, 2(4), 343–358.
- Fama, E. F. (1998). Market efficiency, long-term returns, and behavioral finance. *Journal of Financial Economics*, 49(3), 283–306.
- Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.
- Johnson, N. J. (1978). Modified $t$ tests and confidence intervals for asymmetrical populations. *JASA*, 73(363), 536–544.
- Kolari, J. W., & Pynnonen, S. (2010). Event study testing with cross-sectional correlation of abnormal returns. *The Review of Financial Studies*, 23(11), 3996–4025.
- Lyon, J. D., Barber, B. M., & Tsai, C. L. (1999). Improved methods for tests of long-run abnormal stock returns. *The Journal of Finance*, 54(1), 165–201.
- MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13–39.
- Mitchell, M. L., & Stafford, E. (2000). Managerial decisions and long-term stock price performance. *The Journal of Business*, 73(3), 287–329.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Newey, W. K., & West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *The Review of Economic Studies*, 61(4), 631–653.
- Patell, J. M. (1976). Corporate forecasts of earnings per share and stock price behavior. *Journal of Accounting Research*, 14(2), 246–276.
- Salinger, M. (1992). Standard errors in event studies. *Journal of Financial and Quantitative Analysis*, 27(1), 39–53.
