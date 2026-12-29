# Mathematical Specification: `eventstudy-rs`

High-Throughput Corporate Finance Event Study Engine in Pure Base Rust (`f64`, zero external dependencies, target numerical parity $\le 10^{-10}$ against independent double-precision reference implementations).

---

## 1. Notation, Calendar Indexing, and Window Geometry

Let $\mathcal{D} = (d_0, d_1, \dots, d_{T_{\text{cal}}-1})$ be a strictly increasing sequence of calendar trading dates mapped to integer trading-day indices $t \in \{0, 1, \dots, T_{\text{cal}} - 1\}$. Let $\mathcal{S} = \{0, 1, \dots, S - 1\}$ index securities.

An event study consists of $N \ge 1$ corporate events $\{(s_i, t_i^*)\}_{i=1}^N$, where security $s_i \in \mathcal{S}$ experiences an event at calendar trading-day index $t_i^* \in \{0, \dots, T_{\text{cal}} - 1\}$. Relative event time for event $i$ is:
$$\tau = t - t_i^* \in \mathbb{Z}.$$

Each event specifies two non-overlapping relative-time intervals:

1. **Estimation window:** $[\tau_{\text{est,start}}, \, \tau_{\text{est,end}}]$ with nominal length $L_1 = \tau_{\text{est,end}} - \tau_{\text{est,start}} + 1$.
2. **Event window:** $[\tau_1, \, \tau_2]$ with nominal length $L_2 = \tau_2 - \tau_1 + 1$, requiring strict separation $\tau_{\text{est,end}} < \tau_1$ (the gap $(\tau_{\text{est,end}}, \tau_1)$ prevents pre-event information leakage from contaminating normal return parameters).

For event $i$, define the valid (finite, non-missing) calendar-index sets where security return $R_{s_i, t}$ and all required model factor values $\mathbf{x}_t$ (and $R_{f,t}$ when excess returns are used) are finite IEEE-754 `f64` numbers:
$$\mathcal{E}_i = \left\{ t \in [t_i^* + \tau_{\text{est,start}}, \, t_i^* + \tau_{\text{est,end}}] \cap [0, T_{\text{cal}}-1] : R_{s_i, t}, \mathbf{x}_t \text{ finite} \right\}, \qquad M_i = |\mathcal{E}_i| \le L_1,$$
$$\mathcal{W}_i = \left\{ t \in [t_i^* + \tau_1, \, t_i^* + \tau_2] \cap [0, T_{\text{cal}}-1] : R_{s_i, t}, \mathbf{x}_t \text{ finite} \right\}, \qquad W_i = |\mathcal{W}_i| \le L_2.$$

The combined estimation-and-event observation pool used in non-parametric rank tests is $\mathcal{C}_i = \mathcal{E}_i \cup \mathcal{W}_i$ with valid size $T_i = |\mathcal{C}_i| = M_i + W_i$.

---

## 2. Normal Return Benchmark Models (Estimation-Window OLS)

### 2.1 Unified Linear Factor Formulation

All linear normal-return benchmarks share the regression model over estimation-window dates $t \in \mathcal{E}_i$:
$$y_{i,t} = \mathbf{x}_{i,t}^\top \boldsymbol{\theta}_i + \varepsilon_{i,t}, \qquad \mathbb{E}[\varepsilon_{i,t} \mid \mathbf{X}_i] = 0, \qquad \operatorname{Var}(\varepsilon_{i,t} \mid \mathbf{X}_i) = \sigma_{\varepsilon_i}^2,$$
with design matrix $\mathbf{X}_i \in \mathbb{R}^{M_i \times K}$, response vector $\mathbf{y}_i \in \mathbb{R}^{M_i}$, parameter vector $\boldsymbol{\theta}_i \in \mathbb{R}^K$, and degrees of freedom $\nu_i = M_i - K$.

| Model | Code | $K$ | Dependent Variable $y_{i,t}$ | Regressor Row $\mathbf{x}_{i,t}^\top$ | Reference |
|---|---|---|---|---|---|
| Market-Adjusted | `MarketAdjusted` | $0$ | $R_{i,t} - R_{m,t}$ | none ($\alpha_i = 0, \beta_i = 1$ imposed) | Brown & Warner (1980, 1985) |
| Constant Mean Return | `ConstantMean` | $1$ | $R_{i,t}$ | $[1]$ | MacKinlay (1997, Eq. 1) |
| Market Model (raw) | `MarketModel` | $2$ | $R_{i,t}$ | $[1, \; R_{m,t}]$ | MacKinlay (1997, Eq. 3) |
| Market Model (excess) | `MarketModelExcess` | $2$ | $R_{i,t} - R_{f,t}$ | $[1, \; R_{m,t} - R_{f,t}]$ | MacKinlay (1997, Sec. 4) |
| Fama-French 3-Factor | `FamaFrench3` | $4$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t]$ | Fama & French (1993) |
| Carhart 4-Factor | `Carhart4` | $5$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t, \; \text{UMD}_t]$ | Carhart (1997) |
| Fama-French 5-Factor | `FamaFrench5` | $6$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t, \; \text{RMW}_t, \; \text{CMA}_t]$ | Fama & French (2015) |
| Fama-French 6-Factor | `FamaFrench6` | $7$ | $R_{i,t} - R_{f,t}$ | $[1, \; \text{MKT}_t, \; \text{SMB}_t, \; \text{HML}_t, \; \text{RMW}_t, \; \text{CMA}_t, \; \text{UMD}_t]$ | Fama & French (2018) |
| Custom $p$-Factor | `Custom(p)` | $p+1$ | $R_{i,t}$ or $R_{i,t} - R_{f,t}$ | $[1, \; f_{1,t}, \dots, f_{p,t}]$ | General APT / Factor Model |

Here $\text{MKT}_t = R_{m,t} - R_{f,t}$ is the market excess return, $\text{SMB}_t$ (Small Minus Big) is size, $\text{HML}_t$ (High Minus Low) is value, $\text{RMW}_t$ (Robust Minus Weak) is profitability, $\text{CMA}_t$ (Conservative Minus Aggressive) is investment, and $\text{UMD}_t$ (Up Minus Down / MOM) is momentum.

### 2.2 Objective, Gradient, Hessian, and Stable QR Factorization

For $K \ge 1$, OLS minimizes the sum of squared estimation-window residuals:
$$\mathcal{L}(\boldsymbol{\theta}_i) = \frac{1}{2} \|\mathbf{y}_i - \mathbf{X}_i \boldsymbol{\theta}_i\|_2^2,$$
with exact gradient and Hessian:
$$\nabla_{\boldsymbol{\theta}_i} \mathcal{L}(\boldsymbol{\theta}_i) = -\mathbf{X}_i^\top (\mathbf{y}_i - \mathbf{X}_i \boldsymbol{\theta}_i) = \mathbf{0}, \qquad \nabla^2_{\boldsymbol{\theta}_i} \mathcal{L}(\boldsymbol{\theta}_i) = \mathbf{X}_i^\top \mathbf{X}_i \in \mathbb{R}^{K \times K}.$$

Rather than solving the normal equations $\mathbf{X}_i^\top \mathbf{X}_i \boldsymbol{\theta}_i = \mathbf{X}_i^\top \mathbf{y}_i$—which squares the condition number $\kappa(\mathbf{X}_i^\top \mathbf{X}_i) = \kappa(\mathbf{X}_i)^2$ and degrades accuracy under correlated FF5/FF6 factors such as HML and CMA—`eventstudy-core` computes a **Householder QR factorization with column pivoting** (Golub & Van Loan, 2013, Algorithm 5.4.1):
$$\mathbf{X}_i \mathbf{P}_i = \mathbf{Q}_i \begin{bmatrix} \mathbf{R}_i \\ \mathbf{0}_{(M_i - K) \times K} \end{bmatrix},$$
where $\mathbf{Q}_i \in \mathbb{R}^{M_i \times M_i}$ is orthogonal (stored implicitly via Householder vectors), $\mathbf{R}_i \in \mathbb{R}^{K \times K}$ is upper triangular with non-increasing diagonal magnitude $|R_{11}| \ge |R_{22}| \ge \dots \ge |R_{KK}|$, and $\mathbf{P}_i \in \mathbb{R}^{K \times K}$ is a column permutation matrix.

- **Rank deficiency & ill-conditioning guard:** $\mathbf{X}_i$ is declared rank-deficient if $|R_{11}| = 0$ or $|R_{KK}| \le \epsilon_{\text{tol}} |R_{11}|$, where default $\epsilon_{\text{tol}} = \max(M_i, K) \cdot \epsilon_{\text{mach}} \cdot 10^2 \approx 2.22 \times 10^{-14} \max(M_i, K)$ (and configurable condition-number cap $\kappa_{\max} = 10^{12}$).
- **Coefficient vector:** Let $\mathbf{c}_i = (\mathbf{Q}_i^\top \mathbf{y}_i)_{1:K} \in \mathbb{R}^K$. Solve $\mathbf{R}_i \tilde{\boldsymbol{\theta}}_i = \mathbf{c}_i$ by back-substitution and unpermute $\hat{\boldsymbol{\theta}}_i = \mathbf{P}_i \tilde{\boldsymbol{\theta}}_i$.
- **Exact Gram inverse without forming $\mathbf{X}_i^\top \mathbf{X}_i$:**
  $$(\mathbf{X}_i^\top \mathbf{X}_i)^{-1} = \mathbf{P}_i \mathbf{R}_i^{-1} (\mathbf{R}_i^{-1})^\top \mathbf{P}_i^\top.$$
- **Guaranteed non-negative quadratic forms:** For any vector $\mathbf{v} \in \mathbb{R}^K$, solve the lower-triangular system $\mathbf{R}_i^\top \mathbf{z} = \mathbf{P}_i^\top \mathbf{v}$ by forward substitution; then:
  $$\mathbf{v}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{v} = \|\mathbf{z}\|_2^2 \ge 0.$$
  This guarantees strict non-negativity in IEEE-754 `f64` arithmetic even for poorly scaled factors.

### 2.3 Estimation Residuals, Variance, and Fit Statistics

Let $\hat{\mathbf{e}}_i = \mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\theta}}_i \in \mathbb{R}^{M_i}$ be the estimation-window residual vector and $\text{SSE}_i = \sum_{t \in \mathcal{E}_i} \hat{e}_{i,t}^2$ (evaluated via Neumaier compensated summation).

- **Unbiased error variance** (MacKinlay, 1997, Eq. 7 generalized to $K$ regressors):
  $$\hat{\sigma}_{\varepsilon_i}^2 = \frac{\text{SSE}_i}{M_i - K}, \qquad \nu_i = M_i - K.$$
  Minimum observations: $M_i \ge K + 1$ for unbiased $\hat{\sigma}_{\varepsilon_i}^2$; $M_i \ge K + 3$ ($\nu_i > 2$) for finite-sample Patell variance normalization.
- **Market-Adjusted Model ($K = 0$):** $AR_{i,t} = R_{i,t} - R_{m,t}$ directly. Unbiased sample variance over $\mathcal{E}_i$ is $\hat{\sigma}_{\varepsilon_i}^2 = \frac{1}{M_i - 1} \sum_{t \in \mathcal{E}_i} (AR_{i,t} - \overline{AR}_{i,\mathcal{E}})^2$ (with an optional zero-mean mode $\frac{1}{M_i} \sum_{t \in \mathcal{E}_i} AR_{i,t}^2$ when zero drift is imposed).
- **Goodness of fit:** Let $\bar{y}_i = \frac{1}{M_i} \sum_{t \in \mathcal{E}_i} y_{i,t}$ and $\text{SST}_i = \sum_{t \in \mathcal{E}_i} (y_{i,t} - \bar{y}_i)^2$ (two-pass compensated). When $\text{SST}_i > 0$:
  $$R_i^2 = 1 - \frac{\text{SSE}_i}{\text{SST}_i}, \qquad \bar{R}_i^2 = 1 - (1 - R_i^2)\frac{M_i - 1}{M_i - K}.$$

---

## 3. Abnormal Returns: AR, CAR, AAR, CAAR, SAR, and SCAR

### 3.1 Event-Window Abnormal Returns and Exact Forecast-Error Covariance

Let $\mathbf{X}_i^* \in \mathbb{R}^{W_i \times K}$ and $\mathbf{y}_i^* \in \mathbb{R}^{W_i}$ collect the valid event-window rows $t \in \mathcal{W}_i$. The event-window abnormal return vector is:
$$\widehat{\mathbf{AR}}_i = \mathbf{y}_i^* - \mathbf{X}_i^* \hat{\boldsymbol{\theta}}_i \in \mathbb{R}^{W_i}, \qquad AR_{i,\tau} = y_{i, t_i^*+\tau} - \mathbf{x}_{i, t_i^*+\tau}^\top \hat{\boldsymbol{\theta}}_i.$$

Because $\hat{\boldsymbol{\theta}}_i - \boldsymbol{\theta}_i = (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{X}_i^\top \boldsymbol{\varepsilon}_i$ is independent of the out-of-sample event-window innovations $\boldsymbol{\varepsilon}_i^*$ under $H_0$ and strict non-overlap ($\mathcal{E}_i \cap \mathcal{W}_i = \emptyset$), the exact conditional covariance matrix of $\widehat{\mathbf{AR}}_i$ is (MacKinlay, 1997, Eq. 11–13; Salinger, 1992):
$$\mathbf{V}_i = \operatorname{Var}(\widehat{\mathbf{AR}}_i \mid \mathbf{X}_i, \mathbf{X}_i^*) = \sigma_{\varepsilon_i}^2 \left( \mathbf{I}_{W_i} + \mathbf{X}_i^* (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} {\mathbf{X}_i^*}^\top \right) \in \mathbb{R}^{W_i \times W_i}.$$

Critically, $\mathbf{V}_i$ has **non-zero off-diagonal entries** $\sigma_{\varepsilon_i}^2 \mathbf{x}_{i,\tau_a}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{x}_{i,\tau_b}$ induced by sharing the same estimation-window parameter estimate $\hat{\boldsymbol{\theta}}_i$ across all days in $\mathcal{W}_i$.

### 3.2 Single-Day and Cumulative Forecast-Error Scaling

1. **Single-day forecast-error factor** (Patell, 1976, Eq. 4, generalized to $K$ factors):
   $$C_{i,\tau} = 1 + \mathbf{x}_{i,\tau}^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{x}_{i,\tau} = 1 + \|\mathbf{z}_{i,\tau}\|_2^2 \ge 1,$$
   where $\mathbf{R}_i^\top \mathbf{z}_{i,\tau} = \mathbf{P}_i^\top \mathbf{x}_{i,\tau}$. For the Market Model ($K = 2$), this simplifies algebraically to:
   $$C_{i,\tau} = 1 + \frac{1}{M_i} + \frac{(R_{m,\tau} - \bar{R}_{m,i})^2}{\sum_{t \in \mathcal{E}_i} (R_{m,t} - \bar{R}_{m,i})^2}.$$
   For the Market-Adjusted Model ($K = 0$), $C_{i,\tau} = 1$.

2. **Cumulative Abnormal Return (CAR)** and its **exact conditional variance** (MacKinlay, 1997, Eq. 15–16; Mikkelson & Partch, 1988; Salinger, 1992; Kolari & Pynnonen, 2010, Eq. 4):
   $$CAR_i(\tau_1, \tau_2) = \mathbf{1}_{W_i}^\top \widehat{\mathbf{AR}}_i = \sum_{\tau : t_i^* + \tau \in \mathcal{W}_i} AR_{i,\tau},$$
   $$\widehat{\operatorname{Var}}(CAR_i) = \mathbf{1}_{W_i}^\top \widehat{\mathbf{V}}_i \mathbf{1}_{W_i} = \hat{\sigma}_{\varepsilon_i}^2 \cdot C_i^{\text{CAR}},$$
   $$C_i^{\text{CAR}} = W_i + \mathbf{s}_i^\top (\mathbf{X}_i^\top \mathbf{X}_i)^{-1} \mathbf{s}_i = W_i + \|\mathbf{u}_i\|_2^2, \qquad \mathbf{s}_i = {\mathbf{X}_i^*}^\top \mathbf{1}_{W_i} = \sum_{t \in \mathcal{W}_i} \mathbf{x}_{i,t} \in \mathbb{R}^K,$$
   where $\mathbf{R}_i^\top \mathbf{u}_i = \mathbf{P}_i^\top \mathbf{s}_i$. For the Market Model ($K = 2$), this simplifies to:
   $$C_i^{\text{CAR}} = W_i + \frac{W_i^2}{M_i} + \frac{\left(\sum_{t \in \mathcal{W}_i} R_{m,t} - W_i \bar{R}_{m,i}\right)^2}{\sum_{t \in \mathcal{E}_i} (R_{m,t} - \bar{R}_{m,i})^2}.$$
   For the Market-Adjusted Model ($K = 0$), $C_i^{\text{CAR}} = W_i$.

### 3.3 Standardized Abnormal Returns (SAR and SCAR)

- **Single-day Standardized Abnormal Return:**
  $$SAR_{i,\tau} = \frac{AR_{i,\tau}}{\hat{\sigma}_{\varepsilon_i} \sqrt{C_{i,\tau}}}.$$
  Under $H_0$ and Gaussian i.i.d. estimation/event errors $\varepsilon_{i,t} \sim \mathcal{N}(0, \sigma_{\varepsilon_i}^2)$, $SAR_{i,\tau} \sim t_{\nu_i}$ exactly with $\nu_i = M_i - K$, so $\mathbb{E}[SAR_{i,\tau}] = 0$ and $\operatorname{Var}(SAR_{i,\tau}) = \frac{\nu_i}{\nu_i - 2}$ for $\nu_i > 2$.

- **Multi-day Standardized Cumulative Abnormal Return (two canonical definitions):**
  1. **Exact multi-period covariance (`ScarMethod::ExactCovariance`, default)** — Mikkelson & Partch (1988), Salinger (1992), Kolari & Pynnonen (2010, Eq. 4):
     $$SCAR_i^{\text{exact}} = \frac{CAR_i}{\hat{\sigma}_{\varepsilon_i} \sqrt{C_i^{\text{CAR}}}} \sim t_{\nu_i} \quad \text{under } H_0.$$
  2. **Classical Patell cumulative sum (`ScarMethod::SumOfSar`)** — Patell (1976, Eq. 11), which neglects off-diagonal estimation covariance across days $\tau_a \neq \tau_b$:
     $$CSAR_i^{\text{Patell}} = \frac{1}{\sqrt{W_i}} \sum_{\tau : t_i^* + \tau \in \mathcal{W}_i} SAR_{i,\tau}.$$
  3. **Unit-variance finite-sample rescaled SCAR** — Kolari & Pynnonen (2010, Eq. 5), for $\nu_i = M_i - K > 2$:
     $$SCAR_i^* = SCAR_i \sqrt{\frac{\nu_i - 2}{\nu_i}}, \qquad \operatorname{Var}(SCAR_i^*) = 1 \text{ under } H_0.$$

### 3.4 Cross-Sectional Aggregation (AAR and CAAR)

For each relative day $\tau \in [\tau_1, \tau_2]$, let $\mathcal{I}_\tau = \{i \in \{1,\dots,N\} : t_i^* + \tau \in \mathcal{W}_i\}$ with $N_\tau = |\mathcal{I}_\tau|$. The Average Abnormal Return (AAR) and Cumulative Average Abnormal Return (CAAR) are:
$$AAR_\tau = \frac{1}{N_\tau} \sum_{i \in \mathcal{I}_\tau} AR_{i,\tau}, \qquad CAAR(\tau_1, \tau_2) = \frac{1}{N} \sum_{i=1}^N CAR_i(\tau_1, \tau_2).$$
When the event window is balanced ($N_\tau = N$ for all $\tau \in [\tau_1, \tau_2]$), $CAAR(\tau_1, \tau_2) = \sum_{\tau=\tau_1}^{\tau_2} AAR_\tau$ identically. When missing days exist within the event window, the engine reports both $CAAR = \frac{1}{N}\sum_{i=1}^N CAR_i$ and the sum of daily averages $\sum_{\tau=\tau_1}^{\tau_2} AAR_\tau$.

---

## 4. Buy-and-Hold Abnormal Returns (BHAR)

### 4.1 Compound Return Definition and Numerical Stability

Following Barber & Lyon (1997) and Lyon, Barber & Tsai (1999), the Buy-and-Hold Abnormal Return over horizon $[\tau_1, \tau_2]$ is:
$$BHAR_i(\tau_1, \tau_2) = \underbrace{\prod_{t \in \mathcal{W}_i} (1 + R_{i,t})}_{G_i^{\text{firm}}} - \underbrace{\prod_{t \in \mathcal{W}_i} (1 + E[R_{i,t}])}_{G_i^{\text{bench}}},$$
where $E[R_{i,t}]$ is either:
- **Matched benchmark (`BharBenchmark::MatchedSeries`):** an explicit control-firm or size/book-to-market reference portfolio return $R_{b_i, t}$, or
- **Model-expected return (`BharBenchmark::ModelExpected`):** $\hat{R}_{i,t} = R_{f,t} + \mathbf{x}_{i,t}^\top \hat{\boldsymbol{\theta}}_i$ (for excess-return models) or $\hat{R}_{i,t} = \mathbf{x}_{i,t}^\top \hat{\boldsymbol{\theta}}_i$ (for raw-return models).

**Numerical evaluation for long horizons ($L_2 \in [20, 1250]$):**
- If $1 + r_t > 0$ for every $t \in \mathcal{W}_i$, compute gross return via compensated log-space accumulation:
  $$G - 1 = \operatorname{expm1}\!\left( \sum_{t \in \mathcal{W}_i} \operatorname{ln1p}(r_t) \right), \qquad G = 1 + (G - 1),$$
  using Neumaier summation to prevent drift over multi-year daily horizons.
- If any $r_t \le -1$ (e.g., total equity wipeout $R_{i,t} = -1.0$ in an FDIC bank failure), fall back to direct compensated multiplication: $G = \prod_{t \in \mathcal{W}_i} (1 + r_t)$ (yielding $G = 0.0$ exactly upon wipeout rather than $-\infty$ in log space).

### 4.2 Skewness-Adjusted $t$-Statistic (Johnson 1978; Lyon, Barber & Tsai 1999)

Compounded BHAR distributions are strongly right-skewed, inducing severe negative bias in conventional $t$-statistics for positive mean shifts and over-rejection in lower tails. Let:
$$\overline{BHAR} = \frac{1}{N} \sum_{i=1}^N BHAR_i, \qquad s_{BHAR} = \sqrt{\frac{1}{N - 1} \sum_{i=1}^N (BHAR_i - \overline{BHAR})^2},$$
$$S = \frac{\overline{BHAR}}{s_{BHAR}}, \qquad \hat{\gamma} = \frac{\sum_{i=1}^N (BHAR_i - \overline{BHAR})^3}{N \, s_{BHAR}^3}.$$

The **skewness-adjusted $t$-statistic** (Lyon, Barber & Tsai, 1999, Eq. 5; Johnson, 1978) is:
$$t_{\text{sa}} = \sqrt{N} \left( S + \frac{1}{3} \hat{\gamma} S^2 + \frac{1}{6 N} \hat{\gamma} \right).$$
Equivalently, writing the unadjusted cross-sectional $t$-statistic $t_0 = \sqrt{N}\,S$:
$$t_{\text{sa}} = t_0 + \frac{\hat{\gamma}}{3\sqrt{N}} t_0^2 + \frac{\hat{\gamma}}{6\sqrt{N}}.$$

### 4.3 Bootstrapped Skewness-Adjusted $t$-Test

Following Lyon, Barber & Tsai (1999, Section II.B), exact finite-sample critical values and two-sided $p$-values are obtained via deterministic bootstrap resampling (`Xoshiro256PlusPlus`):

1. Center observations under the null $H_0: \mathbb{E}[BHAR] = 0$: $\tilde{b}_i = BHAR_i - \overline{BHAR}$ for $i = 1, \dots, N$.
2. For $b = 1, \dots, B$ (default $B = 2{,}000$), draw a subsample of size $n_b$ (default $n_b = \max(2, \lfloor N / 4 \rfloor)$ per Lyon, Barber & Tsai 1999, or full $n_b = N$, configurable) with replacement from $\{\tilde{b}_1, \dots, \tilde{b}_N\}$.
3. Compute $\bar{b}^{(b)}$, $s^{(b)}$, $S^{(b)} = \bar{b}^{(b)} / s^{(b)}$, $\hat{\gamma}^{(b)} = \frac{1}{n_b (s^{(b)})^3} \sum_{k=1}^{n_b} (\tilde{b}_{i_k} - \bar{b}^{(b)})^3$, and:
   $$t_{\text{sa}}^{(b)} = \sqrt{n_b} \left( S^{(b)} + \frac{1}{3} \hat{\gamma}^{(b)} (S^{(b)})^2 + \frac{1}{6 n_b} \hat{\gamma}^{(b)} \right).$$
4. Two-sided empirical bootstrap $p$-value (with Phipson-Smyth finite-sample correction):
   $$p_{\text{boot}} = \frac{1 + \sum_{b=1}^B \mathbb{I}\!\left(|t_{\text{sa}}^{(b)}| \ge |t_{\text{sa}}|\right)}{B + 1}.$$

---

## 5. Calendar-Time Portfolio Alpha (CTPA)

Following Fama (1998) and Mitchell & Stafford (2000), Calendar-Time Portfolio Alpha aggregates all event firms active on each calendar date into a single portfolio return series, eliminating cross-sectional correlation bias by construction.

### 5.1 Portfolio Construction

For each calendar date $t \in \{0, \dots, T_{\text{cal}} - 1\}$, define the active event set:
$$\mathcal{A}_t = \left\{ i \in \{1, \dots, N\} : t \in [t_i^* + \tau_1, \, t_i^* + \tau_2] \text{ and } R_{s_i, t} \text{ finite} \right\}, \qquad N_t = |\mathcal{A}_t|.$$

Retain all calendar dates satisfying $N_t \ge N_{\min}$ (default $N_{\min} = 1$; commonly $N_{\min} \in \{5, 10\}$ in empirical corporate finance), yielding $T_p$ active portfolio periods indexed $t_1 < t_2 < \dots < t_{T_p}$. On each retained period $t$:

- **Equal-Weighted (EW):**
  $$R_{p,t}^{\text{EW}} = \frac{1}{N_t} \sum_{i \in \mathcal{A}_t} R_{s_i, t}.$$
- **Value-Weighted (VW):** Given positive event/security weights $w_{i,t} > 0$ (e.g., lagged market capitalization):
  $$R_{p,t}^{\text{VW}} = \frac{\sum_{i \in \mathcal{A}_t} w_{i,t} R_{s_i, t}}{\sum_{i \in \mathcal{A}_t} w_{i,t}}.$$

### 5.2 Factor Regression (OLS and WLS)

Regress portfolio excess returns on the chosen factor model ($K$ parameters including intercept $\alpha_p$):
$$R_{p,t} - R_{f,t} = \alpha_p + \mathbf{f}_t^\top \boldsymbol{\beta}_p + u_t = \mathbf{z}_t^\top \boldsymbol{\theta}_p + u_t, \qquad \mathbf{z}_t = [1, \, \mathbf{f}_t^\top]^\top \in \mathbb{R}^K.$$

Let $\mathbf{Z} \in \mathbb{R}^{T_p \times K}$, $\mathbf{y}_p \in \mathbb{R}^{T_p}$, and diagonal period weight matrix $\mathbf{W} = \operatorname{diag}(\omega_1, \dots, \omega_{T_p})$:
- **OLS:** $\omega_t = 1$.
- **WLS-Linear (Mitchell & Stafford 2000; Lyon, Barber & Tsai 1999):** $\omega_t = N_t$ (optimal GLS under constant firm-level idiosyncratic variance $\operatorname{Var}(u_t) \propto 1 / N_t$).
- **WLS-Sqrt:** $\omega_t = \sqrt{N_t}$ (intermediate weighting when cross-sectional correlation prevents variance from decaying as $1/N_t$).

Solve via QR on the transformed system $\tilde{\mathbf{Z}} = \mathbf{W}^{1/2} \mathbf{Z}$, $\tilde{\mathbf{y}}_p = \mathbf{W}^{1/2} \mathbf{y}_p$:
$$\hat{\boldsymbol{\theta}}_p = (\tilde{\mathbf{Z}}^\top \tilde{\mathbf{Z}})^{-1} \tilde{\mathbf{Z}}^\top \tilde{\mathbf{y}}_p, \qquad \hat{u}_t = y_{p,t} - \mathbf{z}_t^\top \hat{\boldsymbol{\theta}}_p, \qquad \tilde{u}_t = \sqrt{\omega_t}\,\hat{u}_t.$$

### 5.3 Classical and Newey-West (1987) HAC Covariance

- **Classical homoskedastic covariance** ($\nu = T_p - K$):
  $$\widehat{\mathbf{V}}_{\text{OLS/WLS}} = \hat{\sigma}_u^2 (\tilde{\mathbf{Z}}^\top \tilde{\mathbf{Z}})^{-1}, \qquad \hat{\sigma}_u^2 = \frac{1}{T_p - K} \sum_{t=1}^{T_p} \tilde{u}_t^2.$$
- **Newey-West (1987) HAC covariance** with Bartlett kernel $w(\ell, L) = 1 - \frac{\ell}{L + 1}$ and lag truncation $L$ (automatic default $L = \lfloor 4 (T_p / 100)^{2/9} \rfloor$ per Newey & West, 1994):
  $$\widehat{\mathbf{S}}_L = \sum_{t=1}^{T_p} \tilde{u}_t^2 \tilde{\mathbf{z}}_t \tilde{\mathbf{z}}_t^\top + \sum_{\ell=1}^{L} \left(1 - \frac{\ell}{L + 1}\right) \sum_{t=\ell+1}^{T_p} \tilde{u}_t \tilde{u}_{t-\ell} \left( \tilde{\mathbf{z}}_t \tilde{\mathbf{z}}_{t-\ell}^\top + \tilde{\mathbf{z}}_{t-\ell} \tilde{\mathbf{z}}_t^\top \right),$$
  $$\widehat{\mathbf{V}}_{\text{NW}} = \frac{T_p}{T_p - K} (\tilde{\mathbf{Z}}^\top \tilde{\mathbf{Z}})^{-1} \widehat{\mathbf{S}}_L (\tilde{\mathbf{Z}}^\top \tilde{\mathbf{Z}})^{-1},$$
  where $\tilde{\mathbf{z}}_t = \sqrt{\omega_t}\,\mathbf{z}_t$ (so $\tilde{u}_t \tilde{\mathbf{z}}_t = \omega_t \hat{u}_t \mathbf{z}_t$ is the exact weighted score vector!).
- **Alpha test statistic:**
  $$t_{\alpha} = \frac{\hat{\alpha}_p}{\sqrt{(\widehat{\mathbf{V}})_{1,1}}}, \qquad \text{evaluated against Student-}t(T_p - K).$$

---

## 6. Parametric Event-Window Test Statistics

All parametric tests are specified for both the cumulative event window ($CAR_i$, $SCAR_i$, size $N$) and every single relative day $\tau \in [\tau_1, \tau_2]$ ($AR_{i,\tau}$, $SAR_{i,\tau}$, size $N_\tau$).

### 6.1 Cross-Sectional $t$-Test (CS $t$)

$$t_{\text{CS}} = \frac{CAAR}{s_{CAR} / \sqrt{N}}, \qquad s_{CAR}^2 = \frac{1}{N - 1} \sum_{i=1}^N (CAR_i - CAAR)^2, \qquad \text{df} = N - 1.$$
Single-day analog: $t_{\text{CS},\tau} = AAR_\tau / (s_{AR,\tau} / \sqrt{N_\tau})$ with $\text{df} = N_\tau - 1$. Robust to event-induced variance, but not to cross-sectional correlation or unequal firm-level residual variance.

### 6.2 Brown & Warner (1980, 1985) Crude Dependence Adjustment (CDA $t$)

Form the equal-weighted estimation-window portfolio average abnormal return series across relative estimation days $r \in [\tau_{\text{est,start}}, \tau_{\text{est,end}}]$:
$$\overline{AR}_r = \frac{1}{N_r} \sum_{i : t_i^* + r \in \mathcal{E}_i} \hat{e}_{i, t_i^* + r}, \qquad \overline{\overline{AR}} = \frac{1}{L_1^*} \sum_{r} \overline{AR}_r,$$
$$\hat{S}_{\text{CDA}} = \sqrt{\frac{1}{L_1^* - 1} \sum_{r} (\overline{AR}_r - \overline{\overline{AR}})^2},$$
where $L_1^*$ is the number of estimation-window relative days with $N_r \ge 1$. Then:
$$t_{\text{CDA},\tau} = \frac{AAR_\tau}{\hat{S}_{\text{CDA}}}, \qquad t_{\text{CDA}}(\tau_1, \tau_2) = \frac{CAAR(\tau_1, \tau_2)}{\sqrt{L_2}\,\hat{S}_{\text{CDA}}}, \qquad \text{df} = L_1^* - 1.$$
Note: CDA captures cross-sectional dependence directly when all events share the same calendar date $t_i^* = t^*$, but is sensitive to event-induced variance changes.

### 6.3 Patell (1976) Standardized Residual Test ($Z_{\text{Patell}}$)

Requires $\nu_i = M_i - K > 2$ ($M_i \ge K + 3$) for every event $i$ so that $\operatorname{Var}(SAR_{i,\tau}) = \operatorname{Var}(SCAR_i^{\text{exact}}) = \frac{\nu_i}{\nu_i - 2} < \infty$ under $H_0$.

- **Exact finite-sample sum-variance form (`PatellScaling::SumVariance`, Patell 1976, Eq. 9 & 12):**
  $$Z_{\text{Patell},\tau} = \frac{\sum_{i \in \mathcal{I}_\tau} SAR_{i,\tau}}{\sqrt{\sum_{i \in \mathcal{I}_\tau} \frac{M_i - K}{M_i - K - 2}}}, \qquad Z_{\text{Patell}} = \frac{\sum_{i=1}^N SCAR_i}{\sqrt{\sum_{i=1}^N \frac{M_i - K}{M_i - K - 2}}}.$$
- **Unit-variance rescaled form (`PatellScaling::UnitRescaled`, Kolari & Pynnonen 2010, Eq. 5–6):**
  $$SCAR_i^* = SCAR_i \sqrt{\frac{M_i - K - 2}{M_i - K}}, \qquad Z_{\text{Patell}}^* = \frac{1}{\sqrt{N}} \sum_{i=1}^N SCAR_i^*.$$
- **Exact identity under uniform estimation length:** Whenever $M_1 = M_2 = \dots = M_N = M$,
  $$Z_{\text{Patell}} \equiv Z_{\text{Patell}}^* = \frac{1}{\sqrt{N}} \sqrt{\frac{M - K - 2}{M - K}} \sum_{i=1}^N SCAR_i.$$
- **Distribution:** Asymptotically $\mathcal{N}(0, 1)$ under $H_0$ (independent events, no event-induced variance shift). Two-sided $p$-value: $p = 2(1 - \Phi(|Z_{\text{Patell}}|)) = \operatorname{erfc}(|Z_{\text{Patell}}| / \sqrt{2})$.

### 6.4 Boehmer, Musumeci & Poulsen (1991, BMP) Standardized Cross-Sectional Test ($t_{\text{BMP}}$)

Under event-induced variance scaling $\operatorname{Var}(AR_{i,\tau}) = c \cdot \sigma_{\varepsilon_i}^2 C_{i,\tau}$ ($c > 0$ arbitrary), Patell's $Z$ is mis-scaled by $\sqrt{c}$ and severely over-rejects when $c > 1$. BMP replaces the theoretical null variance with the cross-sectional sample variance of standardized abnormal returns.

Let $z_i = SCAR_i$ (classical BMP 1991, Eq. 3) or $z_i = SCAR_i^* = SCAR_i \sqrt{\frac{\nu_i - 2}{\nu_i}}$ (DOF-normalized BMP per Kolari & Pynnonen 2010, Eq. 7; identical to classical BMP when all $M_i$ are equal):
$$\bar{z} = \frac{1}{N} \sum_{i=1}^N z_i, \qquad S_z = \sqrt{\frac{1}{N - 1} \sum_{i=1}^N (z_i - \bar{z})^2},$$
$$t_{\text{BMP}} = \frac{\bar{z}}{S_z / \sqrt{N}} = \frac{\sqrt{N}\,\bar{z}}{S_z}.$$
Single-day analog replaces $z_i$ with $SAR_{i,\tau}$ (or $SAR_{i,\tau}^*$) over $i \in \mathcal{I}_\tau$.

Notice that any common variance shift factor $c > 0$ multiplies both $\bar{z}$'s scale and $S_z$ by $\sqrt{c}$ and cancels identically. Under $H_0$ with cross-sectionally independent events, $t_{\text{BMP}} \xrightarrow{d} \mathcal{N}(0, 1)$ (finite-sample reference: Student-$t(N - 1)$; both normal and Student-$t(N-1)$ $p$-values are computable from $t_{\text{BMP}}$ and $N - 1$, with Student-$t(N-1)$ reported as the exact finite-sample $p$-value and normal asymptotic $p$-value available alongside).

### 6.5 Kolari & Pynnonen (2010, RFS) Cross-Sectional Correlation Adjustment ($t_{\text{KP-BMP}}$, $Z_{\text{KP-Patell}}$)

Event-date clustering (e.g., systemic banking crises, FDIC failure waves, regulatory announcements) induces cross-sectional correlation $\rho_{ij} = \operatorname{Corr}(\varepsilon_{i,t}, \varepsilon_{j,t})$ among event firms.

#### 6.5.1 Exact Residual Correlation Matrix $\hat{\mathbf{R}}$

For every pair of events $(i, j)$ with $1 \le i < j \le N$, let $\mathcal{O}_{ij} = \mathcal{E}_i \cap \mathcal{E}_j$ be the intersection of their valid estimation-window **calendar** date sets, with overlap size $m_{ij} = |\mathcal{O}_{ij}|$.

- If $m_{ij} < m_{\min}$ (default $m_{\min} = 2$, configurable): $\hat{\rho}_{ij}^{\text{est}} = 0$.
- If $m_{ij} \ge m_{\min}$: compute the exact sample Pearson correlation of estimation-window OLS residuals $\hat{e}_{i,t}, \hat{e}_{j,t}$ over $t \in \mathcal{O}_{ij}$:
  $$\bar{e}_i^{(ij)} = \frac{1}{m_{ij}} \sum_{t \in \mathcal{O}_{ij}} \hat{e}_{i,t}, \qquad \bar{e}_j^{(ij)} = \frac{1}{m_{ij}} \sum_{t \in \mathcal{O}_{ij}} \hat{e}_{j,t},$$
  $$\hat{\rho}_{ij}^{\text{est}} = \frac{\sum_{t \in \mathcal{O}_{ij}} \left(\hat{e}_{i,t} - \bar{e}_i^{(ij)}\right)\left(\hat{e}_{j,t} - \bar{e}_j^{(ij)}\right)}{\sqrt{\sum_{t \in \mathcal{O}_{ij}} \left(\hat{e}_{i,t} - \bar{e}_i^{(ij)}\right)^2} \sqrt{\sum_{t \in \mathcal{O}_{ij}} \left(\hat{e}_{j,t} - \bar{e}_j^{(ij)}\right)^2}},$$
  setting $\hat{\rho}_{ij}^{\text{est}} = 0$ if either overlap denominator is zero. Diagonal entries are $\hat{\rho}_{ii} = 1$, and $\hat{\rho}_{ji} = \hat{\rho}_{ij}$.

Two overlap weighting modes govern how $\hat{\rho}_{ij}$ enters the event-window correlation average $\bar{r}$:
1. **`KpOverlapWeighting::EstimationOnly` (default, standard Kolari & Pynnonen 2010):** $\hat{\rho}_{ij} = \hat{\rho}_{ij}^{\text{est}}$ directly. Exact match to Kolari & Pynnonen (2010, RFS) for calendar-clustered event studies.
2. **`KpOverlapWeighting::EventWindowOverlap` (staggered multi-date extension):** Under serially independent abnormal returns, two events whose event windows share $w_{ij} = |\mathcal{W}_i \cap \mathcal{W}_j|$ calendar days have event-window CAR correlation $\hat{\rho}_{ij} = \frac{w_{ij}}{\sqrt{W_i W_j}} \hat{\rho}_{ij}^{\text{est}}$, which reduces identically to $\hat{\rho}_{ij}^{\text{est}}$ when all events share the same event window and cleanly zeros out pairs whose event windows never overlap in calendar time.

#### 6.5.2 Mean Off-Diagonal Correlation and Variance Inflation Derivation

The mean cross-sectional residual correlation across all $\binom{N}{2}$ unordered event pairs is:
$$\bar{r} = \frac{2}{N(N - 1)} \sum_{1 \le i < j \le N} \hat{\rho}_{ij} = \frac{\mathbf{1}_N^\top \hat{\mathbf{R}} \mathbf{1}_N - N}{N(N - 1)}.$$

For standardized variables $z_1, \dots, z_N$ with common event-induced variance $c > 0$ and pairwise correlations $\rho_{ij}$ averaging $\bar{r}$ (Kolari & Pynnonen, 2010, Theorem 1 & Eq. 10–11):
$$\operatorname{Var}(\bar{z}) = \frac{c}{N}\left[1 + (N - 1)\bar{r}\right], \qquad \mathbb{E}\!\left[S_z^2\right] = c(1 - \bar{r}).$$
Consequently, the unadjusted BMP statistic $t_{\text{BMP}} = \sqrt{N}\bar{z} / S_z$ has asymptotic variance $\frac{1 + (N-1)\bar{r}}{1 - \bar{r}}$, and Patell's $Z_{\text{Patell}}$ has variance $1 + (N - 1)\bar{r}$ (when $c = 1$). Rescaling yields the **Kolari-Pynnonen Adjusted BMP** and **Adjusted Patell** statistics:
$$t_{\text{KP-BMP}} = t_{\text{BMP}} \sqrt{\frac{1 - \bar{r}}{1 + (N - 1)\bar{r}}}, \qquad Z_{\text{KP-Patell}} = \frac{Z_{\text{Patell}}}{\sqrt{1 + (N - 1)\bar{r}}}.$$

**Exactness and positive-definiteness checks:**
- For synchronized complete estimation windows, $\hat{\mathbf{R}} = \mathbf{U}^\top \mathbf{U} \succeq 0$, which guarantees $\mathbf{1}_N^\top \hat{\mathbf{R}} \mathbf{1}_N = \|\sum_i \mathbf{u}_i\|_2^2 \ge 0 \implies 1 + (N - 1)\bar{r} \ge 0$ and $\bar{r} \le 1$.
- Under arbitrary partial overlap (where pairwise-complete correlation matrices need not be positive semi-definite), if $1 + (N - 1)\bar{r} \le 0$ or $1 - \bar{r} \le 0$, the engine returns `EventstudyError::InvalidVariance` rather than producing silent `NaN`.

#### 6.5.3 Exact Algebraic Cohort-Sum Acceleration for Large $N$

Computing $\bar{r}$ by materializing all $\binom{N}{2}$ entries takes $O(N^2 \bar{m})$ time and $O(N^2)$ memory (800 MB at $N = 10{,}000$). Partition events into **cohorts** $C_1, \dots, C_G$ where every event $i \in C_g$ shares the exact same valid estimation-window calendar-date mask $\mathcal{E}_{C_g}$ (and event-window mask $\mathcal{W}_{C_g}$ under `EventWindowOverlap`).

For any pair of cohorts $(g, h)$ with overlap $\mathcal{O}_{gh} = \mathcal{E}_{C_g} \cap \mathcal{E}_{C_h}$ of size $m_{gh} \ge m_{\min}$:
- For every $i \in C_g$, let $\tilde{\mathbf{u}}_i^{(gh)} \in \mathbb{R}^{m_{gh}}$ be its estimation residual restricted to $\mathcal{O}_{gh}$, demeaned and normalized to unit $\ell_2$ norm (or $\mathbf{0}$ if constant on $\mathcal{O}_{gh}$).
- For every $j \in C_h$, let $\tilde{\mathbf{v}}_j^{(gh)} \in \mathbb{R}^{m_{gh}}$ be defined identically.
- Then the **exact** sum of all cross-cohort pairwise correlations satisfies the identity:
  $$\sum_{i \in C_g} \sum_{j \in C_h} \hat{\rho}_{ij}^{\text{est}} = \left( \sum_{i \in C_g} \tilde{\mathbf{u}}_i^{(gh)} \right)^\top \left( \sum_{j \in C_h} \tilde{\mathbf{v}}_j^{(gh)} \right),$$
  and within a single cohort ($g = h$):
  $$\sum_{\substack{i, j \in C_g \\ i < j}} \hat{\rho}_{ij}^{\text{est}} = \frac{1}{2} \left( \left\| \sum_{i \in C_g} \tilde{\mathbf{u}}_i^{(gg)} \right\|_2^2 - |\{i \in C_g : \|\tilde{\mathbf{u}}_i^{(gg)}\|_2 > 0\}| \right).$$

This identity is **mathematically exact** (matching explicit $\binom{N}{2}$ enumeration to IEEE-754 rounding $\sim 10^{-14}$), requires $O(N M)$ memory instead of $O(N^2)$, and reduces runtime at $N = 10{,}000$ from minutes to milliseconds whenever events cluster across $G \ll N$ calendar dates—while falling back seamlessly to exact pairwise overlap when $G = N$. An explicit dense $\hat{\mathbf{R}} \in \mathbb{R}^{N \times N}$ builder is also exposed for small-to-medium $N$ diagnostics and parity testing.

---

## 7. Non-Parametric Event-Window Test Statistics

### 7.1 Corrado (1989) & Corrado-Zivney (1992) Rank Test ($Z_{\text{Corrado}}$)

Non-parametric rank tests are immune to non-normality, fat tails, and extreme return outliers.

1. **Combined abnormal-return series:** For each event $i$, collect $AR_{i, t}$ across all $T_i = M_i + W_i$ valid days $t \in \mathcal{C}_i = \mathcal{E}_i \cup \mathcal{W}_i$ (estimation-window OLS residuals $\hat{e}_{i,t}$ for $t \in \mathcal{E}_i$ and out-of-sample abnormal returns $AR_{i,t}$ for $t \in \mathcal{W}_i$).
2. **Ascending mid-ranks:** Sort the $T_i$ values in ascending order and assign rank $K_{i,t} \in [1, T_i]$, assigning the **average rank** $\frac{a + b}{2}$ to any tied group spanning 1-based sorted positions $a \dots b$. Note that $\sum_{t \in \mathcal{C}_i} K_{i,t} = \frac{T_i(T_i + 1)}{2}$ holds identically even with ties.
3. **Uniform rank transformation** (Corrado & Zivney, 1992, JFQA):
   $$U_{i,t} = \frac{K_{i,t}}{T_i + 1}, \qquad \bar{U}_i = \frac{1}{T_i} \sum_{t \in \mathcal{C}_i} U_{i,t} = \frac{1}{2} \quad \text{identically}.$$
4. **Relative-day cross-sectional standardized rank score:** For each relative day $r \in \mathcal{T}_{\text{rel}} = [\tau_{\text{est,start}}, \tau_{\text{est,end}}] \cup [\tau_1, \tau_2]$, let $\mathcal{I}_r = \{i : t_i^* + r \in \mathcal{C}_i\}$ with $N_r = |\mathcal{I}_r|$. Retain all relative days with $N_r \ge 1$ (count $T_{\text{rel}} \le L_1 + L_2$) and define:
   $$\tilde{U}_r = \frac{1}{\sqrt{N_r}} \sum_{i \in \mathcal{I}_r} \left( U_{i, t_i^* + r} - \frac{1}{2} \right).$$
5. **Time-series standard deviation** (Corrado, 1989, Eq. 2; Corrado & Zivney, 1992, Eq. 5):
   $$S(U) = \sqrt{\frac{1}{T_{\text{rel}}} \sum_{r \in \mathcal{T}_{\text{rel}}} \tilde{U}_r^2}.$$
   The divisor is $T_{\text{rel}}$ (not $T_{\text{rel}} - 1$) because the time-series mean of $(U_{i,t} - 0.5)$ is identically zero by construction.
6. **Single-day and multi-day test statistics** (Corrado, 1989, Eq. 3; Cowan, 1992; Campbell & Wasley, 1993, Eq. 9):
   $$Z_{\text{Corrado},\tau} = \frac{\tilde{U}_\tau}{S(U)}, \qquad Z_{\text{Corrado}}(\tau_1, \tau_2) = \frac{1}{\sqrt{L_2^*}} \sum_{\tau \in [\tau_1, \tau_2], \, N_\tau \ge 1} \frac{\tilde{U}_\tau}{S(U)} = \frac{\sum_{\tau} \tilde{U}_\tau}{\sqrt{L_2^*}\, S(U)},$$
   where $L_2^*$ is the number of event-window relative days with $N_\tau \ge 1$.

**Algebraic equivalence with Corrado (1989):** When $T_i = T$ and $N_r = N$ for all $i, r$, $(T + 1)$ and $\sqrt{N}$ factor out of both numerator and $S(U)$ and cancel identically:
$$Z_{\text{Corrado},\tau} \equiv \frac{\frac{1}{N} \sum_{i=1}^N \left(K_{i,\tau} - \frac{T+1}{2}\right)}{\sqrt{\frac{1}{T} \sum_{r=1}^T \left[\frac{1}{N} \sum_{i=1}^N \left(K_{i,r} - \frac{T+1}{2}\right)\right]^2}}.$$
Evaluated against $\mathcal{N}(0, 1)$.

### 7.2 Cowan (1992) Generalized Sign Test ($Z_{\text{GSign}}$)

Standard binomial sign tests assume $\mathbb{P}(AR > 0) = 0.5$, which fails for skewed daily stock returns. Cowan (1992, Eq. 1–2) estimates the null probability of a positive abnormal return directly from the estimation window:
$$\hat{p}_i = \frac{1}{M_i} \sum_{t \in \mathcal{E}_i} \mathbb{I}(\hat{e}_{i,t} > 0), \qquad \hat{p} = \frac{1}{N} \sum_{i=1}^N \hat{p}_i.$$
(For uniform $M_i = M$, $\hat{p} = \frac{1}{NM} \sum_{i=1}^N \sum_{t \in \mathcal{E}_i} \mathbb{I}(\hat{e}_{i,t} > 0)$.)

Let $w = \sum_{i=1}^N \mathbb{I}(CAR_i > 0)$ for the cumulative event window (or $w_\tau = \sum_{i \in \mathcal{I}_\tau} \mathbb{I}(AR_{i,\tau} > 0)$ for single day $\tau$). The **Generalized Sign $Z$-statistic** is:
$$Z_{\text{GSign}} = \frac{w - N\hat{p}}{\sqrt{N \hat{p}(1 - \hat{p})}},$$
evaluated against $\mathcal{N}(0, 1)$, provided $\hat{p} \in (0, 1)$. An exact finite-sample two-sided binomial $p$-value (computed via the regularized incomplete beta function) is also supported:
$$\mathbb{P}(W \le k \mid N, \hat{p}) = I_{1 - \hat{p}}(N - k, k + 1).$$

---

## 8. Special Functions and IEEE-754 Numerical Stability

All probability distributions and numerical kernels are implemented in pure Rust `std` (`f64`) with zero external crates:

1. **Complementary Error Function $\operatorname{erfc}(x)$ & Standard Normal CDF $\Phi(z)$:**
   Implemented via Cody's (1969) Chebyshev rational approximations across three regions ($|x| \le 0.46875$, $0.46875 < |x| \le 4.0$, $|x| > 4.0$), achieving $< 10^{-15}$ relative accuracy across the entire `f64` domain:
   $$\Phi(z) = \frac{1}{2} \operatorname{erfc}\!\left(-\frac{z}{\sqrt{2}}\right), \qquad p_{\text{norm}}(z) = \operatorname{erfc}\!\left(\frac{|z|}{\sqrt{2}}\right).$$
2. **Log-Gamma $\ln \Gamma(x)$:**
   Lanczos approximation ($g = 7$, $n = 9$ coefficients) with reflection formula $\Gamma(1 - x)\Gamma(x) = \pi / \sin(\pi x)$ for $x < 0.5$, accurate to $< 2 \times 10^{-15}$.
3. **Regularized Incomplete Beta Function $I_x(a, b)$:**
   Uses the symmetry identity $I_x(a, b) = 1 - I_{1-x}(b, a)$ when $x > \frac{a+1}{a+b+2}$ and evaluates the continued fraction via the modified Lentz algorithm (stopping tolerance $10^{-15}$, floor $\text{FPMIN} = 10^{-300}$). Powers exact two-sided Student-$t$ $p$-values:
   $$p_t(t, \nu) = I_{\frac{\nu}{\nu + t^2}}\!\left(\frac{\nu}{2}, \frac{1}{2}\right), \qquad \nu > 0.$$
4. **Compensated Summation and Variance:**
   - Neumaier (1974) compensated summation for long dot products, sums of squares, and log-return accumulation.
   - Welford (1962) / two-pass compensated algorithms for sample means, variances, and third central moments (preventing catastrophic cancellation in $\sum x_i^2 - N\bar{x}^2$ and $\hat{\gamma}$).
5. **Deterministic PRNG:**
   `SplitMix64` seeder initializing `Xoshiro256PlusPlus` (Blackman & Vigna, 2021) for bootstrap resampling and synthetic scale/parity generators; bit-for-bit reproducible across platforms.

---

## 9. Edge Cases, Invariants, and Error Semantics

Every library routine returns `Result<T, EventstudyError>` with zero `unwrap()` or `expect()`.

| Condition | Mathematical Impact | Handling (`EventstudyError` / Behavior) |
|---|---|---|
| $M_i < \max(K + 1, M_{\min})$ | Under-determined OLS or insufficient estimation window | `EventstudyError::InsufficientObservations` |
| $M_i \le K + 2$ in Patell / DOF-rescaled BMP | Student-$t(\nu_i)$ variance $\frac{\nu_i}{\nu_i - 2}$ infinite/negative | `EventstudyError::InsufficientDegreesOfFreedom` |
| Collinear / rank-deficient $\mathbf{X}_i$ ($|R_{KK}| \le \epsilon_{\text{tol}}|R_{11}|$) | $(\mathbf{X}_i^\top \mathbf{X}_i)^{-1}$ singular | `EventstudyError::SingularDesignMatrix` |
| $\hat{\sigma}_{\varepsilon_i}^2 = 0$ (zero residual variance) | Division by zero in $SAR$, $SCAR$ | `EventstudyError::DegenerateVariance` |
| $W_i = 0$ (no valid returns in event window) | Undefined $CAR_i$ / $BHAR_i$ | `EventstudyError::EmptyEventWindow` |
| $\tau_{\text{est,end}} \ge \tau_1$ | Estimation/event window overlap violates out-of-sample independence | `EventstudyError::InvalidWindowSpec` |
| $N < 2$ in cross-sectional variance / BMP / KP / BHAR $t_{\text{sa}}$ | $N - 1 = 0$ denominator | `EventstudyError::InsufficientEvents` |
| $1 + (N - 1)\bar{r} \le 0$ or $1 - \bar{r} \le 0$ in KP (2010) | Negative radicand in $\sqrt{\frac{1-\bar{r}}{1+(N-1)\bar{r}}}$ | `EventstudyError::InvalidVariance` |
| $S(U) = 0$ in Corrado rank test | All daily mean ranks identically $0.5$ | `EventstudyError::DegenerateVariance` |
| $\hat{p} \in \{0, 1\}$ in Cowan generalized sign test | Zero binomial variance $N\hat{p}(1-\hat{p}) = 0$ | `EventstudyError::DegenerateVariance` |
| $R_{i,t} \le -1.0$ in BHAR compounding | $\ln(1 + R_{i,t})$ undefined (bank equity wipeout) | Exact fallback to direct multiplication ($G = 0.0$ if $R = -1$) |
| Non-finite input (`NaN` / `±inf`) | Corrupts matrix factorization or sums | Filtered as missing where permitted, or `EventstudyError::NonFiniteInput` |
| $T_p \le K$ in Calendar-Time Portfolio Alpha | Under-determined portfolio factor regression | `EventstudyError::InsufficientObservations` |

---

## 10. Algorithmic Complexity and Multi-Core Parallelism

Let $N$ be events, $T_{\text{cal}}$ trading days, $L_1$ estimation length, $L_2$ event length, $K \le 7$ parameters, $G$ distinct calendar-mask cohorts, and $P$ CPU threads (`std::thread::available_parallelism()`).

| Stage | Time Complexity | Memory Complexity | Parallelization (`std::thread::scope`) |
|---|---|---|---|
| Per-event QR OLS + AR/CAR/SAR/SCAR | $O(N L_1 K^2 + N L_2 K)$ | $O(N (L_1 + L_2))$ | Static disjoint slices of $N$ events across $P$ threads |
| BHAR + Skewness-Adjusted $t$ | $O(N L_2 + B n_b)$ | $O(N + B)$ | Parallel over $N$ events; parallel over $B$ deterministic per-thread seeds |
| Patell / BMP / CS $t$ / CDA / Cowan | $O(N L_2)$ | $O(N + L_2)$ | Single linear pass (vectorized / negligible) |
| Corrado Rank Test | $O(N (L_1 + L_2) \log(L_1 + L_2))$ | $O(N (L_1 + L_2))$ | Parallel per-event sorting/mid-ranking over $P$ threads |
| Kolari-Pynnonen Exact $\bar{r}$ (Cohort-Sum) | $O\!\left(\sum_{g \le h} (|C_g| + |C_h|) m_{gh}\right)$ | $O(N L_1)$ | Parallel across cohort pairs $(g, h)$ with lock-free thread-local accumulation |
| Kolari-Pynnonen Explicit Dense $\hat{\mathbf{R}}$ | $O(N^2 \bar{m})$ | $O(N^2)$ | Tiled upper-triangular blocks across $P$ threads |
| Calendar-Time Portfolio Alpha + NW HAC | $O(N L_2 + T_p K^2 + T_p L K^2)$ | $O(T_{\text{cal}} + T_p K)$ | Single-threaded ($T_p \le 2{,}500$, $< 1$ ms) |

**Reference scale ($N = 10{,}000$, $T_{\text{cal}} = 2{,}500$, $L_1 = 250$, $L_2 = 11$, $K = 6$, FF5):**
- Stored estimation residuals across all 10,000 events occupy $10{,}000 \times 250 \times 8 \text{ bytes} = 20\text{ MB}$ (versus $800\text{ MB}$ for an uncompacted dense $10{,}000 \times 10{,}000$ correlation matrix).
- Per-event QR OLS performs $\approx 2 \times 250 \times 36 = 18{,}000$ FLOPs/event ($1.8 \times 10^8$ FLOPs total across 10,000 events), finishing in tens of milliseconds across multi-core `std::thread::scope`.

---

## 11. Academic References

1. Barber, B. M., & Lyon, J. D. (1997). Detecting long-run abnormal stock returns: The empirical power and specification of test statistics. *Journal of Financial Economics*, 43(3), 341–372.
2. Blackman, D., & Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4), 1–32.
3. Boehmer, E., Musumeci, J., & Poulsen, A. B. (1991). Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2), 253–272.
4. Brown, S. J., & Warner, J. B. (1980). Measuring security price performance. *Journal of Financial Economics*, 8(3), 205–258.
5. Brown, S. J., & Warner, J. B. (1985). Using daily stock returns: The case of event studies. *Journal of Financial Economics*, 14(1), 3–31.
6. Campbell, C. J., & Wasley, C. E. (1993). Measuring security price performance using daily NASDAQ returns. *Journal of Financial Economics*, 33(1), 73–92.
7. Carhart, M. M. (1997). On persistence in mutual fund performance. *The Journal of Finance*, 52(1), 57–82.
8. Cody, W. J. (1969). Rational Chebyshev approximations for the error function. *Mathematics of Computation*, 23(107), 631–637.
9. Corrado, C. J. (1989). A nonparametric test for abnormal security-price performance in event studies. *Journal of Financial Economics*, 23(2), 385–395.
10. Corrado, C. J., & Zivney, T. L. (1992). The specification and power of the sign test in event study hypothesis tests using daily stock returns. *Journal of Financial and Quantitative Analysis*, 27(3), 465–478.
11. Cowan, A. R. (1992). Nonparametric event study tests. *Review of Quantitative Finance and Accounting*, 2(4), 343–358.
12. Fama, E. F. (1998). Market efficiency, long-term returns, and behavioral finance. *Journal of Financial Economics*, 49(3), 283–306.
13. Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3–56.
14. Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.
15. Fama, E. F., & French, K. R. (2018). Choosing factors. *Journal of Financial Economics*, 128(2), 234–252.
16. Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins University Press.
17. Johnson, N. J. (1978). Modified $t$ tests and confidence intervals for asymmetrical populations. *Journal of the American Statistical Association*, 73(363), 536–544.
18. Kolari, J. W., & Pynnonen, S. (2010). Event study testing with cross-sectional correlation of abnormal returns. *The Review of Financial Studies*, 23(11), 3996–4025.
19. Kolari, J. W., & Pynnonen, S. (2011). Nonparametric rank tests for event studies. *Journal of Empirical Finance*, 18(5), 953–971.
20. Lyon, J. D., Barber, B. M., & Tsai, C. L. (1999). Improved methods for tests of long-run abnormal stock returns. *The Journal of Finance*, 54(1), 165–201.
21. MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13–39.
22. Mikkelson, W. H., & Partch, M. M. (1988). Withdrawn security offerings. *Journal of Financial and Quantitative Analysis*, 23(2), 119–133.
23. Mitchell, M. L., & Stafford, E. (2000). Managerial decisions and long-term stock price performance. *The Journal of Business*, 73(3), 287–329.
24. Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
25. Newey, W. K., & West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *The Review of Economic Studies*, 61(4), 631–653.
26. Patell, J. M. (1976). Corporate forecasts of earnings per share and stock price behavior: Empirical tests. *Journal of Accounting Research*, 14(2), 246–276.
27. Salinger, M. (1992). Standard errors in event studies. *Journal of Financial and Quantitative Analysis*, 27(1), 39–53.
