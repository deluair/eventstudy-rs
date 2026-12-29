# Real Empirical Public-Data Replication & Diagnostics (`eventstudy-rs`)

Generated programmatically by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) using the compiled pure-Rust `eventstudy 0.1.0` binary on **2026-12-29 17:13:51Z**. Every return, factor, crisis date, volatility spike, and bank balance-sheet observation is loaded directly from verified federal, central-bank, exchange, and academic public CSV datasets in `$REAL_DATA_DIR` — **zero synthetic or fabricated data**.

---

## 1. Primary Agency Data Provenance

All source files reside in the local fleet staging directory (`$REAL_DATA_DIR`) and are never committed to git (`benchmarks/data/` remains gitignored). Row counts below exclude the CSV header and are verified directly from disk during script execution.

| Staging CSV | Primary Agency / Source | Dataset Vintage & Title | Verified Rows | Size (KB) | Observed Coverage | Empirical Role |
|---|---|---|---:|---:|---|---|
| `ust_yield_curve_real.csv` | U.S. Department of the Treasury | Daily Treasury Par Yield Curve Rates | `15,000` | `281.1` | 2022-06-10 to 2026-12-14 (1,126 dates, 14 tenors) | Study 1: 10 par-bond return series (3M-30Y) & 1M risk-free rate |
| `cboe_vix_real.csv` | Cboe Global Markets | Historical Volatility Index Series (VIX, VIX9D, VVIX) | `15,000` | `504.5` | VIX 2003-12-11 to 2026-12-14 (5,823 VIX closes) | Study 1: Real daily VIX >= +15% volatility shock event schedule |
| `acm_term_premia_real.csv` | Federal Reserve Bank of New York | Adrian-Crump-Moench (ACM) Treasury Term Premia | `15,000` | `1,121.5` | Daily 10Y 1998-06-05 to 2026-12-24 (7,140); Monthly 1Y-10Y 1961-06-30 to 2026-11-30 (786 mos) | Studies 1-3: Daily 10Y benchmark, monthly 2Y-10Y bond returns, 1Y risk-free rate |
| `crises_events_real.csv` | FinObservatory Multi-Database Compilation (Reinhart-Rogoff, IMF Laeven-Valencia, GMD, ESRB, JST) | Systemic Banking, Currency & Sovereign Debt Crises Panel | `6,622` | `233.8` | 1800-2025 across 184 countries (rr=4,043, gmd=1,291, lv=914, esrb=286, jst=88) | Study 2: Multi-country systemic banking crisis onset waves |
| `wb_energy_commodities_real.csv` | World Bank (Prospects Group) | World Bank Commodity Price Data ('Pink Sheet', Nominal Monthly) | `15,000` | `820.9` | 1960-01-01 to 2026-07-01 (20 commodities; 17 complete 1960-2026) | Study 2: Real monthly commodity return cross-section |
| `shiller_ie_real.csv` | Robert J. Shiller (Yale Department of Economics) | Irrational Exuberance U.S. Stock Markets Dataset (ie_data) | `1,867` | `591.0` | 1871-01-01 to 2026-07-01 (1,867 monthly obs) | Studies 2-3: Real S&P 500 nominal total return market benchmark |
| `fdic_call_reports_real.csv` | Federal Deposit Insurance Corporation (FDIC / FFIEC) | Quarterly Call Reports (FFIEC 031/041) | `20,000` | `2,314.1` | 2006-06-30 to 2026-03-31 (80 quarters, 500 unique FDIC-insured banks) | Study 3: Real U.S. bank quarterly book-equity growth cross-section |

---

## 2. Study 1 — Daily U.S. Treasury Yield Curve Response to Cboe VIX Volatility Shocks (2022–2026)

### Empirical Design & Exact Return Construction
- **Calendar & Panel:** `1,122` common daily trading returns (`2022-06-14` to `2026-12-14`) across `10` U.S. Treasury maturities (`3M`, `6M`, `1Y`, `2Y`, `3Y`, `5Y`, `7Y`, `10Y`, `20Y`, `30Y`) from U.S. Treasury Daily Par Yield Curve Rates (`ust_yield_curve_real.csv`).
- **Exact Par-Bond Total Return:** For bills ($T < 1$ yr), $R_{m,t} = y_{m,t-1}/252 + (1 + y_{m,t-1}T)/(1 + y_{m,t}T) - 1$. For semi-annual par notes/bonds ($T \ge 1$ yr) with par coupon $c = y_{m,t-1}$, exact closed-form price change $P(T, c, y_{m,t}) = (c/y_{m,t})(1 - (1+y_{m,t}/2)^{-2T}) + (1+y_{m,t}/2)^{-2T}$ plus daily carry $y_{m,t-1}/252$ (retaining full convexity rather than a first-order duration approximation).
- **Factors:** Daily risk-free rate $R_{f,t} = y_{1\text{M}, t-1} / 252$ (`1M` Treasury bill); single-factor duration benchmark in `mm_excess` is the NY Fed ACM 10-year daily zero-coupon Treasury holding-period return $\exp(-10\Delta y^{\text{ACM}}_{10,t} + y^{\text{ACM}}_{10,t-1}/252) - 1$ (`acm_term_premia_real.csv`).
- **Event Trigger:** All non-overlapping Cboe VIX single-day surges $\Delta \text{VIX}_t / \text{VIX}_{t-1} \ge +15\%$ spaced at least 15 trading days apart (keeping the peak jump in any cluster) with a full estimation/event buffer: **`21` real volatility-shock dates $\times$ `10` maturities = `210` security-events**. Estimation window `[-120, -11]` (`min_observations = 80`; `[-120, -20]` for the pre-event placebo).

### Largest Observed Cboe VIX Spike Events in Sample (Top 8 of 21)

| Event Date | Prior VIX Close | Event VIX Close | Daily % Jump | Daily Point Change |
|---|---:|---:|---:|---:|
| `2024-12-18` | `15.87` | `27.62` | `+74.04%` | `+11.75` |
| `2026-11-05` | `16.61` | `28.18` | `+69.66%` | `+11.57` |
| `2024-08-05` | `23.39` | `38.57` | `+64.90%` | `+15.18` |
| `2025-04-04` | `30.02` | `45.31` | `+50.93%` | `+15.29` |
| `2026-06-05` | `15.40` | `21.51` | `+39.68%` | `+6.11` |
| `2024-09-03` | `15.00` | `20.72` | `+38.13%` | `+5.72` |
| `2025-10-10` | `16.43` | `21.66` | `+31.83%` | `+5.23` |
| `2026-01-20` | `15.86` | `20.09` | `+26.67%` | `+4.23` |

### Table 1A — Main Event-Study Estimates & Kolari–Pynnönen (2010) Clustering Diagnostics

| Specification | $N$ | CAAR (bp) | Patell $Z$ | BMP $t$ | $\bar{r}$ | KP VIF | KP-Patell $Z$ ($p$) | KP-BMP $t$ ($p$) | Corrado $Z$ | GSign $Z$ | CTPA $\hat{\alpha}$ (bp/d, $p$) | Compute (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CMR [0, 0] (Event Day) | `210` | `+7.61` | `+5.323***` | `+3.455***` | `0.1748` | `37.52` | `+0.869` (`0.3848`) | `+0.512` (`0.6089`) | `+1.770*` | `+3.457***` | `+8.72` (`0.2087`) | `2.50` |
| CMR [0, +1] (2-Day) | `210` | `+1.35` | `+2.854***` | `+1.977**` | `0.1748` | `37.52` | `+0.466` (`0.6413`) | `+0.293` (`0.7696`) | `+0.779` | `+0.558` | `+1.78` (`0.7531`) | `2.22` |
| CMR [-1, +1] (3-Day) | `210` | `-0.54` | `+2.485**` | `+1.900*` | `0.1748` | `37.52` | `+0.406` (`0.6850`) | `+0.282` (`0.7784`) | `+0.175` | `+0.144` | `+0.93` (`0.8178`) | `2.20` |
| CMR [-5, +5] (11-Day) | `210` | `-9.86` | `-1.379` | `-1.141` | `0.1748` | `37.52` | `-0.225` (`0.8219`) | `-0.169` (`0.8658`) | `-0.882` | `+0.144` | `+0.21` (`0.9248`) | `2.38` |
| CMR [-15, -6] (Pre-Event Placebo) | `210` | `-4.17` | `+0.298` | `+0.329` | `0.1560` | `33.61` | `+0.051` (`0.9590`) | `+0.052` (`0.9584`) | `+0.036` | `-0.328` | -- | `4.01` |
| MM_EXCESS [0, 0] (Curve Twist) | `210` | `+2.42` | `+6.381***` | `+4.635***` | `0.0888` | `19.56` | `+1.443` (`0.1490`) | `+1.001` (`0.3182`) | `+2.633***` | `+3.552***` | `+2.45` (`0.2155`) | `2.38` |
| MM_EXCESS [-1, +1] (Curve Twist) | `210` | `+1.43` | `+5.252***` | `+4.700***` | `0.0888` | `19.56` | `+1.188` (`0.2350`) | `+1.014` (`0.3116`) | `+1.859*` | `+5.208***` | `+0.37` (`0.6767`) | `2.28` |
| MM_EXCESS [-5, +5] (Curve Twist) | `210` | `-0.26` | `+0.793` | `+0.905` | `0.0888` | `19.56` | `+0.179` (`0.8578`) | `+0.195` (`0.8452`) | `+0.293` | `+0.930` | `-0.19` (`0.6183`) | `2.44` |

### Table 1B — Maturity-Bucket Heterogeneity (Constant Mean Return)

| Maturity Bucket | Window | $N$ | CAAR (bp) | BHAR (bp) | Patell $Z$ | BMP $t$ | $\bar{r}$ | KP-BMP $t$ ($p$) | Corrado $Z$ | GSign $Z$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Short/Belly (3M-5Y) | `[0, 0]` | `126` | `+4.50` | `+4.50` | `+5.146***` | `+3.247***` | `0.1722` | `+0.622` (`0.5348`) | `+2.101**` | `+3.457***` |
| Short/Belly (3M-5Y) | `[-1, +1]` | `126` | `+5.25` | `+5.24` | `+3.518***` | `+2.596**` | `0.1722` | `+0.498` (`0.6196`) | `+0.494` | `+0.962` |
| Long-End (7Y-30Y) | `[0, 0]` | `84` | `+12.27` | `+12.27` | `+2.115**` | `+1.438` | `0.2366` | `+0.277` (`0.7828`) | `+1.063` | `+1.232` |
| Long-End (7Y-30Y) | `[-1, +1]` | `84` | `-9.24` | `-9.46` | `-0.380` | `-0.314` | `0.2366` | `-0.060` (`0.9520`) | `-0.268` | `-0.950` |

### Table 1C — Daily Event-Time Profile (`CMR [-5, +5]`, $N = 210$)

| Relative Day $\tau$ | AAR (bp) | Cumulative AAR (bp) | Cross-Sec. SD (bp) | Patell $Z$ | BMP $t$ | KP-BMP $t$ | Corrado $Z$ | GSign $Z$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `-5` | `-1.02` | `-1.02` | `39.85` | `+0.157` | `+0.145` | `+0.022` | `-0.015` | `+0.144` |
| `-4` | `-3.49` | `-4.51` | `43.49` | `-1.966` | `-1.873` | `-0.278` | `-0.466` | `-1.098` |
| `-3` | `+9.09` | `+4.58` | `35.19` | `+2.524` | `+3.533` | `+0.524` | `+1.149` | `+2.767` |
| `-2` | `-5.48` | `-0.90` | `42.75` | `-3.836` | `-3.615` | `-0.536` | `-1.727` | `-4.824` |
| `-1` | `-1.89` | `-2.80` | `50.50` | `+0.288` | `+0.174` | `+0.026` | `-0.790` | `-2.892` |
| `+0` | `+7.61` | `+4.81` | `58.17` | `+5.323` | `+3.455` | `+0.512` | `+1.800` | `+3.457` |
| `+1` | `-6.26` | `-1.45` | `64.25` | `-1.269` | `-1.009` | `-0.150` | `-0.614` | `-1.926` |
| `+2` | `-1.76` | `-3.20` | `49.88` | `-0.441` | `-0.304` | `-0.045` | `-1.117` | `-2.478` |
| `+3` | `-7.22` | `-10.43` | `38.57` | `-4.621` | `-3.708` | `-0.550` | `-0.986` | `-2.064` |
| `+4` | `-3.48` | `-13.91` | `42.92` | `-1.016` | `-0.843` | `-0.125` | `-0.756` | `-1.650` |
| `+5` | `+4.04` | `-9.86` | `27.30` | `+0.083` | `+0.092` | `+0.014` | `+0.600` | `+1.386` |

### Economic & Econometric Interpretation (Study 1)
1. **Textbook Kolari–Pynnönen (2010) Correction on Real Fixed-Income Data:** On VIX-spike day `[0, 0]`, U.S. Treasuries experience an average flight-to-safety rally of **`+7.61` bps** (`+4.50` bps across Short/Belly `3M–5Y`, `+12.27` bps across Long-End `7Y–30Y`). Naive independence-based tests strongly reject the null (`Patell Z = +5.323`, `BMP t = +3.455`). However, because all 10 maturities share identical VIX-spike event dates and co-move along the yield curve, exact estimation-window pairwise residual correlation is **`r_bar = 0.1748`**, producing a Patell variance inflation factor of **`37.52x`**. After exact Kolari–Pynnönen adjustment, `KP-Patell Z = +0.869` (`p = 0.3848`) and `KP-BMP t = +0.512` (`p = 0.6089`). Ignoring cross-sectional residual correlation on calendar-clustered panels produces severe false-positive inference.
2. **Clean Pre-Event Placebo:** Over `[-15, -6]`, abnormal Treasury returns are statistically indistinguishable from zero across every parametric and non-parametric test (`CAAR = -4.17` bps, `Patell Z = +0.298`, `KP-BMP t = +0.052`, `p = 0.9584`).
3. **Curve Twist Beyond Duration Level (`mm_excess`):** Controlling for the NY Fed ACM 10-year zero-coupon level factor cuts pairwise residual correlation nearly in half (`r_bar = 0.0888` vs. `0.1748`), isolating a positive front/belly flight-to-safety curve twist on `[0, 0]` (`CAAR = +2.42` bps, `Corrado Z = +2.633`, `GSign Z = +3.552`). Over `[-1, +1]`, Short/Belly holds positive (`+5.25` bps) while Long-End reverses (`-9.24` bps), reflecting post-2022 episodes (such as hawkish FOMC and tariff shocks) in which equity volatility coincided with long-end Treasury steepening.

---

## 3. Study 2 — Long-Horizon Global Systemic Banking Crisis Waves (1961–2026)

### Empirical Design & Provenance Linkage
- **Crisis Event Calendar (`crises_events_real.csv`):** Filtered to `crisis_type == 'banking'` with multi-database confirmation (`agreeing_sources >= 2`), retaining country-specific onset years (year $y$ in crisis, $y-1$ not in crisis). Selecting major synchronized global waves ($\ge 7$ countries simultaneously entering a banking crisis, minimum 3-year separation keeping the peak wave year) yields **`6` canonical systemic banking crisis waves**:

| Wave Year | Countries Entering Banking Crisis (`agreeing_sources >= 2`) | Sample ISO3 Codes |
|---:|---:|---|
| `1983` | `10` | `COD, GNQ, ISR, MAR, NER, PER, PHL, TCD, THA, TWN` |
| `1987` | `9` | `BGD, CMR, CRI, DNK, MLI, MOZ, NOR, NZL, TZA` |
| `1991` | `12` | `COD, DJI, FIN, GBR, GEO, HUN, LBR, NGA, POL, SWE...` |
| `1995` | `15` | `ARG, AZE, BLR, CAF, CMR, GNB, KGZ, LTU, LVA, PRY...` |
| `1998` | `7` | `CHN, COL, ECU, HRV, RUS, SVK, UKR` |
| `2008` | `21` | `AUT, BEL, CHE, DNK, ESP, FRA, GRC, HUN, ISL, ITA...` |

- **Asset Cross-Sections (`778` monthly return periods, `1961-07-01` to `2026-04-01`):**
  1. **World Bank Pink Sheet Commodities (`wb_energy_commodities_real.csv`):** All `17` commodities with unbroken monthly prices over 1961–2026 (`Sorghum; Soybean meal; Soybean oil; Soybeans; Sugar, EU; Sugar, US; Sugar, world; TSP; Tea, Colombo; Tea, Kolkata; Tea, Mombasa; Tea, avg 3 auctions; Tin; Tobacco, US import u.v.; Urea; Wheat, US HRW; Zinc`), monthly simple returns $R_{i,t} = P_{i,t}/P_{i,t-1} - 1$.
  2. **NY Fed ACM Zero-Coupon Treasuries (`acm_term_premia_real.csv`):** 9 monthly Treasury maturities (`2Y`–`10Y`), monthly holding-period returns $\exp(-n\Delta y_{n,t} + y_{n,t-1}/12) - 1$.
- **Market Model Benchmark (`mm_excess`):** Monthly S&P 500 nominal total return from Robert J. Shiller's *Irrational Exuberance* (`shiller_ie_real.csv`, $(P_t + D_t/12)/P_{t-1} - 1$) and monthly risk-free rate from NY Fed ACM 1-Year fitted Treasury yield $(1 + y_{1\text{Y}, t-1})^{1/12} - 1$. Estimation window `[-60, -7]` months (`min_observations = 36`); crisis horizon `[0, +11]` (full onset calendar year) vs. pre-crisis placebo `[-24, -13]`.
- **Methodological Caveat:** `crises_events_real.csv` is recorded at annual (`year`) resolution rather than exact announcement day; anchoring each wave to January (`YYYY-01-01`) over `[0, +11]` evaluates the complete onset year transparently without imposing discretionary month picks.

### Table 2 — Global Systemic Banking Crisis Waves: Commodities vs. U.S. Treasuries (`mm_excess`)

| Asset Class | Horizon | $N$ | CAAR (%) | Mean BHAR (%) | BHAR $t_{\text{sa}}$ (Boot $p$) | Patell $Z$ | BMP $t$ | $\bar{r}$ | KP-BMP $t$ ($p$) | CTPA $\hat{\alpha}$ (%/mo, NW $t$, $p$) | Compute (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| World Bank Pink Sheet Commodities (17 series) | Crisis Year [0, +11] (12m) | `102` | `-3.95%` | `-5.15%` | `-1.686` (`0.1204`) | `-1.339` | `-1.117` | `0.0530` | `-0.432` (`0.6670`) | `-0.495%` (`-0.82`, `0.4126`) | `2.16` |
| World Bank Pink Sheet Commodities (17 series) | Pre-Crisis Placebo [-24, -13] (12m) | `102` | `-5.55%` | `-5.99%` | `-1.751` (`0.1074`) | `-1.267` | `-0.980` | `0.0203` | `-0.556` (`0.5795`) | -- | `1.83` |
| NY Fed ACM Zero-Coupon Treasuries (2Y-10Y) | Crisis Year [0, +11] (12m) | `54` | `+3.49%` | `+3.77%` | `+2.520` (`0.0690`) | `+4.104***` | `+4.398***` | `0.3585` | `+0.788` (`0.4344`) | `+0.459%` (`+1.85`, `0.0689`) | `2.08` |
| NY Fed ACM Zero-Coupon Treasuries (2Y-10Y) | Pre-Crisis Placebo [-24, -13] (12m) | `54` | `-0.45%` | `-0.67%` | `-0.718` (`0.5022`) | `-1.027` | `-1.750*` | `0.1987` | `-0.461` (`0.6464`) | -- | `2.11` |

### Economic & Econometric Interpretation (Study 2)
1. **Divergent Cross-Asset Crisis Dynamics:** Across the 6 multi-country banking crisis onset waves (1983, 1987, 1991, 1995, 1998, 2008), global commodities experience negative abnormal returns during both the onset year (**`CAAR = -3.95%`**, **`BHAR = -5.15%`**, CTPA **`-0.495%/mo`**, `KP-BMP t = -0.432`) and the pre-crisis placebo (`CAAR = -5.55%`, `KP-BMP t = -0.556`), indicating no statistically distinct crisis-year break for agricultural/industrial commodities. By contrast, U.S. Treasuries show a flat pre-crisis placebo (`CAAR = -0.45%`, `KP-BMP t = -0.461`) followed by positive crisis-year safe-haven abnormal returns (**`CAAR = +3.49%`**, **`BHAR = +3.77%`**, skewness-adjusted $t_{\text{sa}} = +2.520$, 2,000-rep bootstrap $p = 0.0690$; Calendar-Time Portfolio Alpha **`+0.459%/mo`** with Newey–West HAC $t = +1.848$, $p = 0.0689$ across $T = 72$ active crisis months).
2. **Long-Horizon Cross-Sectional Correlation & Calendar-Time Reconciliation:** In the Treasury crisis sample, naive `BMP t = +4.398` overstates significance because maturity residuals correlate strongly (`r_bar = 0.3585`), pulling `KP-BMP t` to `+0.788`. Aggregating active bonds into a single Calendar-Time Portfolio with Newey–West HAC standard errors naturally absorbs cross-sectional correlation and yields borderline 10% significance (`t = +1.848`, `p = 0.0689`).

---

## 4. Study 3 — U.S. Bank Book-Equity Stress in FDIC Quarterly Call Reports (2006–2026)

### Empirical Design
- **Bank Panel (`fdic_call_reports_real.csv`):** `500` unique FDIC-insured U.S. institutions over `79` quarterly growth periods (`2006-09-30` to `2026-03-31`). Restricting to banks with at least 40 valid positive equity/asset quarters yields **`228` institutions**.
- **Outcome Variable & Filter:** Quarterly book-equity growth rate $g_{i,q} = E_{i,q}/E_{i,q-1} - 1$ (excluding extreme M&A / recapitalization jumps outside $[-95\%, +200\%]$). Note that Call Report equity is regulatory/accounting book equity (which captures retained earnings and AFS/AOCI mark-to-market shifts), not traded common stock price returns.
- **Episodes & Windows:** Three macro-banking regimes evaluated over `[0, +2]` quarters (3-quarter cumulative impact) relative to estimation window `[-24, -2]` quarters (`min_observations = 16`): **COVID-19 Shock (`2020Q1`)**, **Fed Tightening / AOCI Unrealized-Loss Shock (`2022Q2`)**, and **SVB / Regional Bank Stress (`2023Q1`)**, under both Constant Mean Return (`cmr`) and Market Model Excess (`mm_excess` vs. quarterly Shiller S&P 500 total return and NY Fed ACM 1Y rate).

### Table 3 — FDIC Bank Book-Equity Abnormal Growth Around Systemic Stress Quarters (`[0, +2]` Quarters)

| Banking Stress Episode | Model | $N$ Banks | Raw Median $q=0$ Growth | CAAR (%) | Mean BHAR (%) | Patell $Z$ | BMP $t$ | $\bar{r}$ | KP-BMP $t$ ($p$) | Corrado $Z$ | GSign $Z$ | Compute (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COVID-19 Shock (2020Q1) | `cmr` | `178` | `+1.57%` | `+0.26%` | `+0.52%` | `+3.990***` | `+1.411` | `0.0344` | `+0.521` (`0.6032`) | `+0.446` | `+1.290` | `2.77` |
| COVID-19 Shock (2020Q1) | `mm_excess` | `178` | `+1.57%` | `+0.61%` | `+1.71%` | `+5.360***` | `+1.806*` | `0.0296` | `+0.712` (`0.4774`) | `+0.725` | `+1.106` | `2.84` |
| Fed Rapid Tightening / AOCI Hit (2022Q2) | `cmr` | `149` | `+0.34%` | `-3.52%` | `-4.12%` | `-2.459**` | `-0.631` | `0.0360` | `-0.246` (`0.8059`) | `-1.046` | `-2.209**` | `2.64` |
| Fed Rapid Tightening / AOCI Hit (2022Q2) | `mm_excess` | `149` | `+0.34%` | `-5.21%` | `-6.17%` | `-2.824***` | `-0.579` | `0.0381` | `-0.220` (`0.8258`) | `-1.882*` | `-3.241***` | `2.90` |
| SVB / Regional Bank Stress (2023Q1) | `cmr` | `141` | `+3.06%` | `-2.99%` | `-3.26%` | `-1.841*` | `-1.622` | `0.0855` | `-0.431` (`0.6674`) | `-0.541` | `-1.710*` | `2.85` |
| SVB / Regional Bank Stress (2023Q1) | `mm_excess` | `141` | `+3.06%` | `-5.73%` | `-6.17%` | `-6.493***` | `-5.469***` | `0.0779` | `-1.522` (`0.1304`) | `-1.929*` | `-4.292***` | `3.04` |

### Economic & Econometric Interpretation (Study 3)
1. **2020Q1 COVID-19 Buffer vs. 2022–2023 Rate/SVB Squeeze:** During COVID-19 (`2020Q1–2020Q3`), aggressive federal liquidity backstops and PPP inflows kept FDIC bank book-equity abnormal growth slightly positive (`mm_excess CAAR = +0.61%`, `KP-BMP t = +0.712`). By contrast, Fed rapid tightening / AOCI valuation hits (`2022Q2`, raw median single-quarter equity growth collapsed to `+0.34%`, `mm_excess CAAR = -5.21%`, `GSign Z = -3.241`) and the `2023Q1` SVB / regional banking stress episode (`mm_excess CAAR = -5.73%`, `GSign Z = -4.292`) show persistent abnormal book-equity underperformance across the cross-section of U.S. banks.
2. **Single-Quarter Calendar Clustering:** Because all `141` banks experience `2023Q1` simultaneously with modest pairwise residual correlation (`r_bar = 0.0779`), Kolari–Pynnönen attenuation reduces `BMP t = -5.469` to **`KP-BMP t = -1.522`** (`p = 0.1304`) — once again proving why exact residual-correlation adjustment is indispensable for regulatory and banking event studies.

---

## 5. Reproducibility

```bash
# Build the zero-dependency pure-Rust release binary
cargo build --release --bin eventstudy

# Re-run all three real empirical public-data studies and regenerate this report
python3 examples/real_data_analysis.py
```

*Significance stars in tables denote two-sided p-values: `*` $p < 0.10$, `**` $p < 0.05$, `***` $p < 0.01$.*
