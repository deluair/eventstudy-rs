//! Worked PhD Empirical Replication & Monte Carlo Power Study (`eventstudy-rs`).
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Zero external dependencies (`std` + `eventstudy_core` only), `#![forbid(unsafe_code)]`,
//! deterministic `Xoshiro256PlusPlus` streams, and copy-pasteable `booktabs` LaTeX output.
//!
//! # Contents
//! - **Part I — Monte Carlo Finite-Sample Size, Power, Bias, RMSE & 95% CI Coverage Study**
//!   - Panel A: Clean i.i.d. Gaussian baseline (`rho = 0`, `c = 1.0`, staggered dates).
//!   - Panel B: Event-induced variance stress test (BMP 1991: `rho = 0`, `c = 3.0`, staggered dates).
//!   - Panel C: Calendar-clustered cross-sectional correlation (Kolari-Pynnonen 2010:
//!     single shared announcement date, `rho ~ 0.15`, `c = 2.0`).
//! - **Part II — Worked Empirical-Style Policy Exercise (Synthetic Bank Capital Surcharge Tightening)**
//!   - 120 banks (60 Capital-Constrained SIFI-tier vs. 60 Well-Capitalized Regional controls)
//!     across 650 trading days and 3 clustered regulatory milestone dates.
//!   - Model specification sensitivity (MAM, MM, FF3, Carhart4, FF5, FF6).
//!   - Event-window & placebo diagnostics (`[-10, -6]`, `[-1, +1]`, `[-5, +5]`, `[+2, +20]`),
//!     including matched-benchmark BHAR with 2,000-rep Lyon-Barber-Tsai (1999) bootstrap.
//!   - Subsample heterogeneity with Welch two-sample difference-in-CAAR test.
//!   - Calendar-Time Portfolio Alpha (`[0, +60]`) under EW-OLS, EW-WLS(`N_t`), and VW-WLS(`N_t`)
//!     with Newey-West (1987, 1994) automatic-bandwidth HAC standard errors.
//!   - Daily event-time profile `tau = -5..=+5` with publication-ready LaTeX Tables 1–3.

#![forbid(unsafe_code)]

use std::time::Instant;

use eventstudy_core::stats::{sample_moments, student_t_two_sided_p};
use eventstudy_core::{
    BharBenchmark, CalendarTimeConfig, CalendarTimeRegression, CovarianceEstimator,
    EstimationWindow, EventSpec, EventStudyEngine, EventStudyReport, EventWindow, FactorModel,
    FactorPanel, KpOverlapWeighting, PortfolioWeighting, Result, ReturnPanel, StudyConfig,
    Xoshiro256PlusPlus,
};

const ALPHA_LEVEL: f64 = 0.05;
const MC_REPS: usize = 400;
const MC_SEED: u64 = 20_261_229;
const POLICY_SEED: u64 = 20_260_515;

// Event-window profile across [-2, +2] summing to exactly 1.0.
const MC_EFFECT_PROFILE: [f64; 5] = [0.10, 0.20, 0.40, 0.20, 0.10];

// Calendar trading dates helper (deterministic weekday sequence starting 2019-01-02).
fn make_trading_dates(n_days: usize) -> Vec<String> {
    let mut dates = Vec::with_capacity(n_days);
    let mut y = 2019_i32;
    let mut m = 1_u32;
    let mut d = 2_u32;
    let mut dow = 2_u32; // 0=Mon .. 6=Sun (2019-01-02 is Wednesday)

    while dates.len() < n_days {
        if dow < 5 {
            dates.push(format!("{y:04}-{m:02}-{d:02}"));
        }
        d += 1;
        dow = (dow + 1) % 7;
        let max_d = match m {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0) {
                    29
                } else {
                    28
                }
            }
            _ => 30,
        };
        if d > max_d {
            d = 1;
            m += 1;
            if m > 12 {
                m = 1;
                y += 1;
            }
        }
    }
    dates
}

/// Exact two-sided `1 - alpha` Student-t critical value via deterministic bisection
/// on `eventstudy_core::stats::student_t_two_sided_p(t, df)`.
fn student_t_critical(df: f64, alpha: f64) -> Result<f64> {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    while student_t_two_sided_p(hi, df)? > alpha {
        hi *= 2.0;
        if hi > 1e6 {
            break;
        }
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if student_t_two_sided_p(mid, df)? > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-13 {
            break;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn stars(p: f64) -> &'static str {
    if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.10 {
        "*"
    } else {
        ""
    }
}

fn fmt_p_latex(p: f64) -> String {
    if p < 0.0001 {
        "<0.0001".to_string()
    } else {
        format!("{p:.4}")
    }
}

// ============================================================================
// Part I — Monte Carlo Size, Power, Bias, RMSE & 95% CI Coverage Simulation
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct McScenario {
    panel: &'static str,
    label: &'static str,
    n_events: usize,
    true_caar: f64,
    var_mult: f64,
    common_loading: f64,
    clustered: bool,
    show_kp_ci: bool,
}

#[derive(Debug, Clone)]
struct McRepResult {
    caar: f64,
    cs_ci_covers: bool,
    kp_ci_covers: bool,
    mean_rbar: f64,
    rej_cs: bool,
    rej_cda: bool,
    rej_patell: bool,
    rej_bmp: bool,
    rej_kp_bmp: bool,
    rej_corrado: bool,
    rej_gsign: bool,
}

#[derive(Debug, Clone)]
struct McSummary {
    scenario: McScenario,
    bias_bps: f64,
    rmse_bps: f64,
    cs_coverage_pct: f64,
    kp_coverage_pct: f64,
    mean_rbar: f64,
    rej_cs_pct: f64,
    rej_cda_pct: f64,
    rej_patell_pct: f64,
    rej_bmp_pct: f64,
    rej_kp_bmp_pct: f64,
    rej_corrado_pct: f64,
    rej_gsign_pct: f64,
}

fn generate_ff5_factors(rng: &mut Xoshiro256PlusPlus, dates: &[String]) -> FactorPanel {
    let n_days = dates.len();
    let rf_daily = 0.00015_f64;

    let mut rf = Vec::with_capacity(n_days);
    let mut mkt_excess = Vec::with_capacity(n_days);
    let mut smb = Vec::with_capacity(n_days);
    let mut hml = Vec::with_capacity(n_days);
    let mut rmw = Vec::with_capacity(n_days);
    let mut cma = Vec::with_capacity(n_days);
    let mut umd = Vec::with_capacity(n_days);

    // Realistic daily FF5/UMD moments with empirical HML-CMA correlation ~ 0.65.
    let rho_hc = 0.65_f64;
    let sqrt_1m_rho2 = (1.0 - rho_hc * rho_hc).sqrt();

    for _ in 0..n_days {
        let z_m = rng.next_normal();
        let z_s = rng.next_normal();
        let z_h = rng.next_normal();
        let z_r = rng.next_normal();
        let z_c = rng.next_normal();
        let z_u = rng.next_normal();

        rf.push(rf_daily);
        mkt_excess.push(0.00035 + 0.0105 * z_m);
        smb.push(0.00010 + 0.0055 * z_s);
        hml.push(0.00012 + 0.0058 * z_h);
        rmw.push(0.00010 + 0.0042 * z_r);
        cma.push(0.00008 + 0.0040 * (rho_hc * z_h + sqrt_1m_rho2 * z_c));
        umd.push(0.00020 + 0.0075 * z_u);
    }

    FactorPanel {
        dates: dates.to_vec(),
        rf: Some(rf),
        mkt_raw: None,
        mkt_excess: Some(mkt_excess),
        smb: Some(smb),
        hml: Some(hml),
        rmw: Some(rmw),
        cma: Some(cma),
        umd: Some(umd),
        custom_factors: Vec::new(),
    }
}

fn generate_mc_panel(
    rng: &mut Xoshiro256PlusPlus,
    dates: &[String],
    scenario: McScenario,
) -> (FactorPanel, ReturnPanel, Vec<EventSpec>) {
    let n_days = dates.len();
    let n_sec = scenario.n_events;
    let factors = generate_ff5_factors(rng, dates);

    let rf = factors.rf.as_deref().unwrap_or(&[]);
    let mkt = factors.mkt_excess.as_deref().unwrap_or(&[]);
    let smb = factors.smb.as_deref().unwrap_or(&[]);
    let hml = factors.hml.as_deref().unwrap_or(&[]);
    let rmw = factors.rmw.as_deref().unwrap_or(&[]);
    let cma = factors.cma.as_deref().unwrap_or(&[]);

    // Common unobserved shock factor creating cross-sectional residual correlation:
    // rho = lambda^2 / (lambda^2 + 1) when common_loading = lambda.
    let lam = scenario.common_loading;
    let inv_scale = 1.0 / (lam * lam + 1.0).sqrt();
    let mut common_shock = vec![0.0_f64; n_days];
    if lam > 0.0 {
        for z in &mut common_shock {
            *z = rng.next_normal();
        }
    }

    // Either 1 shared announcement date (clustered) or 5 staggered dates spaced 25 days apart.
    let event_days: Vec<usize> = if scenario.clustered {
        vec![300; n_sec]
    } else {
        let cluster_dates = [270_usize, 295, 320, 345, 370];
        (0..n_sec)
            .map(|i| cluster_dates[i % cluster_dates.len()])
            .collect()
    };

    let mut security_ids = Vec::with_capacity(n_sec);
    let mut returns = vec![0.0_f64; n_sec * n_days];
    let mut events = Vec::with_capacity(n_sec);
    let sqrt_c = scenario.var_mult.sqrt();

    for (s, &ev_day) in event_days.iter().enumerate() {
        security_ids.push(format!("FIRM_{s:03}"));
        let alpha_i = 0.0001 * rng.next_normal();
        let b_mkt = 0.65 + 0.70 * rng.next_f64();
        let b_smb = -0.30 + 0.90 * rng.next_f64();
        let b_hml = -0.40 + 0.90 * rng.next_f64();
        let b_rmw = -0.30 + 0.60 * rng.next_f64();
        let b_cma = -0.30 + 0.60 * rng.next_f64();
        let sigma_i = 0.010 + 0.018 * rng.next_f64();

        let row_offset = s * n_days;
        for t in 0..n_days {
            let expected = rf[t]
                + alpha_i
                + b_mkt * mkt[t]
                + b_smb * smb[t]
                + b_hml * hml[t]
                + b_rmw * rmw[t]
                + b_cma * cma[t];

            let tau = (t as isize) - (ev_day as isize);
            let in_event = (-2..=2).contains(&tau);
            let vol = if in_event { sigma_i * sqrt_c } else { sigma_i };
            let eps_ind = rng.next_normal();
            let shock = if lam > 0.0 {
                vol * (lam * common_shock[t] + eps_ind) * inv_scale
            } else {
                vol * eps_ind
            };
            let delta = if in_event {
                let idx = (tau + 2) as usize;
                scenario.true_caar * MC_EFFECT_PROFILE[idx]
            } else {
                0.0
            };
            returns[row_offset + t] = expected + shock + delta;
        }

        events.push(EventSpec {
            event_id: format!("EV_{s:03}"),
            security_idx: s,
            event_day_idx: ev_day,
            estimation_window: None,
            event_window: None,
            weight: None,
        });
    }

    let return_panel = ReturnPanel {
        security_ids,
        n_days,
        returns,
        matched_benchmarks: None,
        market_caps: None,
    };

    (factors, return_panel, events)
}

fn run_mc_scenario(scenario: McScenario, dates: &[String], base_seed: u64) -> Result<McSummary> {
    let config = StudyConfig {
        model: FactorModel::FamaFrench5,
        estimation_window: EstimationWindow::new(-250, -11, 200),
        event_window: EventWindow::new(-2, 2, 5),
        kp_overlap_weighting: KpOverlapWeighting::EstimationOnly,
        bhar_bootstrap_reps: 0,
        num_threads: Some(1),
        ..StudyConfig::default()
    };
    let engine = EventStudyEngine::new(config)?;
    let t_crit = student_t_critical((scenario.n_events - 1) as f64, ALPHA_LEVEL)?;
    let base_rng = Xoshiro256PlusPlus::from_seed(base_seed);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MC_REPS);
    let chunk_size = MC_REPS.div_ceil(n_threads);

    let rep_chunks: Result<Vec<Vec<McRepResult>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(MC_REPS);
            if start >= end {
                continue;
            }
            let engine_ref = &engine;
            let rng_ref = &base_rng;
            handles.push(scope.spawn(move || -> Result<Vec<McRepResult>> {
                let mut out = Vec::with_capacity(end - start);
                for rep in start..end {
                    let mut rep_rng = rng_ref.fork_stream(rep as u64);
                    let (factors, returns, events) =
                        generate_mc_panel(&mut rep_rng, dates, scenario);
                    let report = engine_ref.run(&events, &returns, &factors)?;

                    let sqrt_n = (report.n_included as f64).sqrt();
                    let se_cs = report.car_std_dev / sqrt_n;
                    let half_cs = t_crit * se_cs;
                    let cs_ci_covers = (report.caar - half_cs) <= scenario.true_caar
                        && scenario.true_caar <= (report.caar + half_cs);

                    let adj = report.parametric.correlation_summary.bmp_adjustment_factor;
                    let half_kp = if adj.is_finite() && adj > 0.0 {
                        half_cs / adj
                    } else {
                        half_cs
                    };
                    let kp_ci_covers = (report.caar - half_kp) <= scenario.true_caar
                        && scenario.true_caar <= (report.caar + half_kp);

                    out.push(McRepResult {
                        caar: report.caar,
                        cs_ci_covers,
                        kp_ci_covers,
                        mean_rbar: report.parametric.correlation_summary.mean_correlation,
                        rej_cs: report.parametric.cross_sectional_t.p_value < ALPHA_LEVEL,
                        rej_cda: report.parametric.cda_t.p_value < ALPHA_LEVEL,
                        rej_patell: report.parametric.patell_z.p_value < ALPHA_LEVEL,
                        rej_bmp: report.parametric.bmp_t.p_value < ALPHA_LEVEL,
                        rej_kp_bmp: report.parametric.kp_bmp_t.p_value < ALPHA_LEVEL,
                        rej_corrado: report.nonparametric.corrado_rank.cumulative.p_value
                            < ALPHA_LEVEL,
                        rej_gsign: report.nonparametric.cowan_gsign.cumulative.p_value
                            < ALPHA_LEVEL,
                    });
                }
                Ok(out)
            }));
        }

        let mut collected = Vec::with_capacity(handles.len());
        for handle in handles {
            let chunk = handle.join().map_err(|_| {
                eventstudy_core::EventstudyError::InvalidParameter {
                    name: "mc_worker",
                    message: "Monte Carlo worker thread panicked".to_string(),
                }
            })??;
            collected.push(chunk);
        }
        Ok(collected)
    });

    let reps: Vec<McRepResult> = rep_chunks?.into_iter().flatten().collect();
    let r = reps.len() as f64;
    let mut sum_err = 0.0_f64;
    let mut sum_sq_err = 0.0_f64;
    let mut sum_rbar = 0.0_f64;
    let (mut c_cs, mut c_kp) = (0usize, 0usize);
    let (mut r_cs, mut r_cda, mut r_pat, mut r_bmp, mut r_kp, mut r_cor, mut r_gs) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);

    for x in &reps {
        let err = x.caar - scenario.true_caar;
        sum_err += err;
        sum_sq_err += err * err;
        sum_rbar += x.mean_rbar;
        if x.cs_ci_covers {
            c_cs += 1;
        }
        if x.kp_ci_covers {
            c_kp += 1;
        }
        if x.rej_cs {
            r_cs += 1;
        }
        if x.rej_cda {
            r_cda += 1;
        }
        if x.rej_patell {
            r_pat += 1;
        }
        if x.rej_bmp {
            r_bmp += 1;
        }
        if x.rej_kp_bmp {
            r_kp += 1;
        }
        if x.rej_corrado {
            r_cor += 1;
        }
        if x.rej_gsign {
            r_gs += 1;
        }
    }

    Ok(McSummary {
        scenario,
        bias_bps: (sum_err / r) * 10_000.0,
        rmse_bps: (sum_sq_err / r).sqrt() * 10_000.0,
        cs_coverage_pct: 100.0 * (c_cs as f64) / r,
        kp_coverage_pct: 100.0 * (c_kp as f64) / r,
        mean_rbar: sum_rbar / r,
        rej_cs_pct: 100.0 * (r_cs as f64) / r,
        rej_cda_pct: 100.0 * (r_cda as f64) / r,
        rej_patell_pct: 100.0 * (r_pat as f64) / r,
        rej_bmp_pct: 100.0 * (r_bmp as f64) / r,
        rej_kp_bmp_pct: 100.0 * (r_kp as f64) / r,
        rej_corrado_pct: 100.0 * (r_cor as f64) / r,
        rej_gsign_pct: 100.0 * (r_gs as f64) / r,
    })
}

fn build_mc_scenarios() -> Vec<McScenario> {
    let mut s = Vec::new();
    // Panel A: Clean i.i.d. Gaussian baseline (rho = 0, c = 1.0, staggered dates).
    for &n in &[25_usize, 50, 100] {
        for &delta in &[0.0, 0.005, 0.01, 0.02] {
            s.push(McScenario {
                panel: "A",
                label: "Clean i.i.d. (c=1, rho=0)",
                n_events: n,
                true_caar: delta,
                var_mult: 1.0,
                common_loading: 0.0,
                clustered: false,
                show_kp_ci: false,
            });
        }
    }
    // Panel B: Event-induced variance (BMP 1991: c = 3.0, rho = 0, staggered dates).
    for &n in &[25_usize, 50, 100] {
        for &delta in &[0.0, 0.01] {
            s.push(McScenario {
                panel: "B",
                label: "Event Var. (c=3, rho=0)",
                n_events: n,
                true_caar: delta,
                var_mult: 3.0,
                common_loading: 0.0,
                clustered: false,
                show_kp_ci: false,
            });
        }
    }
    // Panel C: Calendar-clustered correlation (KP 2010: rho ~ 0.15, c = 2.0, shared date).
    // Note: lambda = sqrt(0.15 / 0.85) = 0.420084025208403 => lambda^2/(1+lambda^2) = 0.15.
    let lam_15 = (0.15_f64 / 0.85_f64).sqrt();
    for &n in &[25_usize, 50, 100] {
        for &delta in &[0.0, 0.02] {
            s.push(McScenario {
                panel: "C",
                label: "Clustered (c=2, rho=0.15)",
                n_events: n,
                true_caar: delta,
                var_mult: 2.0,
                common_loading: lam_15,
                clustered: true,
                show_kp_ci: true,
            });
        }
    }
    s
}

fn print_mc_tables(summaries: &[McSummary]) {
    println!("========================================================================================================================");
    println!("PART I: MONTE CARLO FINITE-SAMPLE SIZE, POWER, BIAS, RMSE & 95% CI COVERAGE (FF5, M=240, W=5, R={MC_REPS} reps/cell)");
    println!("========================================================================================================================");
    println!(
        "{:<3} {:>4} {:>7} {:>8} {:>7} {:>8} {:>8} {:>7} | {:>6} {:>6} {:>7} {:>6} {:>7} {:>7} {:>7}",
        "Pnl", "N", "CAAR%", "Bias(bp)", "RMSE", "CS95%", "KP95%", "r_bar",
        "CS_t", "CDA_t", "Patell", "BMP_t", "KP-BMP", "Corrad", "GSign"
    );
    println!("------------------------------------------------------------------------------------------------------------------------");

    let mut current_panel = "";
    for row in summaries {
        if row.scenario.panel != current_panel {
            if !current_panel.is_empty() {
                println!("------------------------------------------------------------------------------------------------------------------------");
            }
            current_panel = row.scenario.panel;
            println!("Panel {}: {}", row.scenario.panel, row.scenario.label);
        }
        let kp_ci_str = if row.scenario.show_kp_ci {
            format!("{:>7.1}%", row.kp_coverage_pct)
        } else {
            "     -- ".to_string()
        };
        println!(
            "{:<3} {:>4} {:>6.2}% {:>+8.2} {:>7.2} {:>7.1}% {} {:>7.4} | {:>5.1}% {:>5.1}% {:>6.1}% {:>5.1}% {:>6.1}% {:>6.1}% {:>6.1}%",
            row.scenario.panel,
            row.scenario.n_events,
            row.scenario.true_caar * 100.0,
            row.bias_bps,
            row.rmse_bps,
            row.cs_coverage_pct,
            kp_ci_str,
            row.mean_rbar,
            row.rej_cs_pct,
            row.rej_cda_pct,
            row.rej_patell_pct,
            row.rej_bmp_pct,
            row.rej_kp_bmp_pct,
            row.rej_corrado_pct,
            row.rej_gsign_pct,
        );
    }
    println!("========================================================================================================================\n");

    println!("% --- BEGIN LATEX TABLE 1 (Monte Carlo Size, Power & Coverage) ---");
    println!(
        "{}",
        concat!(
            "\\begin{table}[htbp]\n",
            "\\centering\n",
            "\\begin{threeparttable}",
        )
    );
    println!(
        "\\caption{{Monte Carlo Finite-Sample Size, Power, Bias, RMSE, and 95\\% CI Coverage (FF5, $R={MC_REPS}$ Replications)}}"
    );
    println!(
        "{}",
        concat!(
            "\\label{tab:mc_power_study}\n",
            "\\small\n",
            "\\setlength{\\tabcolsep}{4pt}\n",
            "\\begin{tabular}{rr rr rr r rrrrrrr}\n",
            "\\toprule\n",
            "$N$ & $\\text{CAAR}_0$ & Bias & RMSE & CS 95\\% & KP 95\\% & $\\bar{r}$ & CS $t$ & CDA $t$ & Patell & BMP $t$ & KP-BMP & Corrado & GSign \\\\\n",
            " & (\\%) & (bp) & (bp) & Cov. (\\%) & Cov. (\\%) & & (\\%) & (\\%) & (\\%) & (\\%) & (\\%) & (\\%) & (\\%) \\\\\n",
            "\\midrule",
        )
    );

    let mut latex_panel = "";
    for row in summaries {
        if row.scenario.panel != latex_panel {
            if !latex_panel.is_empty() {
                println!(r"\addlinespace");
            }
            latex_panel = row.scenario.panel;
            let title = match latex_panel {
                "A" => {
                    r"\multicolumn{14}{l}{\textit{Panel A: Clean i.i.d.\ Gaussian Baseline ($c=1.0$, $\rho=0$, 5 staggered dates)}} \\"
                }
                "B" => {
                    r"\multicolumn{14}{l}{\textit{Panel B: Event-Induced Variance Stress Test (BMP 1991: $c=3.0$, $\rho=0$, 5 staggered dates)}} \\"
                }
                _ => {
                    r"\multicolumn{14}{l}{\textit{Panel C: Calendar-Clustered Cross-Sectional Correlation (KP 2010: $c=2.0$, $\rho=0.15$, 1 shared date)}} \\"
                }
            };
            println!("{title}");
        }
        let kp_ci = if row.scenario.show_kp_ci {
            format!("{:.1}", row.kp_coverage_pct)
        } else {
            "--".to_string()
        };
        println!(
            "{} & {:.2} & {:+.2} & {:.2} & {:.1} & {} & {:.4} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} \\\\",
            row.scenario.n_events,
            row.scenario.true_caar * 100.0,
            row.bias_bps,
            row.rmse_bps,
            row.cs_coverage_pct,
            kp_ci,
            row.mean_rbar,
            row.rej_cs_pct,
            row.rej_cda_pct,
            row.rej_patell_pct,
            row.rej_bmp_pct,
            row.rej_kp_bmp_pct,
            row.rej_corrado_pct,
            row.rej_gsign_pct,
        );
    }

    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Data-generating process simulates Fama--French 5-Factor daily returns ($M_i=240$ over $[-250,-11]$, $W_i=5$ over $[-2,+2]$, event profile $[0.10,0.20,0.40,0.20,0.10]$ summing to $\text{{CAAR}}_0$, $R={MC_REPS}$ deterministic \texttt{{Xoshiro256PlusPlus}} replications per cell). Rejection rates are evaluated at two-sided $\alpha=5\%$. Panel~C reports KP-adjusted 95\% CI coverage using $\widehat{{\text{{CAAR}}}} \pm t_{{N-1,0.975}}(s_{{\text{{CAR}}}}/\sqrt{{N}})\sqrt{{(1+(N-1)\bar{{r}})/(1-\bar{{r}})}}$."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("% --- END LATEX TABLE 1 ---\n");
}

// ============================================================================
// Part II — Worked Empirical-Style Policy Exercise (Bank Capital Surcharge)
// ============================================================================

struct PolicyDataset {
    factors: FactorPanel,
    returns: ReturnPanel,
    all_events: Vec<EventSpec>,
    constrained_events: Vec<EventSpec>,
    well_cap_events: Vec<EventSpec>,
}

fn generate_policy_dataset(seed: u64) -> PolicyDataset {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let n_days = 650_usize;
    let dates = make_trading_dates(n_days);
    let factors = generate_ff5_factors(&mut rng, &dates);

    let rf = factors.rf.as_deref().unwrap_or(&[]);
    let mkt = factors.mkt_excess.as_deref().unwrap_or(&[]);
    let smb = factors.smb.as_deref().unwrap_or(&[]);
    let hml = factors.hml.as_deref().unwrap_or(&[]);
    let rmw = factors.rmw.as_deref().unwrap_or(&[]);
    let cma = factors.cma.as_deref().unwrap_or(&[]);

    // Banking-sector latent residual factor inducing pairwise residual correlation rho ~ 0.12.
    let lam = (0.12_f64 / 0.88_f64).sqrt();
    let inv_scale = 1.0 / (lam * lam + 1.0).sqrt();
    let mut bank_sector_shock = vec![0.0_f64; n_days];
    for z in &mut bank_sector_shock {
        *z = rng.next_normal();
    }

    // 3 clustered regulatory milestone dates (proposal, comment deadline, final rule).
    let milestone_dates = [310_usize, 410, 510];
    let n_banks = 120_usize;
    let n_constrained = 60_usize;

    let mut security_ids = Vec::with_capacity(n_banks);
    let mut returns = vec![0.0_f64; n_banks * n_days];
    let mut matched_benchmarks = vec![0.0_f64; n_banks * n_days];
    let mut market_caps = vec![0.0_f64; n_banks * n_days];
    let mut all_events = Vec::with_capacity(n_banks);
    let mut constrained_events = Vec::with_capacity(n_constrained);
    let mut well_cap_events = Vec::with_capacity(n_banks - n_constrained);

    // Narrow announcement profile over [-1, +1] summing to 1.0.
    let shock_profile = [0.25_f64, 0.55, 0.20];

    for b in 0..n_banks {
        let is_constrained = b < n_constrained;
        let ev_day = milestone_dates[b % milestone_dates.len()];
        let prefix = if is_constrained { "SIFI" } else { "REG" };
        let sec_id = format!("{prefix}_{b:03}");
        security_ids.push(sec_id.clone());

        let alpha_i = if is_constrained { 0.00004 } else { 0.00002 };
        let b_mkt = if is_constrained {
            1.10 + 0.35 * rng.next_f64()
        } else {
            0.80 + 0.35 * rng.next_f64()
        };
        let b_smb = if is_constrained {
            -0.25 + 0.30 * rng.next_f64()
        } else {
            0.25 + 0.45 * rng.next_f64()
        };
        let b_hml = 0.45 + 0.55 * rng.next_f64();
        let b_rmw = -0.10 + 0.35 * rng.next_f64();
        let b_cma = -0.15 + 0.35 * rng.next_f64();
        let sigma_i = if is_constrained {
            0.012 + 0.008 * rng.next_f64()
        } else {
            0.010 + 0.007 * rng.next_f64()
        };
        let var_mult: f64 = if is_constrained { 2.5 } else { 1.2 };
        let sqrt_c = var_mult.sqrt();

        // Capital-constrained banks absorb a -2.40% announcement shock over [-1, +1]
        // plus mild negative post-announcement drift (-0.04%/day over [+2, +20]).
        let ann_total = if is_constrained { -0.0240 } else { -0.0015 };
        let drift_per_day = if is_constrained { -0.00040 } else { 0.00000 };

        // Larger market caps for SIFI-tier constrained banks (in $ billions).
        let base_mcap = if is_constrained {
            40.0 + 180.0 * rng.next_f64()
        } else {
            2.0 + 18.0 * rng.next_f64()
        };

        let row_offset = b * n_days;
        for t in 0..n_days {
            let expected = rf[t]
                + alpha_i
                + b_mkt * mkt[t]
                + b_smb * smb[t]
                + b_hml * hml[t]
                + b_rmw * rmw[t]
                + b_cma * cma[t];

            let tau = (t as isize) - (ev_day as isize);
            let in_ann = (-1..=1).contains(&tau);
            let in_drift = (2..=20).contains(&tau);
            let vol = if in_ann { sigma_i * sqrt_c } else { sigma_i };

            let eps = rng.next_normal();
            let shock = vol * (lam * bank_sector_shock[t] + eps) * inv_scale;
            let delta = if in_ann {
                ann_total * shock_profile[(tau + 1) as usize]
            } else if in_drift {
                drift_per_day
            } else {
                0.0
            };

            returns[row_offset + t] = expected + shock + delta;
            // Control portfolio benchmark matches expected return plus tiny non-treated noise.
            matched_benchmarks[row_offset + t] = expected + 0.0020 * rng.next_normal();
            market_caps[row_offset + t] = base_mcap;
        }

        let spec = EventSpec {
            event_id: format!("EVT_{sec_id}"),
            security_idx: b,
            event_day_idx: ev_day,
            estimation_window: None,
            event_window: None,
            weight: Some(base_mcap),
        };
        all_events.push(spec.clone());
        if is_constrained {
            constrained_events.push(spec);
        } else {
            well_cap_events.push(spec);
        }
    }

    let returns_panel = ReturnPanel {
        security_ids,
        n_days,
        returns,
        matched_benchmarks: Some(matched_benchmarks),
        market_caps: Some(market_caps),
    };

    PolicyDataset {
        factors,
        returns: returns_panel,
        all_events,
        constrained_events,
        well_cap_events,
    }
}

fn run_single_study(
    ds: &PolicyDataset,
    events: &[EventSpec],
    model: FactorModel,
    est_win: EstimationWindow,
    ev_win: EventWindow,
    bhar_benchmark: BharBenchmark,
    bhar_reps: usize,
) -> Result<EventStudyReport> {
    let config = StudyConfig {
        model,
        estimation_window: est_win,
        event_window: ev_win,
        kp_overlap_weighting: KpOverlapWeighting::EstimationOnly,
        bhar_benchmark,
        bhar_bootstrap_reps: bhar_reps,
        bhar_seed: POLICY_SEED,
        ..StudyConfig::default()
    };
    EventStudyEngine::new(config)?.run(events, &ds.returns, &ds.factors)
}

fn welch_diff_test(a: &EventStudyReport, b: &EventStudyReport) -> Result<(f64, f64, f64, f64)> {
    let cars_a: Vec<f64> = a.event_returns.iter().map(|e| e.car).collect();
    let cars_b: Vec<f64> = b.event_returns.iter().map(|e| e.car).collect();
    let ma = sample_moments(&cars_a)?;
    let mb = sample_moments(&cars_b)?;
    let diff = ma.mean - mb.mean;
    let va_n = ma.variance / (ma.count as f64);
    let vb_n = mb.variance / (mb.count as f64);
    let se = (va_n + vb_n).sqrt();
    let t_stat = diff / se;
    let df_num = (va_n + vb_n) * (va_n + vb_n);
    let df_den = (va_n * va_n) / ((ma.count - 1) as f64) + (vb_n * vb_n) / ((mb.count - 1) as f64);
    let df = df_num / df_den;
    let p_val = student_t_two_sided_p(t_stat, df)?;
    Ok((diff, t_stat, df, p_val))
}

fn run_policy_replication() -> Result<()> {
    let ds = generate_policy_dataset(POLICY_SEED);
    let est_win = EstimationWindow::new(-250, -11, 120);

    println!("========================================================================================================================");
    println!("PART II: WORKED EMPIRICAL-STYLE POLICY EXERCISE (SYNTHETIC BANK CAPITAL SURCHARGE TIGHTENING)");
    println!("Dataset: 120 banks (60 Capital-Constrained SIFI-tier vs. 60 Well-Capitalized Regional), 650 trading days, 3 milestones");
    println!("NOTE: Deterministic synthetic replication panel modeled on FDIC-style cross-sections (seed={POLICY_SEED}).");
    println!("========================================================================================================================\n");

    // 1. Model Specification Sensitivity ([-5, +5], full sample).
    let ev_m5_p5 = EventWindow::new(-5, 5, 11);
    let models = [
        ("Market-Adjusted (K=0)", FactorModel::MarketAdjusted),
        ("Market Model (K=2)", FactorModel::MarketModel),
        ("Fama-French 3 (K=4)", FactorModel::FamaFrench3),
        ("Carhart 4 (K=5)", FactorModel::Carhart4),
        ("Fama-French 5 (K=6)", FactorModel::FamaFrench5),
        ("Fama-French 6 (K=7)", FactorModel::FamaFrench6),
    ];

    let mut model_rows = Vec::with_capacity(models.len());
    let mut baseline_ff5: Option<EventStudyReport> = None;
    for (label, model) in models {
        let rep = run_single_study(
            &ds,
            &ds.all_events,
            model,
            est_win,
            ev_m5_p5,
            BharBenchmark::ModelExpected,
            0,
        )?;
        if model == FactorModel::FamaFrench5 {
            baseline_ff5 = Some(rep.clone());
        }
        model_rows.push((label, rep));
    }

    // 2. Event-Window & Placebo Diagnostics (FF5, full sample).
    let window_specs = [
        (
            "Placebo [-10, -6]",
            EstimationWindow::new(-250, -11, 120),
            EventWindow::new(-10, -6, 5),
            BharBenchmark::ModelExpected,
            0,
        ),
        (
            "Announcement [-1, +1]",
            est_win,
            EventWindow::new(-1, 1, 3),
            BharBenchmark::ModelExpected,
            2_000,
        ),
        (
            "Baseline [-5, +5]",
            est_win,
            ev_m5_p5,
            BharBenchmark::ModelExpected,
            2_000,
        ),
        (
            "Post-Drift [+2, +20]",
            est_win,
            EventWindow::new(2, 20, 19),
            BharBenchmark::MatchedSeries,
            2_000,
        ),
    ];
    let mut window_rows = Vec::with_capacity(window_specs.len());
    for (label, ew_est, ew_ev, bench, reps) in window_specs {
        let rep = run_single_study(
            &ds,
            &ds.all_events,
            FactorModel::FamaFrench5,
            ew_est,
            ew_ev,
            bench,
            reps,
        )?;
        window_rows.push((label, rep));
    }

    // 3. Subsample Heterogeneity (FF5, [-1, +1] and [-5, +5]).
    let ev_m1_p1 = EventWindow::new(-1, 1, 3);
    let con_m1_p1 = run_single_study(
        &ds,
        &ds.constrained_events,
        FactorModel::FamaFrench5,
        est_win,
        ev_m1_p1,
        BharBenchmark::MatchedSeries,
        2_000,
    )?;
    let wc_m1_p1 = run_single_study(
        &ds,
        &ds.well_cap_events,
        FactorModel::FamaFrench5,
        est_win,
        ev_m1_p1,
        BharBenchmark::MatchedSeries,
        2_000,
    )?;
    let (diff_11, t_11, df_11, p_11) = welch_diff_test(&con_m1_p1, &wc_m1_p1)?;

    let con_m5_p5 = run_single_study(
        &ds,
        &ds.constrained_events,
        FactorModel::FamaFrench5,
        est_win,
        ev_m5_p5,
        BharBenchmark::MatchedSeries,
        2_000,
    )?;
    let wc_m5_p5 = run_single_study(
        &ds,
        &ds.well_cap_events,
        FactorModel::FamaFrench5,
        est_win,
        ev_m5_p5,
        BharBenchmark::MatchedSeries,
        2_000,
    )?;
    let (diff_55, t_55, df_55, p_55) = welch_diff_test(&con_m5_p5, &wc_m5_p5)?;

    // 4. Calendar-Time Portfolio Alpha (FF5, holding window [0, +60], Newey-West HAC).
    let ct_specs = [
        (
            "EW-OLS (NW HAC)",
            PortfolioWeighting::EqualWeighted,
            CalendarTimeRegression::Ols,
        ),
        (
            "EW-WLS(N_t) (NW HAC)",
            PortfolioWeighting::EqualWeighted,
            CalendarTimeRegression::WlsCount,
        ),
        (
            "VW-WLS(N_t) (NW HAC)",
            PortfolioWeighting::ValueWeighted,
            CalendarTimeRegression::WlsCount,
        ),
    ];
    let mut ct_rows = Vec::with_capacity(ct_specs.len());
    for (label, weighting, regression) in ct_specs {
        let ct_cfg = CalendarTimeConfig {
            model: FactorModel::FamaFrench5,
            holding_window: EventWindow::new(0, 60, 1),
            weighting,
            regression,
            covariance: CovarianceEstimator::NeweyWest { max_lag: None },
            min_active_firms: 10,
            qr_rank_tol: None,
        };
        let ct = eventstudy_core::run_calendar_time_alpha(
            &ds.constrained_events,
            &ds.returns,
            &ds.factors,
            &ct_cfg,
        )?;
        ct_rows.push((label, ct));
    }

    // Print concise plain-text summary.
    println!(
        "--- Panel A: Model Specification Sensitivity (Full Sample N=120, Window [-5, +5]) ---"
    );
    println!(
        "{:<24} {:>9} {:>8} {:>8} {:>8} {:>7} {:>8} {:>8}",
        "Model", "CAAR(%)", "PatellZ", "BMP_t", "KP-BMP", "r_bar", "Corrado", "GSignZ"
    );
    for (label, rep) in &model_rows {
        println!(
            "{:<24} {:>+8.3}% {:>8.3} {:>8.3} {:>8.3} {:>7.4} {:>8.3} {:>8.3}",
            label,
            rep.caar * 100.0,
            rep.parametric.patell_z.statistic,
            rep.parametric.bmp_t.statistic,
            rep.parametric.kp_bmp_t.statistic,
            rep.parametric.correlation_summary.mean_correlation,
            rep.nonparametric.corrado_rank.cumulative.statistic,
            rep.nonparametric.cowan_gsign.cumulative.statistic,
        );
    }

    println!(
        "\n--- Panel B: Event-Window, Placebo & BHAR Diagnostics (FF5, Full Sample N=120) ---"
    );
    println!(
        "{:<24} {:>9} {:>8} {:>8} {:>8} {:>9} {:>8} {:>8}",
        "Window", "CAAR(%)", "BMP_t", "KP-BMP", "Corrado", "BHAR(%)", "t_sa", "p_boot"
    );
    for (label, rep) in &window_rows {
        let p_boot = rep
            .bhar
            .p_value_bootstrap
            .map_or_else(|| "     --".to_string(), |p| format!("{p:>7.4}"));
        println!(
            "{:<24} {:>+8.3}% {:>8.3} {:>8.3} {:>8.3} {:>+8.3}% {:>8.3} {}",
            label,
            rep.caar * 100.0,
            rep.parametric.bmp_t.statistic,
            rep.parametric.kp_bmp_t.statistic,
            rep.nonparametric.corrado_rank.cumulative.statistic,
            rep.bhar.mean_bhar * 100.0,
            rep.bhar.t_skewness_adjusted,
            p_boot,
        );
    }

    println!("\n--- Panel C: Subsample Heterogeneity (FF5, Matched-Benchmark BHAR) ---");
    println!(
        "{:<28} {:>4} {:>9} {:>8} {:>8} {:>9} {:>8} {:>8}",
        "Subsample / Window", "N", "CAAR(%)", "KP-BMP", "Corrado", "BHAR(%)", "t_sa", "p_boot"
    );
    for (label, rep) in [
        ("Constrained [-1, +1]", &con_m1_p1),
        ("Well-Capitalized [-1, +1]", &wc_m1_p1),
        ("Constrained [-5, +5]", &con_m5_p5),
        ("Well-Capitalized [-5, +5]", &wc_m5_p5),
    ] {
        let p_boot = rep
            .bhar
            .p_value_bootstrap
            .map_or_else(|| "     --".to_string(), |p| format!("{p:>7.4}"));
        println!(
            "{:<28} {:>4} {:>+8.3}% {:>8.3} {:>8.3} {:>+8.3}% {:>8.3} {}",
            label,
            rep.n_included,
            rep.caar * 100.0,
            rep.parametric.kp_bmp_t.statistic,
            rep.nonparametric.corrado_rank.cumulative.statistic,
            rep.bhar.mean_bhar * 100.0,
            rep.bhar.t_skewness_adjusted,
            p_boot,
        );
    }
    println!(
        "Welch Diff [-1,+1] (Con - WC): {:+.3}% (t={:.3}, df={:.1}, p={:.5})",
        diff_11 * 100.0,
        t_11,
        df_11,
        p_11
    );
    println!(
        "Welch Diff [-5,+5] (Con - WC): {:+.3}% (t={:.3}, df={:.1}, p={:.5})",
        diff_55 * 100.0,
        t_55,
        df_55,
        p_55
    );

    println!("\n--- Panel D: Calendar-Time Portfolio Alpha (Constrained Banks, [0, +60], FF5) ---");
    println!(
        "{:<24} {:>5} {:>10} {:>10} {:>8} {:>8} {:>6} {:>7}",
        "Specification", "T_p", "Alpha(bp)", "SE(bp)", "t_NW", "p_NW", "Lag", "R^2"
    );
    for (label, ct) in &ct_rows {
        println!(
            "{:<24} {:>5} {:>+10.2} {:>10.2} {:>8.3} {:>8.4} {:>6} {:>7.4}",
            label,
            ct.n_periods,
            ct.alpha * 10_000.0,
            ct.alpha_std_error * 10_000.0,
            ct.alpha_test.statistic,
            ct.alpha_test.p_value,
            ct.newey_west_lag.unwrap_or(0),
            ct.r_squared,
        );
    }

    // LaTeX Table 2: Combined Policy Exercise Summary.
    println!("\n% --- BEGIN LATEX TABLE 2 (Worked Bank Capital Surcharge Exercise) ---");
    println!(
        "{}",
        concat!(
            "\\begin{table}[htbp]\n",
            "\\centering\n",
            "\\begin{threeparttable}\n",
            "\\caption{Synthetic Bank Capital Surcharge Event Study: Specification Sensitivity, Heterogeneity, and Calendar-Time Alpha}\n",
            "\\label{tab:policy_replication}\n",
            "\\small\n",
            "\\begin{tabular}{l r r r r r r}\n",
            "\\toprule\n",
            "\\multicolumn{7}{l}{\\textit{Panel A: Normal-Return Model Sensitivity (Full Sample $N=120$, Window $[-5,+5]$)}} \\\\\n",
            "\\midrule\n",
            "Model & CAAR (\\%) & Patell $Z$ & BMP $t$ & KP-BMP $t$ & $\\bar{r}$ & Corrado $Z$ \\\\\n",
            "\\midrule",
        )
    );
    for (label, rep) in &model_rows {
        let kp_p = rep.parametric.kp_bmp_t.p_value;
        println!(
            "{label} & {:+.3} & {:.3}{} & {:.3}{} & {:.3}{} & {:.4} & {:.3}{} \\\\",
            rep.caar * 100.0,
            rep.parametric.patell_z.statistic,
            stars(rep.parametric.patell_z.p_value),
            rep.parametric.bmp_t.statistic,
            stars(rep.parametric.bmp_t.p_value),
            rep.parametric.kp_bmp_t.statistic,
            stars(kp_p),
            rep.parametric.correlation_summary.mean_correlation,
            rep.nonparametric.corrado_rank.cumulative.statistic,
            stars(rep.nonparametric.corrado_rank.cumulative.p_value),
        );
    }
    println!(
        "{}",
        concat!(
            "\\midrule\n",
            "\\multicolumn{7}{l}{\\textit{Panel B: Event Windows, Placebo, and BHAR (FF5, Full Sample $N=120$)}} \\\\\n",
            "\\midrule\n",
            "Window & CAAR (\\%) & BMP $t$ & KP-BMP $t$ & BHAR (\\%) & $t_{\\text{sa}}$ & $p_{\\text{boot}}$ \\\\\n",
            "\\midrule",
        )
    );
    for (label, rep) in &window_rows {
        let p_boot = rep
            .bhar
            .p_value_bootstrap
            .map_or_else(|| "--".to_string(), fmt_p_latex);
        println!(
            "{label} & {:+.3} & {:.3}{} & {:.3}{} & {:+.3} & {:.3} & {} \\\\",
            rep.caar * 100.0,
            rep.parametric.bmp_t.statistic,
            stars(rep.parametric.bmp_t.p_value),
            rep.parametric.kp_bmp_t.statistic,
            stars(rep.parametric.kp_bmp_t.p_value),
            rep.bhar.mean_bhar * 100.0,
            rep.bhar.t_skewness_adjusted,
            p_boot,
        );
    }
    println!(
        "{}",
        concat!(
            "\\midrule\n",
            "\\multicolumn{7}{l}{\\textit{Panel C: Subsample Heterogeneity (FF5, Matched-Benchmark BHAR)}} \\\\\n",
            "\\midrule\n",
            "Subsample & $N$ & CAAR (\\%) & KP-BMP $t$ & Corrado $Z$ & BHAR (\\%) & $p_{\\text{boot}}$ \\\\\n",
            "\\midrule",
        )
    );
    for (label, rep) in [
        ("Constrained $[-1,+1]$", &con_m1_p1),
        ("Well-Capitalized $[-1,+1]$", &wc_m1_p1),
        ("Constrained $[-5,+5]$", &con_m5_p5),
        ("Well-Capitalized $[-5,+5]$", &wc_m5_p5),
    ] {
        let p_boot = rep
            .bhar
            .p_value_bootstrap
            .map_or_else(|| "--".to_string(), fmt_p_latex);
        println!(
            "{label} & {} & {:+.3} & {:.3}{} & {:.3}{} & {:+.3} & {} \\\\",
            rep.n_included,
            rep.caar * 100.0,
            rep.parametric.kp_bmp_t.statistic,
            stars(rep.parametric.kp_bmp_t.p_value),
            rep.nonparametric.corrado_rank.cumulative.statistic,
            stars(rep.nonparametric.corrado_rank.cumulative.p_value),
            rep.bhar.mean_bhar * 100.0,
            p_boot,
        );
    }
    println!(
        r"Diff.\ (Con.\ $-$ WC) $[-1,+1]$ & -- & {:+.3} & $t={:.3}${} & df$={:.1}$ & -- & $p={}$ \\",
        diff_11 * 100.0,
        t_11,
        stars(p_11),
        df_11,
        fmt_p_latex(p_11),
    );
    println!(
        r"Diff.\ (Con.\ $-$ WC) $[-5,+5]$ & -- & {:+.3} & $t={:.3}${} & df$={:.1}$ & -- & $p={}$ \\",
        diff_55 * 100.0,
        t_55,
        stars(p_55),
        df_55,
        fmt_p_latex(p_55),
    );
    println!(
        "{}",
        concat!(
            "\\midrule\n",
            "\\multicolumn{7}{l}{\\textit{Panel D: Calendar-Time Portfolio Alpha (Constrained Banks, $[0,+60]$, FF5, Newey--West HAC)}} \\\\\n",
            "\\midrule\n",
            "Portfolio / Estimator & $T_p$ & $\\hat{\\alpha}_p$ (bp/d) & SE (bp/d) & $t_{\\text{NW}}$ & $p_{\\text{NW}}$ & $R^2$ \\\\\n",
            "\\midrule",
        )
    );
    for (label, ct) in &ct_rows {
        let latex_label = label.replace("N_t", "$N_t$");
        println!(
            "{latex_label} & {} & {:+.2} & {:.2} & {:.3}{} & {} & {:.4} \\\\",
            ct.n_periods,
            ct.alpha * 10_000.0,
            ct.alpha_std_error * 10_000.0,
            ct.alpha_test.statistic,
            stars(ct.alpha_test.p_value),
            fmt_p_latex(ct.alpha_test.p_value),
            ct.r_squared,
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Deterministic synthetic banking-policy panel (seed {POLICY_SEED}) across 3 clustered regulatory milestone dates with banking-sector residual correlation $\rho \approx 0.12$. Significance stars: $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$. BHAR bootstrap uses $B=2{{,}}000$ subsample replications (Lyon, Barber \& Tsai, 1999). Calendar-time HAC uses automatic Newey--West (1994) Bartlett bandwidth."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("% --- END LATEX TABLE 2 ---\n");

    // Table 3: Daily Event-Time Profile [-5, +5] for Baseline FF5 Full Sample.
    if let Some(ref ff5) = baseline_ff5 {
        println!("--- Daily Event-Time Path (FF5 Full Sample N=120, Window [-5, +5]) ---");
        println!(
            "{:>4} {:>10} {:>10} {:>8} {:>8} {:>8} {:>8}",
            "tau", "AAR(%)", "CAAR(%)", "BMP_t", "KP-BMP", "Corrado", "%Pos"
        );
        for (idx, day) in ff5.daily_aggregates.iter().enumerate() {
            let dp = &ff5.parametric.daily[idx];
            let cor = &ff5.nonparametric.corrado_rank.daily[idx].1;
            let pos_count = ff5.nonparametric.cowan_gsign.daily[idx].1;
            let pct_pos = 100.0 * (pos_count as f64) / (day.n_events as f64);
            println!(
                "{:>+4} {:>+9.3}% {:>+9.3}% {:>8.3} {:>8.3} {:>8.3} {:>7.1}%",
                day.relative_day,
                day.aar * 100.0,
                day.cumulative_aar * 100.0,
                dp.bmp_t.statistic,
                dp.kp_bmp_t.statistic,
                cor.statistic,
                pct_pos,
            );
        }

        println!("\n% --- BEGIN LATEX TABLE 3 (Daily Event-Time Profile [-5, +5]) ---");
        println!(
            "{}",
            concat!(
                "\\begin{table}[htbp]\n",
                "\\centering\n",
                "\\begin{threeparttable}\n",
                "\\caption{Daily Event-Time Abnormal Return Profile (FF5, Full Sample $N=120$)}\n",
                "\\label{tab:daily_profile}\n",
                "\\small\n",
                "\\begin{tabular}{r r r r r r r}\n",
                "\\toprule\n",
                "Day $\\tau$ & AAR (\\%) & Cum.\\ AAR (\\%) & BMP $t$ & KP-BMP $t$ & Corrado $Z$ & Positive (\\%) \\\\\n",
                "\\midrule",
            )
        );
        for (idx, day) in ff5.daily_aggregates.iter().enumerate() {
            let dp = &ff5.parametric.daily[idx];
            let cor = &ff5.nonparametric.corrado_rank.daily[idx].1;
            let pos_count = ff5.nonparametric.cowan_gsign.daily[idx].1;
            let pct_pos = 100.0 * (pos_count as f64) / (day.n_events as f64);
            println!(
                "{:+} & {:+.3} & {:+.3} & {:.3}{} & {:.3}{} & {:.3}{} & {:.1} \\\\",
                day.relative_day,
                day.aar * 100.0,
                day.cumulative_aar * 100.0,
                dp.bmp_t.statistic,
                stars(dp.bmp_t.p_value),
                dp.kp_bmp_t.statistic,
                stars(dp.kp_bmp_t.p_value),
                cor.statistic,
                stars(cor.p_value),
                pct_pos,
            );
        }
        println!(r"\bottomrule");
        println!(r"\end{{tabular}}");
        println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
        println!(
            r"\item \textit{{Notes:}} Daily cross-sectional averages across $N=120$ banks using Fama--French 5-Factor estimation over $[-250,-11]$. $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$."
        );
        println!(r"\end{{tablenotes}}");
        println!(r"\end{{threeparttable}}");
        println!(r"\end{{table}}");
        println!("% --- END LATEX TABLE 3 ---\n");
    }

    Ok(())
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let mc_dates = make_trading_dates(400);
    let scenarios = build_mc_scenarios();
    let mut summaries = Vec::with_capacity(scenarios.len());

    for (idx, sc) in scenarios.into_iter().enumerate() {
        let cell_seed = MC_SEED.wrapping_add((idx as u64 + 1).wrapping_mul(1_000_003));
        summaries.push(run_mc_scenario(sc, &mc_dates, cell_seed)?);
    }
    let mc_elapsed = t0.elapsed();
    print_mc_tables(&summaries);

    let t1 = Instant::now();
    run_policy_replication()?;
    let policy_elapsed = t1.elapsed();

    println!(
        "Timing: Monte Carlo ({} cells x {} reps = {} studies) = {:.2}s | Policy Replication = {:.2}s | Total = {:.2}s",
        summaries.len(),
        MC_REPS,
        summaries.len() * MC_REPS,
        mc_elapsed.as_secs_f64(),
        policy_elapsed.as_secs_f64(),
        t0.elapsed().as_secs_f64(),
    );
    Ok(())
}
