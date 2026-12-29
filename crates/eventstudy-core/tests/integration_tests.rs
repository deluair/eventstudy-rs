//! Comprehensive integration, analytical, finite-difference, Monte Carlo,
//! invariance, and edge-case test suite for `eventstudy-core`.

use std::f64::consts::PI;

use eventstudy_core::calendar_time::{
    build_calendar_time_portfolio, run_calendar_time_alpha, CalendarTimeConfig,
};
use eventstudy_core::engine::EventStudyEngine;
use eventstudy_core::error::EventstudyError;
use eventstudy_core::io::{
    load_events_csv, load_factor_panel_csv, load_return_panel_csv, parse_csv, parse_optional_f64,
    IsoDate,
};
use eventstudy_core::linalg::{
    cholesky_lower, dot_compensated, lu_solve, matmul, neumaier_sum, qr_decompose_pivoted,
    quadratic_form_from_qr, solve_lower_triangular, solve_ols_qr, solve_upper_transpose_triangular,
    solve_upper_triangular, Matrix, WelfordStats,
};
use eventstudy_core::ols::{
    cumulative_variance_factor, estimate_event_model, event_window_covariance,
    forecast_variance_factor,
};
use eventstudy_core::returns::{
    aggregate_aar_caar, compound_gross_return, compute_bhar, compute_event_returns,
};
use eventstudy_core::rng::{SplitMix64, Xoshiro256PlusPlus};
use eventstudy_core::stats::{
    binomial_cdf, binomial_two_sided_p, erfc, ln_gamma, mid_ranks, normal_cdf, normal_inv_cdf,
    normal_two_sided_p, regularized_incomplete_beta, sample_moments, student_t_cdf,
    student_t_two_sided_p,
};
use eventstudy_core::tests_nonparametric::{corrado_rank_test, cowan_generalized_sign_test};
use eventstudy_core::tests_parametric::{
    bhar_skewness_adjusted_summary, bmp_t, brown_warner_cda_t, cross_sectional_t,
    kolari_pynnonen_correlation_summary, kolari_pynnonen_full_matrix, kolari_pynnonen_tests,
    patell_z,
};
use eventstudy_core::types::{
    BharBenchmark, CalendarTimeRegression, CovarianceEstimator, EstimationWindow, EventSpec,
    EventWindow, FactorModel, FactorPanel, KpOverlapWeighting, PatellScaling, PortfolioWeighting,
    ReturnPanel, ScarMethod, StudyConfig,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn make_dates(n_days: usize) -> Vec<String> {
    (0..n_days)
        .map(|d| {
            let year = 2010 + (d / 252);
            let doy = d % 252;
            let month = 1 + (doy / 21);
            let day = 1 + (doy % 21);
            format!("{year:04}-{month:02}-{day:02}")
        })
        .collect()
}

fn build_synthetic_study(
    n_days: usize,
    n_events: usize,
    seed: u64,
    rho: f64,
    event_shock: f64,
    ev_var_mult: f64,
    event_day_fn: impl Fn(usize) -> usize,
) -> (FactorPanel, ReturnPanel, Vec<EventSpec>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let dates = make_dates(n_days);

    let mut rf = Vec::with_capacity(n_days);
    let mut mkt_excess = Vec::with_capacity(n_days);
    let mut mkt_raw = Vec::with_capacity(n_days);
    let mut smb = Vec::with_capacity(n_days);
    let mut hml = Vec::with_capacity(n_days);
    let mut rmw = Vec::with_capacity(n_days);
    let mut cma = Vec::with_capacity(n_days);
    let mut umd = Vec::with_capacity(n_days);
    let mut common = Vec::with_capacity(n_days);

    for _ in 0..n_days {
        let r_f = 0.0001;
        let m = 0.0004 + 0.011 * rng.next_normal();
        let s = 0.0001 + 0.006 * rng.next_normal();
        let h = 0.0001 + 0.006 * rng.next_normal();
        let r = 0.0001 + 0.004 * rng.next_normal();
        let c = 0.55 * h + 0.003 * rng.next_normal();
        let u = 0.0002 + 0.007 * rng.next_normal();
        rf.push(r_f);
        mkt_excess.push(m);
        mkt_raw.push(m + r_f);
        smb.push(s);
        hml.push(h);
        rmw.push(r);
        cma.push(c);
        umd.push(u);
        common.push(rng.next_normal());
    }

    let rho_clamped = rho.clamp(0.0, 0.99);
    let rho_sqrt = rho_clamped.sqrt();
    let idio_sqrt = (1.0 - rho_clamped).sqrt();
    let ev_sd_scale = ev_var_mult.sqrt();

    let mut security_ids = Vec::with_capacity(n_events);
    let mut returns = vec![0.0_f64; n_events * n_days];
    let mut matched_benchmarks = vec![0.0_f64; n_events * n_days];
    let mut market_caps = vec![0.0_f64; n_events * n_days];
    let mut events = Vec::with_capacity(n_events);

    for s_idx in 0..n_events {
        security_ids.push(format!("SEC_{s_idx:04}"));
        let ev_day = event_day_fn(s_idx);
        let alpha = 0.00015 * rng.next_normal();
        let b_mkt = 0.75 + 0.55 * rng.next_f64();
        let b_smb = -0.4 + 0.8 * rng.next_f64();
        let b_hml = -0.4 + 0.8 * rng.next_f64();
        let b_rmw = -0.3 + 0.6 * rng.next_f64();
        let b_cma = -0.3 + 0.6 * rng.next_f64();
        let b_umd = -0.3 + 0.6 * rng.next_f64();
        let sigma = 0.011 + 0.006 * rng.next_f64();
        let cap = 200.0 + 1800.0 * rng.next_f64();

        for t in 0..n_days {
            let exp_ex = alpha
                + b_mkt * mkt_excess[t]
                + b_smb * smb[t]
                + b_hml * hml[t]
                + b_rmw * rmw[t]
                + b_cma * cma[t]
                + b_umd * umd[t];
            let in_ev = t == ev_day;
            let eps_scale = if in_ev { sigma * ev_sd_scale } else { sigma };
            let eps = eps_scale * (rho_sqrt * common[t] + idio_sqrt * rng.next_normal());
            let shock = if in_ev { event_shock } else { 0.0 };
            returns[s_idx * n_days + t] = rf[t] + exp_ex + eps + shock;
            matched_benchmarks[s_idx * n_days + t] = rf[t] + exp_ex;
            market_caps[s_idx * n_days + t] = cap * (1.0 + 0.005 * ((t % 12) as f64));
        }

        events.push(EventSpec {
            event_id: format!("EV_{s_idx:04}"),
            security_idx: s_idx,
            event_day_idx: ev_day,
            estimation_window: None,
            event_window: None,
            weight: Some(cap),
        });
    }

    let factors = FactorPanel {
        dates,
        rf: Some(rf),
        mkt_raw: Some(mkt_raw),
        mkt_excess: Some(mkt_excess),
        smb: Some(smb),
        hml: Some(hml),
        rmw: Some(rmw),
        cma: Some(cma),
        umd: Some(umd),
        custom_factors: Vec::new(),
    };
    let panel = ReturnPanel {
        security_ids,
        n_days,
        returns,
        matched_benchmarks: Some(matched_benchmarks),
        market_caps: Some(market_caps),
    };
    (factors, panel, events)
}

// ===========================================================================
// 1. Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ===========================================================================

#[test]
fn analytical_constant_mean_model_exact_formulas() {
    // 10-day estimation window [-12, -3], 3-day event window [-1, +1].
    // Estimation returns: [0.01, 0.03, 0.01, 0.03, ..., 0.01, 0.03] -> mean = 0.02, var = 1e-4 * 10/9.
    let n_days = 16;
    let mut r = vec![0.0_f64; n_days];
    for (idx, slot) in r.iter_mut().enumerate().take(11).skip(1) {
        *slot = if idx % 2 == 1 { 0.01 } else { 0.03 };
    }
    // Event window at indices 12, 13, 14 (tau = -1, 0, +1 for event_day = 13).
    r[12] = 0.05;
    r[13] = 0.02;
    r[14] = 0.04;

    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: None,
        mkt_raw: None,
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    let returns = ReturnPanel {
        security_ids: vec!["S0".to_string()],
        n_days,
        returns: r,
        matched_benchmarks: None,
        market_caps: None,
    };
    let ev = EventSpec {
        event_id: "CMR_0".to_string(),
        security_idx: 0,
        event_day_idx: 13,
        estimation_window: None,
        event_window: None,
        weight: None,
    };
    let est_win = EstimationWindow::new(-12, -3, 5);
    let ev_win = EventWindow::new(-1, 1, 1);

    let est = estimate_event_model(
        &ev,
        FactorModel::ConstantMean,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("cmr est");

    assert_eq!(est.n_est, 10);
    assert_eq!(est.dof, 9);
    assert_close(est.betas[0], 0.02, 1e-14, "mu_hat");
    let expected_sse = 10.0 * 0.01 * 0.01;
    let expected_var = expected_sse / 9.0;
    assert_close(est.sse, expected_sse, 1e-15, "cmr sse");
    assert_close(est.sigma_sq, expected_var, 1e-15, "cmr sigma_sq");

    let ret = compute_event_returns(
        &ev,
        &est,
        FactorModel::ConstantMean,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("cmr ret");

    // AR = [0.03, 0.00, 0.02], CAR = 0.05.
    assert_close(ret.abnormal_returns[0], 0.03, 1e-14, "ar0");
    assert_close(ret.abnormal_returns[1], 0.00, 1e-14, "ar1");
    assert_close(ret.abnormal_returns[2], 0.02, 1e-14, "ar2");
    assert_close(ret.car, 0.05, 1e-14, "car");

    // Exact forecast variance factors: C_tau = 1 + 1/10 = 1.1; C_CAR = 3 + 9/10 = 3.9.
    for &c in &ret.variance_factors {
        assert_close(c, 1.1, 1e-14, "cmr c_tau");
    }
    assert_close(ret.car_variance_factor, 3.9, 1e-13, "cmr c_car");
    let expected_scar = 0.05 / (expected_var.sqrt() * 3.9_f64.sqrt());
    assert_close(ret.scar, expected_scar, 1e-13, "cmr scar");
}

#[test]
fn analytical_market_adjusted_model_exact_formulas() {
    let n_days = 15;
    let mkt = vec![0.01; n_days];
    let mut r = vec![0.0_f64; n_days];
    // Estimation indices 1..=10: AR = R - Rm alternates -0.01 and +0.03 -> mean AR = 0.01, var = 10*(0.02^2)/9.
    for (idx, slot) in r.iter_mut().enumerate().take(11).skip(1) {
        *slot = if idx % 2 == 1 { 0.00 } else { 0.04 };
    }
    r[12] = 0.06; // AR = 0.05
    r[13] = 0.03; // AR = 0.02

    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: None,
        mkt_raw: Some(mkt),
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    let returns = ReturnPanel {
        security_ids: vec!["S0".to_string()],
        n_days,
        returns: r,
        matched_benchmarks: None,
        market_caps: None,
    };
    let ev = EventSpec {
        event_id: "MAM_0".to_string(),
        security_idx: 0,
        event_day_idx: 13,
        estimation_window: None,
        event_window: None,
        weight: None,
    };
    let est_win = EstimationWindow::new(-12, -3, 5);
    let ev_win = EventWindow::new(-1, 0, 1);

    let est = estimate_event_model(
        &ev,
        FactorModel::MarketAdjusted,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("mam est");
    assert!(est.betas.is_empty());
    let expected_var = 10.0 * 0.02 * 0.02 / 9.0;
    assert_close(est.sigma_sq, expected_var, 1e-15, "mam sigma_sq");

    let ret = compute_event_returns(
        &ev,
        &est,
        FactorModel::MarketAdjusted,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("mam ret");
    assert_close(ret.car, 0.07, 1e-14, "mam car");
    assert_close(ret.car_variance_factor, 2.0, 1e-15, "mam c_car");
    assert_close(ret.variance_factors[0], 1.0, 1e-15, "mam c_tau");
    let expected_scar = 0.07 / (expected_var.sqrt() * 2.0_f64.sqrt());
    assert_close(ret.scar, expected_scar, 1e-13, "mam scar");
}

#[test]
fn analytical_ff5_ff6_custom_ols_exact_recovery_with_orthogonal_noise() {
    // Construct M = 128 estimation rows with orthogonal ±1 Walsh/Hadamard columns for FF5 + UMD + residual!
    // Because bits 0..=6 are mutually orthogonal over 0..128, X'X = 128 * I_7, and residual e (bit 6)
    // is strictly orthogonal to intercept and every regressor, making beta_hat == beta_true and
    // sigma^2 == ||e||^2 / (128 - K) EXACTLY!
    let m = 128usize;
    let n_days = 140usize;
    let ev_day = 134usize;
    let true_alpha = 0.0005;
    let true_betas = [1.1, -0.4, 0.6, 0.3, -0.25, 0.15]; // mkt, smb, hml, rmw, cma, umd
    let rf = vec![0.0002; n_days];
    let mut mkt_ex = vec![0.0; n_days];
    let mut smb = vec![0.0; n_days];
    let mut hml = vec![0.0; n_days];
    let mut rmw = vec![0.0; n_days];
    let mut cma = vec![0.0; n_days];
    let mut umd = vec![0.0; n_days];
    let mut r_sec = vec![0.0; n_days];

    // Walsh bits 0..5 for the 6 factors, bit 6 for orthogonal noise!
    let walsh = |t: usize, bit: usize| -> f64 {
        if ((t >> bit) & 1) == 1 {
            1.0
        } else {
            -1.0
        }
    };

    for t in 0..n_days {
        let f_mkt = 0.01 * walsh(t, 0);
        let f_smb = 0.008 * walsh(t, 1);
        let f_hml = 0.007 * walsh(t, 2);
        let f_rmw = 0.006 * walsh(t, 3);
        let f_cma = 0.005 * walsh(t, 4);
        let f_umd = 0.009 * walsh(t, 5);
        let e_t = 0.004 * walsh(t, 6);

        mkt_ex[t] = f_mkt;
        smb[t] = f_smb;
        hml[t] = f_hml;
        rmw[t] = f_rmw;
        cma[t] = f_cma;
        umd[t] = f_umd;

        let expected_ex = true_alpha
            + true_betas[0] * f_mkt
            + true_betas[1] * f_smb
            + true_betas[2] * f_hml
            + true_betas[3] * f_rmw
            + true_betas[4] * f_cma
            + true_betas[5] * f_umd;
        // Inject exact +0.02 abnormal return on day 134 (event day).
        let ar = if t == ev_day { 0.02 } else { 0.0 };
        r_sec[t] = rf[t] + expected_ex + (if t < m { e_t } else { 0.0 }) + ar;
    }

    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: Some(rf),
        mkt_raw: None,
        mkt_excess: Some(mkt_ex.clone()),
        smb: Some(smb.clone()),
        hml: Some(hml),
        rmw: Some(rmw),
        cma: Some(cma),
        umd: Some(umd),
        custom_factors: vec![mkt_ex, smb],
    };
    let returns = ReturnPanel {
        security_ids: vec!["WALSH".to_string()],
        n_days,
        returns: r_sec,
        matched_benchmarks: None,
        market_caps: None,
    };
    let ev = EventSpec {
        event_id: "WALSH_EV".to_string(),
        security_idx: 0,
        event_day_idx: ev_day,
        estimation_window: None,
        event_window: None,
        weight: None,
    };
    // Estimation window: 0..128 -> [-134, -7].
    let est_win = EstimationWindow::new(-134, -7, 128);
    let ev_win = EventWindow::new(-1, 1, 1);

    // FF6 exact parameter & variance recovery.
    let est6 = estimate_event_model(
        &ev,
        FactorModel::FamaFrench6,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("ff6");
    assert_close(est6.betas[0], true_alpha, 1e-13, "ff6 alpha");
    for (j, &tb) in true_betas.iter().enumerate() {
        assert_close(est6.betas[j + 1], tb, 1e-12, &format!("ff6 beta[{j}]"));
    }
    let expected_sigma_sq = (128.0 * 0.004 * 0.004) / ((128 - 7) as f64);
    assert_close(est6.sigma_sq, expected_sigma_sq, 1e-14, "ff6 sigma_sq");

    let ret6 = compute_event_returns(
        &ev,
        &est6,
        FactorModel::FamaFrench6,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("ff6 ret");
    assert_close(ret6.car, 0.02, 1e-12, "ff6 exact CAR");

    // Check FF5 (where omitted orthogonal UMD adds to SSE) and Custom.
    let est5 = estimate_event_model(
        &ev,
        FactorModel::FamaFrench5,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("ff5");
    assert_close(est5.betas[0], true_alpha, 1e-13, "ff5 alpha");
    for (j, &tb) in true_betas[..5].iter().enumerate() {
        assert_close(est5.betas[j + 1], tb, 1e-12, &format!("ff5 beta[{j}]"));
    }
    let expected_sse5 = 128.0 * (0.004 * 0.004 + (true_betas[5] * 0.009).powi(2));
    assert_close(est5.sse, expected_sse5, 1e-14, "ff5 exact sse");

    let est_c = estimate_event_model(
        &ev,
        FactorModel::Custom {
            factor_count: 2,
            use_excess_returns: true,
        },
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("custom");
    assert_close(est_c.betas[1], true_betas[0], 1e-12, "custom mkt");
    assert_close(est_c.betas[2], true_betas[1], 1e-12, "custom smb");
}

#[test]
fn analytical_scar_sum_of_sar_vs_exact_covariance() {
    let (factors, returns, events) = build_synthetic_study(320, 4, 17, 0.0, 0.02, 1.0, |_| 290);
    let est_win = EstimationWindow::new(-250, -11, 60);
    let ev_win_multi = EventWindow::new(-3, 3, 1);
    let ev_win_single = EventWindow::new(0, 0, 1);

    let est = estimate_event_model(
        &events[0],
        FactorModel::MarketModel,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("est");

    // Multi-day SumOfSar matches (1 / sqrt(W)) * sum(SAR_tau) identically.
    let ret_sum = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        ev_win_multi,
        ScarMethod::SumOfSar,
        &returns,
        &factors,
    )
    .expect("sum_of_sar");
    let expected_csar =
        ret_sum.standardized_ar.iter().sum::<f64>() / (ev_win_multi.nominal_len() as f64).sqrt();
    assert_close(ret_sum.scar, expected_csar, 1e-14, "SumOfSar formula");

    // Single-day event window (W = 1): ExactCovariance and SumOfSar must be identical.
    let ret_1_ex = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        ev_win_single,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("single exact");
    let ret_1_sum = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        ev_win_single,
        ScarMethod::SumOfSar,
        &returns,
        &factors,
    )
    .expect("single sum");
    assert_close(ret_1_ex.scar, ret_1_sum.scar, 1e-14, "W=1 SCAR equivalence");
}

#[test]
fn analytical_patell_and_bmp_heterogeneous_estimation_lengths() {
    let (factors, returns, mut events) =
        build_synthetic_study(320, 4, 29, 0.0, 0.015, 1.0, |_| 280);
    // Assign heterogeneous estimation windows so M_i differs across events.
    let est_wins = [
        EstimationWindow::new(-250, -11, 20), // M=240
        EstimationWindow::new(-200, -11, 20), // M=190
        EstimationWindow::new(-120, -11, 20), // M=110
        EstimationWindow::new(-80, -11, 20),  // M=70
    ];
    let ev_win = EventWindow::new(-2, 2, 1);

    let mut ests = Vec::new();
    let mut rets = Vec::new();
    for (ev, &ew) in events.iter_mut().zip(est_wins.iter()) {
        ev.estimation_window = Some(ew);
        let e = estimate_event_model(ev, FactorModel::FamaFrench3, ew, &returns, &factors, None)
            .expect("est");
        let r = compute_event_returns(
            ev,
            &e,
            FactorModel::FamaFrench3,
            ev_win,
            ScarMethod::ExactCovariance,
            &returns,
            &factors,
        )
        .expect("ret");
        ests.push(e);
        rets.push(r);
    }

    // Verify Patell SumVariance formula.
    let p_sum = patell_z(&ests, &rets, PatellScaling::SumVariance).expect("p_sum");
    let num_sum: f64 = rets.iter().map(|r| r.scar).sum();
    let den_sum: f64 = ests
        .iter()
        .map(|e| (e.dof as f64) / ((e.dof - 2) as f64))
        .sum::<f64>()
        .sqrt();
    assert_close(
        p_sum.statistic,
        num_sum / den_sum,
        1e-13,
        "Patell SumVariance",
    );

    // Verify Patell UnitRescaled formula.
    let p_unit = patell_z(&ests, &rets, PatellScaling::UnitRescaled).expect("p_unit");
    let num_unit: f64 = ests
        .iter()
        .zip(rets.iter())
        .map(|(e, r)| r.scar * (((e.dof - 2) as f64) / (e.dof as f64)).sqrt())
        .sum();
    assert_close(
        p_unit.statistic,
        num_unit / 2.0,
        1e-13,
        "Patell UnitRescaled",
    );

    // Verify BMP raw vs DOF-rescaled.
    let bmp_raw = bmp_t(&rets, false).expect("bmp_raw");
    let raw_scars: Vec<f64> = rets.iter().map(|r| r.scar).collect();
    let m_raw = sample_moments(&raw_scars).expect("m_raw");
    assert_close(
        bmp_raw.statistic,
        2.0 * m_raw.mean / m_raw.std_dev,
        1e-13,
        "BMP raw",
    );

    let bmp_dof = bmp_t(&rets, true).expect("bmp_dof");
    let rescaled: Vec<f64> = rets
        .iter()
        .map(|r| r.scar_dof_rescaled.expect("rescaled"))
        .collect();
    let m_res = sample_moments(&rescaled).expect("m_res");
    assert_close(
        bmp_dof.statistic,
        2.0 * m_res.mean / m_res.std_dev,
        1e-13,
        "BMP DOF rescaled",
    );
}

#[test]
fn analytical_kolari_pynnonen_exact_hand_constructed_correlations() {
    // 3 events sharing identical 8-day estimation window [0..8) and 1-day event window [9..10).
    // Construct residuals via ConstantMean (K=1): residuals are demeaned returns!
    // v1 = [1, -1, 1, -1, 1, -1, 1, -1]
    // v2 = [1,  1,-1, -1, 1,  1,-1, -1]  (orthogonal to v1 -> rho_12 = 0)
    // v3 = v1 + v2 -> rho_13 = 1/sqrt(2), rho_23 = 1/sqrt(2)
    let n_days = 10;
    let v1 = [0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01];
    let v2 = [0.01, 0.01, -0.01, -0.01, 0.01, 0.01, -0.01, -0.01];
    let mut r_all = vec![0.0_f64; 3 * n_days];
    for t in 0..8 {
        r_all[t] = v1[t];
        r_all[n_days + t] = v2[t];
        r_all[2 * n_days + t] = v1[t] + v2[t];
    }
    // Event day 9 returns.
    r_all[9] = 0.03;
    r_all[n_days + 9] = 0.04;
    r_all[2 * n_days + 9] = 0.05;

    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: None,
        mkt_raw: None,
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    let returns = ReturnPanel {
        security_ids: vec!["A".into(), "B".into(), "C".into()],
        n_days,
        returns: r_all,
        matched_benchmarks: None,
        market_caps: None,
    };
    let events: Vec<EventSpec> = (0..3)
        .map(|i| EventSpec {
            event_id: format!("KP_{i}"),
            security_idx: i,
            event_day_idx: 9,
            estimation_window: None,
            event_window: None,
            weight: None,
        })
        .collect();

    let cfg = StudyConfig {
        model: FactorModel::ConstantMean,
        estimation_window: EstimationWindow::new(-9, -2, 6),
        event_window: EventWindow::new(0, 0, 1),
        compute_full_correlation_matrix: true,
        bhar_bootstrap_reps: 0,
        num_threads: Some(1),
        ..StudyConfig::default()
    };
    let rep = EventStudyEngine::new(cfg)
        .expect("eng")
        .run(&events, &returns, &factors)
        .expect("run");

    // Expected r_bar = (0 + 1/sqrt(2) + 1/sqrt(2)) / 3 = sqrt(2) / 3.
    let expected_r_bar = 2.0_f64.sqrt() / 3.0;
    let corr = &rep.parametric.correlation_summary;
    assert_close(corr.mean_correlation, expected_r_bar, 1e-13, "exact r_bar");
    let expected_vif = 1.0 + 2.0 * expected_r_bar;
    let expected_bmp_adj = ((1.0 - expected_r_bar) / expected_vif).sqrt();
    assert_close(corr.patell_vif, expected_vif, 1e-13, "exact patell_vif");
    assert_close(
        corr.bmp_adjustment_factor,
        expected_bmp_adj,
        1e-13,
        "exact bmp_adj",
    );

    let full = corr.full_matrix.as_ref().expect("full matrix");
    assert_close(full.get(0, 1).expect("01"), 0.0, 1e-14, "rho_01");
    assert_close(
        full.get(0, 2).expect("02"),
        1.0 / 2.0_f64.sqrt(),
        1e-14,
        "rho_02",
    );
    assert_close(
        full.get(1, 2).expect("12"),
        1.0 / 2.0_f64.sqrt(),
        1e-14,
        "rho_12",
    );
}

#[test]
fn analytical_corrado_rank_and_cowan_sign_with_ties() {
    // 2 events, 5 combined days (3 estimation + 2 event), with tied values.
    // Event 0: est=[-0.02, 0.01, 0.01], ev=[0.05, 0.06] -> sorted [-0.02, 0.01, 0.01, 0.05, 0.06]
    // mid-ranks: [1, 2.5, 2.5, 4, 5], T=5, (T+1)=6 -> U-0.5 = [-2/6, -0.5/6, -0.5/6, 1/6, 2/6]
    // Event 1: est=[-0.03, -0.01, 0.02], ev=[0.04, 0.07] -> ranks [1, 2, 3, 4, 5] -> U-0.5 = [-2/6, -1/6, 0, 1/6, 2/6]
    let n_days = 6;
    let r = vec![
        -0.02, 0.01, 0.01, 0.05, 0.06, 0.0, // E0 (event day = 4, est=[-4,-2], ev=[-1,0])
        -0.03, -0.01, 0.02, 0.04, 0.07, 0.0, // E1
    ];
    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: None,
        mkt_raw: Some(vec![0.0; n_days]),
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    let returns = ReturnPanel {
        security_ids: vec!["E0".into(), "E1".into()],
        n_days,
        returns: r,
        matched_benchmarks: None,
        market_caps: None,
    };
    let events = [
        EventSpec {
            event_id: "C0".into(),
            security_idx: 0,
            event_day_idx: 4,
            estimation_window: None,
            event_window: None,
            weight: None,
        },
        EventSpec {
            event_id: "C1".into(),
            security_idx: 1,
            event_day_idx: 4,
            estimation_window: None,
            event_window: None,
            weight: None,
        },
    ];
    let est_win = EstimationWindow::new(-4, -2, 2);
    let ev_win = EventWindow::new(-1, 0, 1);

    let est0 = estimate_event_model(
        &events[0],
        FactorModel::MarketAdjusted,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("e0");
    let est1 = estimate_event_model(
        &events[1],
        FactorModel::MarketAdjusted,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("e1");
    let ret0 = compute_event_returns(
        &events[0],
        &est0,
        FactorModel::MarketAdjusted,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("r0");
    let ret1 = compute_event_returns(
        &events[1],
        &est1,
        FactorModel::MarketAdjusted,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("r1");

    let ests = vec![est0, est1];
    let rets = vec![ret0, ret1];
    let corr = corrado_rank_test(&ests, &rets, ev_win, 1).expect("corrado");

    // u_tilde per relative day = (u0 + u1) / sqrt(2).
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let u_tilde = [
        (-2.0 / 6.0 - 2.0 / 6.0) * inv_s2,
        (-0.5 / 6.0 - 1.0 / 6.0) * inv_s2,
        (-0.5 / 6.0 + 0.0) * inv_s2,
        (1.0 / 6.0 + 1.0 / 6.0) * inv_s2,
        (2.0 / 6.0 + 2.0 / 6.0) * inv_s2,
    ];
    let s_u = (u_tilde.iter().map(|v| v * v).sum::<f64>() / 5.0).sqrt();
    let z_cum_expected = (u_tilde[3] + u_tilde[4]) / (2.0_f64.sqrt() * s_u);
    assert_close(corr.rank_std_dev, s_u, 1e-14, "corrado S(U)");
    assert_close(
        corr.cumulative.statistic,
        z_cum_expected,
        1e-13,
        "corrado Z_cum",
    );

    // Cowan generalized sign: est positives = 2/3 for E0, 1/3 for E1 -> p_hat = 0.5; ev CARs both > 0 -> w = 2.
    let cowan = cowan_generalized_sign_test(&ests, &rets, ev_win).expect("cowan");
    assert_close(
        cowan.estimation_positive_fraction,
        0.5,
        1e-14,
        "cowan p_hat",
    );
    assert_eq!(cowan.positive_count, 2);
    let expected_z_gsign = (2.0 - 1.0) / (2.0 * 0.5 * 0.5_f64).sqrt();
    assert_close(
        cowan.cumulative.statistic,
        expected_z_gsign,
        1e-14,
        "cowan Z",
    );
    assert_close(
        cowan.cumulative_exact_binomial_p,
        0.5,
        1e-14,
        "cowan exact binom p",
    );
}

#[test]
fn analytical_bhar_lbt_skewness_adjusted_t_exact() {
    let vals = [0.10, -0.05, 0.25, 0.02, 0.40];
    let events: Vec<_> = vals
        .iter()
        .enumerate()
        .map(|(i, &b)| eventstudy_core::BharEventResult {
            event_id: format!("B_{i}"),
            n_days: 5,
            firm_gross_return: 1.0 + b,
            benchmark_gross_return: 1.0,
            bhar: b,
        })
        .collect();
    let summary = bhar_skewness_adjusted_summary(events, 0, 0.25, 1, 1).expect("bhar");

    let n = 5.0_f64;
    let mean = vals.iter().sum::<f64>() / n;
    let m2: f64 = vals.iter().map(|&x| (x - mean).powi(2)).sum();
    let m3: f64 = vals.iter().map(|&x| (x - mean).powi(3)).sum();
    let sd = (m2 / (n - 1.0)).sqrt();
    let s = mean / sd;
    let gamma = m3 / (n * sd.powi(3));
    let expected_t0 = n.sqrt() * s;
    let expected_tsa = n.sqrt() * (s + (1.0 / 3.0) * gamma * s * s + gamma / (6.0 * n));

    assert_close(summary.mean_bhar, mean, 1e-15, "bhar mean");
    assert_close(summary.median_bhar, 0.10, 1e-15, "bhar median");
    assert_close(summary.std_bhar, sd, 1e-14, "bhar sd");
    assert_close(summary.skewness, gamma, 1e-14, "bhar skew");
    assert_close(summary.t_unadjusted, expected_t0, 1e-14, "bhar t0");
    assert_close(
        summary.t_skewness_adjusted,
        expected_tsa,
        1e-14,
        "bhar t_sa",
    );
}

#[test]
fn analytical_calendar_time_ew_vw_wls_and_newey_west_exact() {
    // 6 calendar days, 2 events active on all days [0..=5] under ConstantMean (Z = 1_{6x1}).
    // For ConstantMean (K=1), WLS with omega_t gives exact closed-form alpha_hat = sum(omega_t y_t) / sum(omega_t)!
    let n_days = 6;
    let r = vec![
        0.01, 0.03, -0.01, 0.02, 0.00, 0.04, // sec 0 (weight 1.0)
        0.03, 0.01, 0.03, 0.00, 0.02, 0.02, // sec 1 (weight 3.0)
    ];
    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: None,
        mkt_raw: None,
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    let returns = ReturnPanel {
        security_ids: vec!["S0".into(), "S1".into()],
        n_days,
        returns: r.clone(),
        matched_benchmarks: None,
        market_caps: None,
    };
    // Make sec 0 active days [0..=5], sec 1 active days [0..=3] so N_t varies (2,2,2,2,1,1)!
    let events = vec![
        EventSpec {
            event_id: "E0".into(),
            security_idx: 0,
            event_day_idx: 0,
            estimation_window: None,
            event_window: None,
            weight: Some(1.0),
        },
        EventSpec {
            event_id: "E1".into(),
            security_idx: 1,
            event_day_idx: 0,
            estimation_window: None,
            event_window: None,
            weight: Some(3.0),
        },
    ];
    // Give sec 1 NaN on days 4, 5 by modifying returns in a second panel for varying N_t.
    let mut r_var = r;
    r_var[n_days + 4] = f64::NAN;
    r_var[n_days + 5] = f64::NAN;
    let returns_var = ReturnPanel {
        security_ids: vec!["S0".into(), "S1".into()],
        n_days,
        returns: r_var,
        matched_benchmarks: None,
        market_caps: None,
    };

    // EW + WlsCount + NeweyWest(max_lag = 1).
    let cfg = CalendarTimeConfig {
        model: FactorModel::ConstantMean,
        holding_window: EventWindow::new(0, 5, 1),
        weighting: PortfolioWeighting::EqualWeighted,
        regression: CalendarTimeRegression::WlsCount,
        covariance: CovarianceEstimator::NeweyWest { max_lag: Some(1) },
        min_active_firms: 1,
        qr_rank_tol: None,
    };
    let res = run_calendar_time_alpha(&events, &returns_var, &factors, &cfg).expect("ctpa");
    // Portfolio returns: [0.02, 0.02, 0.01, 0.01, 0.00, 0.04], counts = [2, 2, 2, 2, 1, 1].
    let y = [0.02, 0.02, 0.01, 0.01, 0.00, 0.04];
    let w = [2.0, 2.0, 2.0, 2.0, 1.0, 1.0];
    let sum_w: f64 = w.iter().sum(); // 10.0
    let alpha_expected = y
        .iter()
        .zip(w.iter())
        .map(|(&yi, &wi)| wi * yi)
        .sum::<f64>()
        / sum_w;
    assert_close(res.alpha, alpha_expected, 1e-14, "CTPA WLS alpha");

    // Exact Newey-West variance for K=1, L=1 (Bartlett weight 1 - 1/2 = 0.5).
    // g_t = w_t * (y_t - alpha).
    let g: Vec<f64> = y
        .iter()
        .zip(w.iter())
        .map(|(&yi, &wi)| wi * (yi - alpha_expected))
        .collect();
    let lag0: f64 = g.iter().map(|&gt| gt * gt).sum();
    let lag1: f64 = (1..6).map(|t| g[t] * g[t - 1]).sum();
    let s_1 = lag0 + 0.5 * (2.0 * lag1);
    let expected_var = (6.0 / 5.0) * s_1 / (sum_w * sum_w);
    assert_close(
        res.alpha_std_error,
        expected_var.sqrt(),
        1e-13,
        "CTPA NW SE",
    );

    // VW on full panel (weights 1.0 and 3.0).
    let mut cfg_vw = cfg;
    cfg_vw.weighting = PortfolioWeighting::ValueWeighted;
    cfg_vw.regression = CalendarTimeRegression::Ols;
    cfg_vw.covariance = CovarianceEstimator::Classical;
    let periods = build_calendar_time_portfolio(&events, &returns, &factors, &cfg_vw).expect("vw");
    assert_close(
        periods[0].portfolio_return,
        (1.0 * 0.01 + 3.0 * 0.03) / 4.0,
        1e-14,
        "VW day 0",
    );
}

#[test]
fn analytical_special_functions_closed_forms() {
    // Student-t df=3 exact analytical CDF/two-sided p:
    // p(t, 3) = 1 - (2/pi) * (|t|*sqrt(3)/(3 + t^2) + atan(|t|/sqrt(3)))
    for &t in &[0.0, 0.5, 1.75, 4.2] {
        let p_act = student_t_two_sided_p(t, 3.0).expect("t df=3");
        let a = t.abs();
        let s3 = 3.0_f64.sqrt();
        let p_exp = 1.0 - (2.0 / PI) * (a * s3 / (3.0 + t * t) + (a / s3).atan());
        assert_close(p_act, p_exp, 1e-14, &format!("student_t df=3 t={t}"));
    }

    // erfc(x) + erfc(-x) == 2 and normal_cdf(-z) = 1 - normal_cdf(z).
    for &z in &[0.1, 0.46875, 1.5, 3.9, 6.0] {
        assert_close(erfc(z) + erfc(-z), 2.0, 1e-14, "erfc symmetry");
        assert_close(
            normal_cdf(z) + normal_cdf(-z),
            1.0,
            1e-14,
            "normal_cdf symmetry",
        );
    }

    // binomial_cdf symmetry: P(W <= k | n, p) == 1 - P(W <= n - k - 1 | n, 1 - p).
    let b1 = binomial_cdf(3, 10, 0.35).expect("b1");
    let b2 = 1.0 - binomial_cdf(6, 10, 0.65).expect("b2");
    assert_close(b1, b2, 1e-13, "binomial symmetry");
}

// ===========================================================================
// 2. Finite-Difference Verification of Analytical Gradients / Hessians / Jacobians
// ===========================================================================

#[test]
fn finite_diff_ols_objective_gradient_and_hessian() {
    let (factors, returns, events) = build_synthetic_study(180, 1, 55, 0.0, 0.0, 1.0, |_| 160);
    let est_win = EstimationWindow::new(-140, -11, 60);
    let est = estimate_event_model(
        &events[0],
        FactorModel::FamaFrench5,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("ols");

    // Reconstruct X (M x K) and y (M) for the exact estimation indices.
    let m = est.n_est;
    let k = 6usize;
    let rf = factors.rf.as_ref().expect("rf");
    let mkt = factors.mkt_excess.as_ref().expect("mkt");
    let smb = factors.smb.as_ref().expect("smb");
    let hml = factors.hml.as_ref().expect("hml");
    let rmw = factors.rmw.as_ref().expect("rmw");
    let cma = factors.cma.as_ref().expect("cma");
    let sec_row = returns.security_row(0).expect("row");

    let mut x_rows = Vec::with_capacity(m);
    let mut y_vec = Vec::with_capacity(m);
    for &t in &est.est_calendar_indices {
        x_rows.push([1.0, mkt[t], smb[t], hml[t], rmw[t], cma[t]]);
        y_vec.push(sec_row[t] - rf[t]);
    }

    let loss = |theta: &[f64]| -> f64 {
        let mut sse = 0.0_f64;
        for (row, &yv) in x_rows.iter().zip(y_vec.iter()) {
            let pred: f64 = row.iter().zip(theta.iter()).map(|(&a, &b)| a * b).sum();
            let r = yv - pred;
            sse += r * r;
        }
        0.5 * sse
    };

    // 2a. Finite-difference gradient at theta_hat must be 0.
    let h = 1e-6;
    for j in 0..k {
        let mut tp = est.betas.clone();
        let mut tm = est.betas.clone();
        tp[j] += h;
        tm[j] -= h;
        let fd_grad = (loss(&tp) - loss(&tm)) / (2.0 * h);
        assert_close(fd_grad, 0.0, 1e-10, &format!("grad at opt[{j}]"));
    }

    // 2b. Finite-difference gradient at off-optimum theta0 matches analytical -X'(y - X theta0).
    let theta0 = [0.001, 0.9, 0.2, -0.1, 0.05, 0.15];
    let mut ana_grad = [0.0_f64; 6];
    for (row, &yv) in x_rows.iter().zip(y_vec.iter()) {
        let pred: f64 = row.iter().zip(theta0.iter()).map(|(&a, &b)| a * b).sum();
        let res = yv - pred;
        for j in 0..k {
            ana_grad[j] -= row[j] * res;
        }
    }
    for j in 0..k {
        let mut tp = theta0;
        let mut tm = theta0;
        tp[j] += h;
        tm[j] -= h;
        let fd_grad = (loss(&tp) - loss(&tm)) / (2.0 * h);
        assert_close(fd_grad, ana_grad[j], 1e-8, &format!("off-opt grad[{j}]"));
    }

    // 2c. Finite-difference Hessian matches analytical X'X, and its inverse matches est.xtx_inv.
    // Because OLS loss is quadratic, second-order finite differences have zero truncation error.
    let hh = 1e-2;
    let mut hess_data = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in i..k {
            let val = if i == j {
                let mut tp = theta0;
                let mut tm = theta0;
                tp[i] += hh;
                tm[i] -= hh;
                (loss(&tp) - 2.0 * loss(&theta0) + loss(&tm)) / (hh * hh)
            } else {
                let mut tpp = theta0;
                let mut tpm = theta0;
                let mut tmp = theta0;
                let mut tmm = theta0;
                tpp[i] += hh;
                tpp[j] += hh;
                tpm[i] += hh;
                tpm[j] -= hh;
                tmp[i] -= hh;
                tmp[j] += hh;
                tmm[i] -= hh;
                tmm[j] -= hh;
                (loss(&tpp) - loss(&tpm) - loss(&tmp) + loss(&tmm)) / (4.0 * hh * hh)
            };
            hess_data[i * k + j] = val;
            hess_data[j * k + i] = val;
        }
    }
    let hess = Matrix::from_row_major(k, k, hess_data).expect("hess");
    let prod = matmul(&hess, &est.xtx_inv).expect("H * (X'X)^-1");
    for i in 0..k {
        for j in 0..k {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(
                prod.get(i, j).expect("p"),
                expected,
                1e-6,
                &format!("FD Hessian * xtx_inv[{i},{j}]"),
            );
        }
    }
}

#[test]
fn finite_diff_wls_calendar_time_gradient_and_hessian() {
    let (factors, returns, events) =
        build_synthetic_study(200, 12, 71, 0.1, 0.002, 1.0, |i| 40 + (i % 6) * 20);
    let cfg = CalendarTimeConfig {
        model: FactorModel::FamaFrench3,
        holding_window: EventWindow::new(0, 15, 1),
        weighting: PortfolioWeighting::EqualWeighted,
        regression: CalendarTimeRegression::WlsCount,
        covariance: CovarianceEstimator::Classical,
        min_active_firms: 1,
        qr_rank_tol: None,
    };
    let ct = run_calendar_time_alpha(&events, &returns, &factors, &cfg).expect("ct");
    let mkt = factors.mkt_excess.as_ref().expect("m");
    let smb = factors.smb.as_ref().expect("s");
    let hml = factors.hml.as_ref().expect("h");

    let wls_loss = |theta: &[f64]| -> f64 {
        let mut sum = 0.0;
        for p in &ct.periods {
            let t = p.calendar_day_idx;
            let omega = p.active_firms as f64;
            let pred = theta[0] + theta[1] * mkt[t] + theta[2] * smb[t] + theta[3] * hml[t];
            let r = p.excess_return - pred;
            sum += omega * r * r;
        }
        0.5 * sum
    };

    let h = 1e-6;
    for j in 0..4 {
        let mut tp = ct.coefficients.clone();
        let mut tm = ct.coefficients.clone();
        tp[j] += h;
        tm[j] -= h;
        let grad = (wls_loss(&tp) - wls_loss(&tm)) / (2.0 * h);
        assert_close(grad, 0.0, 1e-10, &format!("WLS grad at opt[{j}]"));
    }

    // Verify Classical SE^2 = sigma^2 * (Hessian^-1)_{0,0}.
    let hh = 1e-4;
    let theta0 = &ct.coefficients;
    let mut hess_data = vec![0.0_f64; 16];
    for i in 0..4 {
        for j in i..4 {
            let mut tpp = theta0.clone();
            let mut tpm = theta0.clone();
            let mut tmp = theta0.clone();
            let mut tmm = theta0.clone();
            tpp[i] += hh;
            tpp[j] += hh;
            tpm[i] += hh;
            tpm[j] -= hh;
            tmp[i] -= hh;
            tmp[j] += hh;
            tmm[i] -= hh;
            tmm[j] -= hh;
            let v = (wls_loss(&tpp) - wls_loss(&tpm) - wls_loss(&tmp) + wls_loss(&tmm))
                / (4.0 * hh * hh);
            hess_data[i * 4 + j] = v;
            hess_data[j * 4 + i] = v;
        }
    }
    let hess = Matrix::from_row_major(4, 4, hess_data).expect("hess");
    let e0 = [1.0, 0.0, 0.0, 0.0];
    let col0 = lu_solve(&hess, &e0).expect("lu");
    // Under Classical covariance, cov = sigma^2 * (Z'WZ)^-1, so cov[0,0] / col0[0] == sigma^2.
    let ratio_actual = ct.covariance_matrix.get(0, 0).expect("c00") / col0[0];
    // Reconstruct sigma^2 = (2 * wls_loss(theta_hat)) / dof.
    let sigma_sq = (2.0 * wls_loss(theta0)) / (ct.dof as f64);
    assert_close(ratio_actual, sigma_sq, 1e-8, "WLS Hessian vs cov");
}

#[test]
fn finite_diff_distribution_cdfs_and_incomplete_beta_derivatives() {
    let h = 1e-6;
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();

    // 1. d/dz Phi(z) == phi(z) and d/dp Phi^{-1}(p) == 1 / phi(Phi^{-1}(p)).
    for &z in &[-2.5, -0.7, 0.0, 1.2, 2.8] {
        let fd = (normal_cdf(z + h) - normal_cdf(z - h)) / (2.0 * h);
        let pdf = inv_sqrt_2pi * (-0.5 * z * z).exp();
        assert_close(fd, pdf, 1e-10, &format!("d/dz Phi({z})"));
    }
    for &p in &[0.05, 0.25, 0.5, 0.85, 0.975] {
        let z = normal_inv_cdf(p).expect("inv");
        let fd =
            (normal_inv_cdf(p + h).expect("ip") - normal_inv_cdf(p - h).expect("im")) / (2.0 * h);
        let expected = 1.0 / (inv_sqrt_2pi * (-0.5 * z * z).exp());
        assert_close(fd, expected, 1e-8, &format!("d/dp Phi^-1({p})"));
    }

    // 2. d/dt F_t(t; df) == Student-t PDF.
    for &(t, df, step) in &[
        (0.0, 5.0, 1e-4),
        (0.25, 5.0, 1e-5),
        (1.3, 5.0, 1e-5),
        (-2.1, 12.0, 1e-5),
        (0.8, 30.0, 1e-5),
    ] {
        let fd = (student_t_cdf(t + step, df).expect("tp")
            - student_t_cdf(t - step, df).expect("tm"))
            / (2.0 * step);
        let ln_c = ln_gamma(0.5 * (df + 1.0)).expect("g1")
            - ln_gamma(0.5 * df).expect("g2")
            - 0.5 * (df * PI).ln();
        let pdf = (ln_c - 0.5 * (df + 1.0) * (t * t / df).ln_1p()).exp();
        let tol = if t == 0.0 { 1e-7 } else { 1e-10 };
        assert_close(fd, pdf, tol, &format!("d/dt t_cdf({t}, {df})"));
    }

    // 3. d/dx I_x(a, b) == x^(a-1) (1-x)^(b-1) / B(a, b).
    let hb = 1e-5;
    for &(x, a, b) in &[(0.2, 2.5, 4.0), (0.65, 3.0, 2.0), (0.5, 0.7, 0.9)] {
        let fd = (regularized_incomplete_beta(x + hb, a, b).expect("bp")
            - regularized_incomplete_beta(x - hb, a, b).expect("bm"))
            / (2.0 * hb);
        let ln_beta =
            ln_gamma(a).expect("ga") + ln_gamma(b).expect("gb") - ln_gamma(a + b).expect("gab");
        let pdf = ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - ln_beta).exp();
        assert_close(fd, pdf, 1e-9, &format!("d/dx I_{x}({a},{b})"));
    }
}

#[test]
fn finite_diff_car_and_bhar_jacobians_wrt_returns() {
    let (factors, mut returns, events) = build_synthetic_study(160, 1, 88, 0.0, 0.01, 1.0, |_| 140);
    let est_win = EstimationWindow::new(-130, -11, 60);
    let ev_win = EventWindow::new(-1, 1, 1);

    let est = estimate_event_model(
        &events[0],
        FactorModel::MarketModel,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("est");

    // Perturb event-window day 140 (tau = 0) by ±h and verify d(CAR)/dR = 1 and d(BHAR)/dR = prod_{u != tau}(1 + R_u).
    let base_ret = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("base_ret");
    let r_m1 = base_ret.realized_returns[0];
    let r_p1 = base_ret.realized_returns[2];
    let expected_dbhar_dr0 = (1.0 + r_m1) * (1.0 + r_p1);

    let h = 1e-7;
    let orig_r0 = returns.get_return(0, 140).expect("r0");

    returns.returns[140] = orig_r0 + h;
    let ret_p = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("ret_p");
    let bhar_p = compute_bhar(
        &events,
        std::slice::from_ref(&ret_p),
        BharBenchmark::ModelExpected,
        &returns,
    )
    .expect("bhar_p");

    returns.returns[140] = orig_r0 - h;
    let ret_m = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("ret_m");
    let bhar_m = compute_bhar(
        &events,
        std::slice::from_ref(&ret_m),
        BharBenchmark::ModelExpected,
        &returns,
    )
    .expect("bhar_m");

    let fd_dcar = (ret_p.car - ret_m.car) / (2.0 * h);
    let fd_dbhar = (bhar_p[0].bhar - bhar_m[0].bhar) / (2.0 * h);
    assert_close(fd_dcar, 1.0, 1e-9, "d(CAR)/d(R_0)");
    assert_close(fd_dbhar, expected_dbhar_dr0, 1e-8, "d(BHAR)/d(R_0)");
}

// ===========================================================================
// 3. Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ===========================================================================

#[test]
fn monte_carlo_ols_unbiasedness_and_95pct_ci_coverage() {
    let reps = 400usize;
    let m = 120usize;
    let k = 4usize; // FF3: intercept + 3 factors
    let true_beta = [0.0003, 1.10, -0.35, 0.45];
    let true_sigma = 0.015;
    let true_sigma_sq = true_sigma * true_sigma;
    // Exact two-sided critical value t_{0.975, df = 116} verified via student_t_two_sided_p.
    let df = (m - k) as f64;
    // Binary search t_crit such that student_t_two_sided_p(t_crit, df) == 0.05.
    let (mut lo, mut hi) = (1.5_f64, 2.5_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if student_t_two_sided_p(mid, df).expect("p") > 0.05 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t_crit = 0.5 * (lo + hi);

    let mut rng = Xoshiro256PlusPlus::from_seed(9001);
    let mut beta_sums = [0.0_f64; 4];
    let mut sigma_sq_sum = 0.0_f64;
    let mut covered = [0usize; 4];

    for _ in 0..reps {
        let mut x_data = Vec::with_capacity(m * k);
        let mut y = Vec::with_capacity(m);
        for _ in 0..m {
            let f1 = 0.011 * rng.next_normal();
            let f2 = 0.006 * rng.next_normal();
            let f3 = 0.006 * rng.next_normal();
            let row = [1.0, f1, f2, f3];
            x_data.extend_from_slice(&row);
            let y_val =
                dot_compensated(&row, &true_beta).expect("dot") + true_sigma * rng.next_normal();
            y.push(y_val);
        }
        let x = Matrix::from_row_major(m, k, x_data).expect("x");
        let sol = solve_ols_qr(&x, &y, None).expect("sol");
        sigma_sq_sum += sol.sigma_sq;
        for j in 0..k {
            beta_sums[j] += sol.coefficients[j];
            let se = (sol.sigma_sq * sol.xtx_inv.get(j, j).expect("xx")).sqrt();
            if (sol.coefficients[j] - true_beta[j]).abs() <= t_crit * se {
                covered[j] += 1;
            }
        }
    }

    let rf = reps as f64;
    for j in 0..k {
        let mean_b = beta_sums[j] / rf;
        let tol = if j == 0 { 0.0005 } else { 0.04 };
        assert_close(
            mean_b,
            true_beta[j],
            tol,
            &format!("MC beta[{j}] unbiasedness"),
        );
        let cov_rate = (covered[j] as f64) / rf;
        assert!(
            (0.90..=0.99).contains(&cov_rate),
            "95% CI coverage for beta[{j}] out of bounds: {cov_rate:.3}"
        );
    }
    let mean_s2 = sigma_sq_sum / rf;
    assert!(
        (mean_s2 - true_sigma_sq).abs() / true_sigma_sq < 0.05,
        "MC sigma_sq biased: {mean_s2} vs {true_sigma_sq}"
    );
}

#[test]
fn monte_carlo_event_induced_variance_bmp_vs_patell_and_kp_calibration() {
    // Under H_0 with event-induced variance c = 4.0 and rho = 0,
    // Patell Z severely over-rejects (> 20%), whereas BMP t maintains ~5% size!
    let trials = 120usize;
    let mut patell_reject = 0usize;
    let mut bmp_reject = 0usize;
    let mut car_sum = 0.0_f64;

    let cfg = StudyConfig {
        model: FactorModel::MarketModel,
        estimation_window: EstimationWindow::new(-120, -11, 60),
        event_window: EventWindow::new(0, 0, 1),
        bhar_bootstrap_reps: 0,
        num_threads: Some(1),
        ..StudyConfig::default()
    };
    let engine = EventStudyEngine::new(cfg).expect("eng");

    for r in 0..trials {
        let (factors, panel, events) =
            build_synthetic_study(140, 25, 10_000 + (r as u64), 0.0, 0.0, 4.0, |_| 130);
        let rep = engine.run(&events, &panel, &factors).expect("run");
        car_sum += rep.caar;
        if rep.parametric.patell_z.p_value < 0.05 {
            patell_reject += 1;
        }
        if rep.parametric.bmp_t.p_value < 0.05 {
            bmp_reject += 1;
        }
    }

    let patell_rate = (patell_reject as f64) / (trials as f64);
    let bmp_rate = (bmp_reject as f64) / (trials as f64);
    assert!(
        patell_rate > 0.20,
        "Patell expected to over-reject under 4x event variance, got {patell_rate:.3}"
    );
    assert!(
        bmp_rate < 0.12,
        "BMP expected to control size under 4x event variance, got {bmp_rate:.3}"
    );
    assert!(
        (car_sum / (trials as f64)).abs() < 0.002,
        "CAAR under H0 should be centered near 0"
    );

    // Under clustered H_0 with rho = 0.35 and shared event day, KP-BMP shrinks inflated |t_BMP|.
    let mut kp_smaller_count = 0usize;
    let kp_trials = 40usize;
    for r in 0..kp_trials {
        let (factors, panel, events) =
            build_synthetic_study(140, 30, 20_000 + (r as u64), 0.35, 0.0, 1.0, |_| 130);
        let rep = engine.run(&events, &panel, &factors).expect("run");
        if rep.parametric.kp_bmp_t.statistic.abs() < rep.parametric.bmp_t.statistic.abs() {
            kp_smaller_count += 1;
        }
    }
    assert_eq!(
        kp_smaller_count, kp_trials,
        "positive r_bar must deflate |t_BMP| in every clustered trial"
    );
}

#[test]
fn monte_carlo_power_under_alternative_and_caar_unbiasedness() {
    let trials = 60usize;
    let true_shock = -0.025;
    let mut caar_sum = 0.0;
    let mut kp_reject = 0usize;
    let mut corrado_reject = 0usize;
    let mut cowan_reject = 0usize;

    let cfg = StudyConfig {
        model: FactorModel::FamaFrench5,
        estimation_window: EstimationWindow::new(-140, -11, 60),
        event_window: EventWindow::new(0, 0, 1),
        bhar_bootstrap_reps: 0,
        num_threads: Some(2),
        ..StudyConfig::default()
    };
    let engine = EventStudyEngine::new(cfg).expect("eng");

    for r in 0..trials {
        let (factors, panel, events) =
            build_synthetic_study(160, 30, 30_000 + (r as u64), 0.10, true_shock, 1.0, |_| 150);
        let rep = engine.run(&events, &panel, &factors).expect("run");
        caar_sum += rep.caar;
        if rep.parametric.kp_bmp_t.p_value < 0.05 && rep.caar < 0.0 {
            kp_reject += 1;
        }
        if rep.nonparametric.corrado_rank.cumulative.p_value < 0.05
            && rep.nonparametric.corrado_rank.cumulative.statistic < 0.0
        {
            corrado_reject += 1;
        }
        if rep.nonparametric.cowan_gsign.cumulative.p_value < 0.05
            && rep.nonparametric.cowan_gsign.cumulative.statistic < 0.0
        {
            cowan_reject += 1;
        }
    }

    let mean_caar = caar_sum / (trials as f64);
    assert_close(mean_caar, true_shock, 0.004, "MC CAAR unbiasedness");
    assert!(
        kp_reject >= 45 && corrado_reject >= 40 && cowan_reject >= 35,
        "expected high detection power: kp={kp_reject}, corrado={corrado_reject}, cowan={cowan_reject}"
    );
}

// ===========================================================================
// 4. Numerical Invariance Tests (Scaling, Permutation, Parallelism, Basis)
// ===========================================================================

#[test]
fn invariance_return_and_factor_scaling_by_100x() {
    let (factors, panel, events) =
        build_synthetic_study(260, 20, 41, 0.2, 0.02, 1.0, |i| 230 + (i % 4) * 2);

    let scale = 100.0;
    let scale_opt =
        |opt: &Option<Vec<f64>>| opt.as_ref().map(|v| v.iter().map(|&x| x * scale).collect());
    let factors_100 = FactorPanel {
        dates: factors.dates.clone(),
        rf: scale_opt(&factors.rf),
        mkt_raw: scale_opt(&factors.mkt_raw),
        mkt_excess: scale_opt(&factors.mkt_excess),
        smb: scale_opt(&factors.smb),
        hml: scale_opt(&factors.hml),
        rmw: scale_opt(&factors.rmw),
        cma: scale_opt(&factors.cma),
        umd: scale_opt(&factors.umd),
        custom_factors: Vec::new(),
    };
    let panel_100 = ReturnPanel {
        security_ids: panel.security_ids.clone(),
        n_days: panel.n_days,
        returns: panel.returns.iter().map(|&x| x * scale).collect(),
        matched_benchmarks: None,
        market_caps: panel.market_caps.clone(),
    };

    let cfg = StudyConfig {
        model: FactorModel::FamaFrench5,
        estimation_window: EstimationWindow::new(-200, -11, 60),
        event_window: EventWindow::new(-3, 3, 1),
        bhar_bootstrap_reps: 0,
        num_threads: Some(2),
        ..StudyConfig::default()
    };
    let ct_cfg = CalendarTimeConfig {
        model: FactorModel::FamaFrench5,
        holding_window: EventWindow::new(-3, 3, 1),
        min_active_firms: 1,
        ..CalendarTimeConfig::default()
    };
    let eng = EventStudyEngine::new(cfg)
        .expect("eng")
        .with_calendar_time(ct_cfg);
    let r1 = eng.run(&events, &panel, &factors).expect("r1");
    let r100 = eng.run(&events, &panel_100, &factors_100).expect("r100");

    assert_close(r100.caar, r1.caar * scale, 1e-11, "scaled caar");
    assert_close(
        r100.parametric.cross_sectional_t.statistic,
        r1.parametric.cross_sectional_t.statistic,
        1e-11,
        "scaled cs_t",
    );
    assert_close(
        r100.parametric.patell_z.statistic,
        r1.parametric.patell_z.statistic,
        1e-11,
        "scaled patell_z",
    );
    assert_close(
        r100.parametric.bmp_t.statistic,
        r1.parametric.bmp_t.statistic,
        1e-11,
        "scaled bmp_t",
    );
    assert_close(
        r100.parametric.kp_bmp_t.statistic,
        r1.parametric.kp_bmp_t.statistic,
        1e-11,
        "scaled kp_bmp_t",
    );
    assert_close(
        r100.nonparametric.corrado_rank.cumulative.statistic,
        r1.nonparametric.corrado_rank.cumulative.statistic,
        1e-11,
        "scaled corrado",
    );
    assert_close(
        r100.nonparametric.cowan_gsign.cumulative.statistic,
        r1.nonparametric.cowan_gsign.cumulative.statistic,
        1e-12,
        "scaled cowan",
    );
    let ct1 = r1.calendar_time.as_ref().expect("ct1");
    let ct100 = r100.calendar_time.as_ref().expect("ct100");
    assert_close(ct100.alpha, ct1.alpha * scale, 1e-11, "scaled CTPA alpha");
    assert_close(
        ct100.alpha_test.statistic,
        ct1.alpha_test.statistic,
        1e-10,
        "scaled CTPA t",
    );
}

#[test]
fn invariance_event_and_security_row_permutation() {
    let (factors, panel, events) =
        build_synthetic_study(260, 24, 52, 0.25, 0.018, 1.0, |i| 225 + (i % 4) * 3);

    let cfg = StudyConfig {
        model: FactorModel::FamaFrench5,
        estimation_window: EstimationWindow::new(-200, -11, 60),
        event_window: EventWindow::new(-4, 4, 1),
        bhar_bootstrap_reps: 0,
        num_threads: Some(2),
        ..StudyConfig::default()
    };
    let ct_cfg = CalendarTimeConfig {
        model: FactorModel::FamaFrench5,
        holding_window: EventWindow::new(-4, 4, 1),
        min_active_firms: 1,
        ..CalendarTimeConfig::default()
    };
    let eng = EventStudyEngine::new(cfg)
        .expect("eng")
        .with_calendar_time(ct_cfg);
    let rep_orig = eng.run(&events, &panel, &factors).expect("orig");

    // Reverse events order and permute security rows cyclically by +7.
    let n_sec = panel.n_securities();
    let n_days = panel.n_days;
    let mut perm_ids = Vec::with_capacity(n_sec);
    let mut perm_ret = vec![0.0_f64; n_sec * n_days];
    let mut new_sec_idx = vec![0usize; n_sec];
    for new_i in 0..n_sec {
        let old_i = (new_i * 7 + 3) % n_sec;
        new_sec_idx[old_i] = new_i;
        perm_ids.push(panel.security_ids[old_i].clone());
        perm_ret[new_i * n_days..(new_i + 1) * n_days]
            .copy_from_slice(&panel.returns[old_i * n_days..(old_i + 1) * n_days]);
    }
    let perm_panel = ReturnPanel {
        security_ids: perm_ids,
        n_days,
        returns: perm_ret,
        matched_benchmarks: None,
        market_caps: None,
    };
    let mut perm_events: Vec<EventSpec> = events
        .iter()
        .rev()
        .map(|ev| {
            let mut e = ev.clone();
            e.security_idx = new_sec_idx[ev.security_idx];
            e
        })
        .collect();
    // Further scramble events with deterministic swaps.
    for i in (0..perm_events.len()).step_by(3) {
        if i + 1 < perm_events.len() {
            perm_events.swap(i, i + 1);
        }
    }

    let rep_perm = eng.run(&perm_events, &perm_panel, &factors).expect("perm");
    assert_close(rep_perm.caar, rep_orig.caar, 1e-14, "perm caar");
    assert_close(
        rep_perm.parametric.patell_z.statistic,
        rep_orig.parametric.patell_z.statistic,
        1e-14,
        "perm patell",
    );
    assert_close(
        rep_perm.parametric.bmp_t.statistic,
        rep_orig.parametric.bmp_t.statistic,
        1e-14,
        "perm bmp",
    );
    assert_close(
        rep_perm.parametric.kp_patell_z.statistic,
        rep_orig.parametric.kp_patell_z.statistic,
        1e-13,
        "perm kp_patell",
    );
    assert_close(
        rep_perm.parametric.kp_bmp_t.statistic,
        rep_orig.parametric.kp_bmp_t.statistic,
        1e-13,
        "perm kp_bmp",
    );
    assert_close(
        rep_perm.nonparametric.corrado_rank.cumulative.statistic,
        rep_orig.nonparametric.corrado_rank.cumulative.statistic,
        1e-13,
        "perm corrado",
    );
    assert_close(
        rep_perm.nonparametric.cowan_gsign.cumulative.statistic,
        rep_orig.nonparametric.cowan_gsign.cumulative.statistic,
        1e-14,
        "perm cowan",
    );
    assert_close(
        rep_perm.bhar.t_skewness_adjusted,
        rep_orig.bhar.t_skewness_adjusted,
        1e-14,
        "perm bhar t_sa",
    );
    assert_close(
        rep_perm.calendar_time.as_ref().expect("p").alpha,
        rep_orig.calendar_time.as_ref().expect("o").alpha,
        1e-14,
        "perm CTPA alpha",
    );
}

#[test]
fn invariance_multithread_1_vs_2_vs_8_threads_determinism() {
    let (factors, panel, events) =
        build_synthetic_study(280, 48, 63, 0.30, -0.015, 1.5, |i| 240 + (i % 6) * 3);

    let run_with_threads = |nt: usize| {
        let cfg = StudyConfig {
            model: FactorModel::FamaFrench5,
            estimation_window: EstimationWindow::new(-210, -11, 60),
            event_window: EventWindow::new(-5, 5, 1),
            bhar_bootstrap_reps: 500,
            bhar_seed: 4242,
            num_threads: Some(nt),
            ..StudyConfig::default()
        };
        EventStudyEngine::new(cfg)
            .expect("eng")
            .run(&events, &panel, &factors)
            .expect("run")
    };

    let r1 = run_with_threads(1);
    let r2 = run_with_threads(2);
    let r8 = run_with_threads(8);

    for (label, r_other) in [("2-threads", &r2), ("8-threads", &r8)] {
        assert_close(r_other.caar, r1.caar, 1e-14, &format!("{label} caar"));
        assert_close(
            r_other.parametric.patell_z.statistic,
            r1.parametric.patell_z.statistic,
            1e-14,
            &format!("{label} patell"),
        );
        assert_close(
            r_other.parametric.bmp_t.statistic,
            r1.parametric.bmp_t.statistic,
            1e-14,
            &format!("{label} bmp"),
        );
        assert_close(
            r_other.parametric.kp_bmp_t.statistic,
            r1.parametric.kp_bmp_t.statistic,
            1e-12,
            &format!("{label} kp_bmp"),
        );
        assert_close(
            r_other.nonparametric.corrado_rank.cumulative.statistic,
            r1.nonparametric.corrado_rank.cumulative.statistic,
            1e-13,
            &format!("{label} corrado"),
        );
        assert_eq!(
            r_other.bhar.p_value_bootstrap, r1.bhar.p_value_bootstrap,
            "{label} bootstrap p bit-identical"
        );
        assert_eq!(
            r_other.parametric.correlation_summary.n_cohorts,
            r1.parametric.correlation_summary.n_cohorts
        );
        assert_eq!(
            r_other.parametric.correlation_summary.overlapping_pairs,
            r1.parametric.correlation_summary.overlapping_pairs
        );
    }
}

#[test]
fn invariance_orthogonal_factor_basis_change() {
    // Replace (SMB, HML) with linear combinations (SMB + 0.7*HML, 1.5*HML - 0.3*SMB).
    // All predictions, residuals, sigma^2, R^2, CAR, SCAR, C_{i,tau} must be invariant!
    let (factors, panel, events) = build_synthetic_study(260, 5, 74, 0.0, 0.02, 1.0, |_| 235);
    let smb = factors.smb.as_ref().expect("smb");
    let hml = factors.hml.as_ref().expect("hml");
    let smb_new: Vec<f64> = smb
        .iter()
        .zip(hml.iter())
        .map(|(&s, &h)| s + 0.7 * h)
        .collect();
    let hml_new: Vec<f64> = smb
        .iter()
        .zip(hml.iter())
        .map(|(&s, &h)| 1.5 * h - 0.3 * s)
        .collect();
    let mut factors_rot = factors.clone();
    factors_rot.smb = Some(smb_new);
    factors_rot.hml = Some(hml_new);

    let est_win = EstimationWindow::new(-200, -11, 60);
    let ev_win = EventWindow::new(-2, 2, 1);
    let e1 = estimate_event_model(
        &events[0],
        FactorModel::FamaFrench3,
        est_win,
        &panel,
        &factors,
        None,
    )
    .expect("e1");
    let e2 = estimate_event_model(
        &events[0],
        FactorModel::FamaFrench3,
        est_win,
        &panel,
        &factors_rot,
        None,
    )
    .expect("e2");
    let r1 = compute_event_returns(
        &events[0],
        &e1,
        FactorModel::FamaFrench3,
        ev_win,
        ScarMethod::ExactCovariance,
        &panel,
        &factors,
    )
    .expect("r1");
    let r2 = compute_event_returns(
        &events[0],
        &e2,
        FactorModel::FamaFrench3,
        ev_win,
        ScarMethod::ExactCovariance,
        &panel,
        &factors_rot,
    )
    .expect("r2");

    assert_close(e2.sigma_sq, e1.sigma_sq, 1e-13, "basis sigma_sq");
    assert_close(e2.r_squared, e1.r_squared, 1e-12, "basis R^2");
    assert_close(r2.car, r1.car, 1e-12, "basis CAR");
    assert_close(
        r2.car_variance_factor,
        r1.car_variance_factor,
        1e-11,
        "basis C_CAR",
    );
    assert_close(r2.scar, r1.scar, 1e-12, "basis SCAR");
}

#[test]
fn invariance_ols_row_permutation_and_qr_solvers() {
    let mut rng = Xoshiro256PlusPlus::from_seed(85);
    let m = 50usize;
    let k = 4usize;
    let mut x_data = Vec::with_capacity(m * k);
    let mut y = Vec::with_capacity(m);
    for _ in 0..m {
        x_data.extend_from_slice(&[1.0, rng.next_normal(), rng.next_normal(), rng.next_normal()]);
        y.push(rng.next_normal());
    }
    let x = Matrix::from_row_major(m, k, x_data.clone()).expect("x");
    let sol1 = solve_ols_qr(&x, &y, None).expect("sol1");

    // Reverse row order.
    let mut xr_data = Vec::with_capacity(m * k);
    let mut yr = Vec::with_capacity(m);
    for r in (0..m).rev() {
        xr_data.extend_from_slice(&x_data[r * k..(r + 1) * k]);
        yr.push(y[r]);
    }
    let xr = Matrix::from_row_major(m, k, xr_data).expect("xr");
    let sol2 = solve_ols_qr(&xr, &yr, None).expect("sol2");

    for j in 0..k {
        assert_close(
            sol2.coefficients[j],
            sol1.coefficients[j],
            1e-13,
            "row-perm beta",
        );
    }
    assert_close(sol2.sse, sol1.sse, 1e-13, "row-perm sse");

    // Test triangular solvers directly.
    let b = [1.0, -2.0, 3.0, 4.0];
    let z = solve_upper_triangular(&sol1.qr_r, &b).expect("sut");
    let b_back = sol1.qr_r.matvec(&z).expect("mv");
    for j in 0..k {
        assert_close(b_back[j], b[j], 1e-12, "upper triangular");
    }
    let zt = solve_upper_transpose_triangular(&sol1.qr_r, &b).expect("sutt");
    let rt = sol1.qr_r.transpose().expect("rt");
    let b_back_t = rt.matvec(&zt).expect("mvt");
    for j in 0..k {
        assert_close(b_back_t[j], b[j], 1e-12, "upper transpose triangular");
    }
    let l = cholesky_lower(&matmul(&x.transpose().expect("xt"), &x).expect("xtx")).expect("chol");
    let xl = solve_lower_triangular(&l, &b).expect("slt");
    let b_back_l = l.matvec(&xl).expect("mvl");
    for j in 0..k {
        assert_close(b_back_l[j], b[j], 1e-12, "lower triangular");
    }
}

// ===========================================================================
// 5. Edge-Case & Robustness Tests (Zero Panics, Structured Errors)
// ===========================================================================

#[test]
fn edge_collinear_and_rank_deficient_inputs_return_error() {
    // 1. Exact collinearity in solve_ols_qr.
    let mut data = Vec::with_capacity(30 * 3);
    for r in 0..30 {
        let f = (r as f64) * 0.05;
        data.extend_from_slice(&[1.0, f, 3.0 * f - 1.0]);
    }
    let x = Matrix::from_row_major(30, 3, data).expect("x");
    let err = solve_ols_qr(&x, &[0.5; 30], None).unwrap_err();
    assert!(matches!(err, EventstudyError::SingularDesignMatrix { .. }));

    // 2. Zero factor column in FactorPanel -> SingularDesignMatrix inside EventStudyEngine.
    let (mut factors, panel, events) = build_synthetic_study(140, 3, 99, 0.0, 0.0, 1.0, |_| 130);
    factors.smb = Some(vec![0.0; 140]);
    let cfg = StudyConfig {
        model: FactorModel::FamaFrench3,
        estimation_window: EstimationWindow::new(-120, -11, 60),
        event_window: EventWindow::new(-2, 2, 1),
        bhar_bootstrap_reps: 0,
        ..StudyConfig::default()
    };
    let err2 = EventStudyEngine::new(cfg)
        .expect("cfg")
        .run(&events, &panel, &factors)
        .unwrap_err();
    assert!(matches!(err2, EventstudyError::SingularDesignMatrix { .. }));

    // 3. Singular square matrix in lu_solve.
    let sing = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]).expect("sing");
    assert!(matches!(
        lu_solve(&sing, &[1.0, 2.0]).unwrap_err(),
        EventstudyError::SingularDesignMatrix { .. }
    ));

    // 4. Severe ill-conditioning (condition proxy > 1e12).
    let mut ill = Vec::with_capacity(20 * 2);
    for r in 0..20 {
        let v = (r as f64) + 1.0;
        ill.extend_from_slice(&[v, v + 1e-13]);
    }
    let ill_mat = Matrix::from_row_major(20, 2, ill).expect("ill");
    assert!(matches!(
        solve_ols_qr(&ill_mat, &[1.0; 20], None).unwrap_err(),
        EventstudyError::SingularDesignMatrix { .. }
    ));
}

#[test]
fn edge_nan_and_inf_rejection_across_apis() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let x =
            Matrix::from_row_major(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, bad]).expect("x");
        assert!(matches!(
            qr_decompose_pivoted(&x, None).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            solve_ols_qr(&x, &[1.0, 2.0, 3.0, 4.0], None).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));

        let x_ok =
            Matrix::from_row_major(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]).expect("ok");
        assert!(matches!(
            solve_ols_qr(&x_ok, &[1.0, 2.0, bad, 4.0], None).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));

        let spd_bad = Matrix::from_row_major(2, 2, vec![1.0, 0.0, 0.0, bad]).expect("spd");
        assert!(matches!(
            cholesky_lower(&spd_bad).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            lu_solve(&spd_bad, &[1.0, 1.0]).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));

        let mut w = WelfordStats::new();
        assert!(matches!(
            w.push(bad).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            sample_moments(&[1.0, bad]).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            mid_ranks(&[1.0, bad]).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            normal_two_sided_p(bad).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            student_t_two_sided_p(bad, 5.0).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            regularized_incomplete_beta(bad, 1.0, 1.0).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
        assert!(matches!(
            compound_gross_return(&[0.01, bad]).unwrap_err(),
            EventstudyError::NonFiniteInput { .. }
        ));
    }
}

#[test]
fn edge_tiny_n_insufficient_events_and_low_dof() {
    let (factors, panel, events) = build_synthetic_study(100, 2, 111, 0.0, 0.01, 1.0, |_| 90);

    // 1. N = 0 and N = 1 events rejected cleanly by EventStudyEngine.
    let cfg = StudyConfig {
        model: FactorModel::MarketModel,
        estimation_window: EstimationWindow::new(-80, -11, 10),
        event_window: EventWindow::new(-1, 1, 1),
        bhar_bootstrap_reps: 0,
        ..StudyConfig::default()
    };
    let eng = EventStudyEngine::new(cfg).expect("eng");
    assert!(matches!(
        eng.run(&[], &panel, &factors).unwrap_err(),
        EventstudyError::InsufficientEvents { found: 0, .. }
    ));
    assert!(matches!(
        eng.run(&events[..1], &panel, &factors).unwrap_err(),
        EventstudyError::InsufficientEvents { found: 1, .. }
    ));

    // 2. Single-element slices in parametric / moment tests.
    assert!(matches!(
        cross_sectional_t(&[0.05]).unwrap_err(),
        EventstudyError::InsufficientEvents { .. }
    ));
    assert!(matches!(
        sample_moments(&[1.0]).unwrap_err(),
        EventstudyError::InsufficientObservations { .. }
    ));

    // 3. M = K + 2 (dof = 2) -> Patell and DOF-rescaled BMP must return InsufficientDegreesOfFreedom.
    let est_win_dof2 = EstimationWindow::new(-14, -11, 4); // M=4, MarketModel K=2 => dof=2
    let ev_win = EventWindow::new(0, 0, 1);
    let e0 = estimate_event_model(
        &events[0],
        FactorModel::MarketModel,
        est_win_dof2,
        &panel,
        &factors,
        None,
    )
    .expect("e0");
    let e1 = estimate_event_model(
        &events[1],
        FactorModel::MarketModel,
        est_win_dof2,
        &panel,
        &factors,
        None,
    )
    .expect("e1");
    let r0 = compute_event_returns(
        &events[0],
        &e0,
        FactorModel::MarketModel,
        ev_win,
        ScarMethod::ExactCovariance,
        &panel,
        &factors,
    )
    .expect("r0");
    let r1 = compute_event_returns(
        &events[1],
        &e1,
        FactorModel::MarketModel,
        ev_win,
        ScarMethod::ExactCovariance,
        &panel,
        &factors,
    )
    .expect("r1");
    assert_eq!(e0.dof, 2);
    assert!(r0.scar_dof_rescaled.is_none());

    assert!(matches!(
        patell_z(
            &[e0, e1],
            &[r0.clone(), r1.clone()],
            PatellScaling::SumVariance
        )
        .unwrap_err(),
        EventstudyError::InsufficientDegreesOfFreedom { .. }
    ));
    assert!(matches!(
        bmp_t(&[r0, r1], true).unwrap_err(),
        EventstudyError::InsufficientDegreesOfFreedom { .. }
    ));
}

#[test]
fn edge_window_validation_boundaries_and_empty_event_window() {
    // Overlapping windows.
    let mut cfg = StudyConfig {
        estimation_window: EstimationWindow::new(-100, -5, 60),
        event_window: EventWindow::new(-5, 5, 1),
        ..StudyConfig::default()
    };
    assert!(matches!(
        cfg.validate().unwrap_err(),
        EventstudyError::InvalidWindowSpec { .. }
    ));

    // Inverted windows.
    cfg.estimation_window = EstimationWindow::new(-10, -100, 10);
    cfg.event_window = EventWindow::new(-2, 2, 1);
    assert!(matches!(
        cfg.validate().unwrap_err(),
        EventstudyError::InvalidWindowSpec { .. }
    ));
    cfg.estimation_window = EstimationWindow::new(-100, -11, 60);
    cfg.event_window = EventWindow::new(5, -5, 1);
    assert!(matches!(
        cfg.validate().unwrap_err(),
        EventstudyError::InvalidWindowSpec { .. }
    ));

    // min_observations == 0 or > len.
    cfg.event_window = EventWindow::new(-2, 2, 0);
    assert!(matches!(
        cfg.validate().unwrap_err(),
        EventstudyError::InvalidWindowSpec { .. }
    ));
    cfg.event_window = EventWindow::new(-2, 2, 10);
    assert!(matches!(
        cfg.validate().unwrap_err(),
        EventstudyError::InvalidWindowSpec { .. }
    ));

    // Invalid study config parameters.
    let bad_cfg_overlap = StudyConfig {
        kp_min_overlap: 1,
        ..StudyConfig::default()
    };
    assert!(matches!(
        bad_cfg_overlap.validate().unwrap_err(),
        EventstudyError::InvalidParameter { .. }
    ));
    let bad_cfg_sub = StudyConfig {
        bhar_bootstrap_subsample_ratio: 0.0,
        ..StudyConfig::default()
    };
    assert!(matches!(
        bad_cfg_sub.validate().unwrap_err(),
        EventstudyError::InvalidParameter { .. }
    ));
    let bad_cfg_tol = StudyConfig {
        qr_rank_tol: Some(-1e-10),
        ..StudyConfig::default()
    };
    assert!(matches!(
        bad_cfg_tol.validate().unwrap_err(),
        EventstudyError::InvalidParameter { .. }
    ));

    // Event window completely NaN -> EmptyEventWindow.
    let (factors, mut panel, events) = build_synthetic_study(120, 2, 121, 0.0, 0.01, 1.0, |_| 110);
    for slot in panel.returns.iter_mut().take(113).skip(108) {
        *slot = f64::NAN;
    }
    let ok_cfg = StudyConfig {
        model: FactorModel::MarketModel,
        estimation_window: EstimationWindow::new(-100, -11, 50),
        event_window: EventWindow::new(-2, 2, 1),
        bhar_bootstrap_reps: 0,
        ..StudyConfig::default()
    };
    let err = EventStudyEngine::new(ok_cfg)
        .expect("ok")
        .run(&events, &panel, &factors)
        .unwrap_err();
    assert!(matches!(err, EventstudyError::EmptyEventWindow { .. }));
}

#[test]
fn edge_degenerate_variances_and_non_psd_kp_guards() {
    // 1. Constant zero estimation returns (exact zero residual variance, sigma^2 == 0) -> DegenerateVariance.
    let n_days = 40;
    let mkt = vec![0.0; n_days];
    let ret = vec![0.0; n_days];
    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: None,
        mkt_raw: Some(mkt),
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    let panel = ReturnPanel {
        security_ids: vec!["EXACT".into()],
        n_days,
        returns: ret,
        matched_benchmarks: None,
        market_caps: None,
    };
    let ev = EventSpec {
        event_id: "EXACT_0".into(),
        security_idx: 0,
        event_day_idx: 35,
        estimation_window: None,
        event_window: None,
        weight: None,
    };
    let est = estimate_event_model(
        &ev,
        FactorModel::ConstantMean,
        EstimationWindow::new(-30, -5, 20),
        &panel,
        &factors,
        None,
    )
    .expect("est");
    let err = compute_event_returns(
        &ev,
        &est,
        FactorModel::ConstantMean,
        EventWindow::new(-1, 1, 1),
        ScarMethod::ExactCovariance,
        &panel,
        &factors,
    )
    .unwrap_err();
    assert!(matches!(err, EventstudyError::DegenerateVariance { .. }));

    // 2. Constant cross-sectional values -> DegenerateVariance in cross_sectional_t / BHAR.
    assert!(matches!(
        cross_sectional_t(&[0.02, 0.02, 0.02]).unwrap_err(),
        EventstudyError::DegenerateVariance { .. }
    ));

    // 3. Invalid negative KP variance factor 1 + (N - 1)*r_bar <= 0 -> InvalidVariance.
    let fake_stat = eventstudy_core::TestStatistic {
        name: "patell_z",
        statistic: 1.5,
        p_value: 0.13,
        p_value_normal: 0.13,
        degrees_of_freedom: None,
        n_events: 5,
    };
    let fake_bmp = eventstudy_core::TestStatistic {
        name: "bmp_t",
        statistic: 1.2,
        p_value: 0.25,
        p_value_normal: 0.23,
        degrees_of_freedom: Some(4.0),
        n_events: 5,
    };
    let bad_corr = eventstudy_core::CorrelationMatrixSummary {
        n_events: 5,
        total_pairs: 10,
        overlapping_pairs: 10,
        n_cohorts: 1,
        mean_correlation: -0.30, // 1 + 4 * (-0.30) = -0.20 <= 0!
        patell_vif: -0.20,
        bmp_adjustment_factor: f64::NAN,
        full_matrix: None,
    };
    assert!(matches!(
        kolari_pynnonen_tests(&fake_stat, &fake_bmp, &bad_corr).unwrap_err(),
        EventstudyError::InvalidVariance { .. }
    ));
}

#[test]
fn edge_extreme_parameters_wipeout_and_missing_factors() {
    // 1. Bank failure equity wipeout (-100%) and near-wipeout (-99.999%) in BHAR.
    let g_wipe = compound_gross_return(&[0.02, -1.0, 0.50]).expect("wipe");
    assert_close(g_wipe, 0.0, 1e-15, "wipeout gross return");
    let g_near = compound_gross_return(&[-0.99999, 0.10]).expect("near");
    assert_close(g_near, 0.00001 * 1.10, 1e-12, "near-wipeout gross return");
    let g_empty = compound_gross_return(&[]).expect("empty");
    assert_close(g_empty, 1.0, 1e-15, "empty gross return");

    // 2. Extreme special-function domain points.
    assert_close(erfc(100.0), 0.0, 1e-15, "erfc(100)");
    assert_close(erfc(-100.0), 2.0, 1e-15, "erfc(-100)");
    assert_close(
        student_t_two_sided_p(1e9, 10.0).expect("huge t"),
        0.0,
        1e-15,
        "huge t p-val",
    );
    assert_close(
        binomial_cdf(0, 5, 0.0).expect("p0"),
        1.0,
        1e-15,
        "binom p=0",
    );
    assert_close(
        binomial_cdf(2, 5, 1.0).expect("p1"),
        0.0,
        1e-15,
        "binom p=1",
    );
    assert_close(
        binomial_two_sided_p(5, 5, 1.0).expect("p1 exact"),
        1.0,
        1e-15,
        "binom 2-sided p=1",
    );
    assert!(matches!(
        normal_inv_cdf(0.0),
        Err(EventstudyError::InvalidParameter { .. })
    ));
    assert!(matches!(
        normal_inv_cdf(1.0),
        Err(EventstudyError::InvalidParameter { .. })
    ));
    assert!(matches!(
        ln_gamma(0.0),
        Err(EventstudyError::InvalidParameter { .. })
    ));
    assert!(matches!(
        ln_gamma(-1.5),
        Err(EventstudyError::InvalidParameter { .. })
    ));

    // 3. MissingFactorSeries & IndexOutOfBounds & Matrix::zeros overflow.
    let factors = FactorPanel {
        dates: make_dates(20),
        rf: None,
        mkt_raw: Some(vec![0.01; 20]),
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    assert!(matches!(
        factors
            .validate_for_model(FactorModel::FamaFrench5)
            .unwrap_err(),
        EventstudyError::MissingFactorSeries { factor_name: "RF" }
    ));
    assert!(matches!(
        Matrix::zeros(usize::MAX, 2).unwrap_err(),
        EventstudyError::InvalidParameter { .. }
    ));

    // 4. Deterministic RNG SplitMix64 & Xoshiro bounds checks.
    let mut sm = SplitMix64::new(0);
    assert_ne!(sm.next_u64(), 0);
    let mut rng = Xoshiro256PlusPlus::from_seed(0);
    assert!(matches!(
        rng.next_usize(0).unwrap_err(),
        EventstudyError::InvalidParameter { .. }
    ));
    assert!(matches!(
        rng.next_gamma(0.0, 1.0).unwrap_err(),
        EventstudyError::InvalidParameter { .. }
    ));
    assert!(matches!(
        rng.next_dirichlet(&[]).unwrap_err(),
        EventstudyError::InvalidParameter { .. }
    ));
}

#[test]
fn edge_csv_parse_errors_and_empirical_date_anchors() {
    // 1. Malformed CSV cases return clean ParseError.
    assert!(matches!(
        parse_csv("").unwrap_err(),
        EventstudyError::ParseError { .. }
    ));
    assert!(matches!(
        parse_csv("a,b\n\"unterminated,1\n").unwrap_err(),
        EventstudyError::ParseError { .. }
    ));
    assert!(matches!(
        parse_csv("a,b\n1,2,3\n").unwrap_err(),
        EventstudyError::ParseError { .. }
    ));
    assert!(matches!(
        parse_optional_f64("not_a_number", 2, "ret").unwrap_err(),
        EventstudyError::ParseError { .. }
    ));
    assert!(matches!(
        IsoDate::parse("2026-13-01").unwrap_err(),
        EventstudyError::ParseError { .. }
    ));

    // 2. Unknown security / missing date in events CSV.
    let tmp = std::env::temp_dir().join("eventstudy_rs_edge_csv");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let f_path = tmp.join("factors.csv");
    let r_path = tmp.join("returns.csv");
    let e_path = tmp.join("events.csv");
    // Real Cboe VIX / UST trading dates sample (2024-01-02 .. 2024-01-05).
    std::fs::write(
        &f_path,
        "date,rf,mkt_rf,smb,hml\n2024-01-02,0.0002,0.005,0.001,-0.002\n2024-01-03,0.0002,-0.008,0.002,0.001\n",
    )
    .expect("wf");
    std::fs::write(
        &r_path,
        "date,security_id,return\n2024-01-02,FDIC_3116,0.007\n2024-01-03,FDIC_3116,-0.006\n",
    )
    .expect("wr");
    std::fs::write(
        &e_path,
        "event_id,security_id,event_date\nEV1,UNKNOWN_CERT,2024-01-03\n",
    )
    .expect("we");

    let loaded_f = load_factor_panel_csv(&f_path).expect("lf");
    let loaded_r = load_return_panel_csv(&r_path, &loaded_f.dates).expect("lr");
    assert!(matches!(
        load_events_csv(&e_path, &loaded_f.dates, &loaded_r.security_ids).unwrap_err(),
        EventstudyError::ParseError { .. }
    ));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn analytical_neumaier_welford_and_quadratic_form_stability() {
    // Catastrophic cancellation defense in Neumaier sum and WelfordStats.
    let sum = neumaier_sum([1e15, 3.25, -1e15, 1.75]);
    assert_close(sum, 5.0, 1e-12, "neumaier catastrophic cancellation");

    let mut w = WelfordStats::new();
    for &x in &[1e8 + 1.0, 1e8 + 2.0, 1e8 + 4.0, 1e8 + 5.0] {
        w.push(x).expect("push");
    }
    assert_eq!(w.count(), 4);
    assert_close(w.mean().expect("m"), 1e8 + 3.0, 1e-8, "welford mean");
    assert_close(
        w.sample_variance().expect("sv"),
        10.0 / 3.0,
        1e-8,
        "welford sample var",
    );
    assert_close(
        w.population_variance().expect("pv"),
        2.5,
        1e-8,
        "welford pop var",
    );

    // Verify forecast_variance_factor, cumulative_variance_factor, and event_window_covariance
    // agree with (X'X)^(-1) on FF3.
    let (factors, returns, events) = build_synthetic_study(160, 1, 212, 0.0, 0.01, 1.0, |_| 140);
    let est_win = EstimationWindow::new(-120, -11, 60);
    let est = estimate_event_model(
        &events[0],
        FactorModel::FamaFrench3,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("est");

    let x_tau = [1.0, 0.012, -0.005, 0.007];
    let qf = quadratic_form_from_qr(&est.qr_r, &est.qr_perm, &x_tau).expect("qf");
    let c_tau = forecast_variance_factor(&est, &x_tau).expect("fvf");
    assert_close(c_tau, 1.0 + qf, 1e-14, "fvf vs qf");

    let s_vec = [3.0, 0.02, -0.01, 0.015];
    let qf_s = quadratic_form_from_qr(&est.qr_r, &est.qr_perm, &s_vec).expect("qf_s");
    let c_car = cumulative_variance_factor(&est, 3, &s_vec).expect("cvf");
    assert_close(c_car, 3.0 + qf_s, 1e-13, "cvf vs qf");

    let x_ev = Matrix::from_row_major(
        2,
        4,
        vec![1.0, 0.01, 0.002, -0.003, 1.0, -0.02, 0.004, 0.001],
    )
    .expect("x_ev");
    let v = event_window_covariance(&est, &x_ev).expect("v");
    assert_close(
        v.get(0, 1).expect("01"),
        v.get(1, 0).expect("10"),
        1e-15,
        "V symmetry",
    );
    assert!(
        cholesky_lower(&v).is_ok(),
        "event_window_covariance must be SPD"
    );
}

#[test]
fn analytical_unbalanced_event_window_aar_vs_caar() {
    let (factors, mut returns, events) =
        build_synthetic_study(160, 3, 223, 0.0, 0.02, 1.0, |_| 145);
    // Drop tau = +1 (day 146) for event 1 so event window is unbalanced!
    returns.returns[returns.n_days + 146] = f64::NAN;

    let est_win = EstimationWindow::new(-120, -11, 60);
    let ev_win = EventWindow::new(-1, 1, 1);

    let mut rets = Vec::with_capacity(3);
    for ev in &events {
        let est = estimate_event_model(
            ev,
            FactorModel::MarketModel,
            est_win,
            &returns,
            &factors,
            None,
        )
        .expect("est");
        let r = compute_event_returns(
            ev,
            &est,
            FactorModel::MarketModel,
            ev_win,
            ScarMethod::ExactCovariance,
            &returns,
            &factors,
        )
        .expect("ret");
        rets.push(r);
    }

    let (daily, caar_cars, sum_aars) = aggregate_aar_caar(&rets, ev_win).expect("agg");
    assert_eq!(daily.len(), 3);
    assert_eq!(daily[0].n_events, 3);
    assert_eq!(daily[1].n_events, 3);
    assert_eq!(daily[2].n_events, 2);

    let expected_caar = (rets[0].car + rets[1].car + rets[2].car) / 3.0;
    assert_close(caar_cars, expected_caar, 1e-14, "unbalanced caar");

    let expected_aar_p1 = (rets[0].abnormal_returns[2] + rets[2].abnormal_returns[2]) / 2.0;
    assert_close(daily[2].aar, expected_aar_p1, 1e-14, "unbalanced aar(+1)");
    assert_close(
        sum_aars,
        daily[0].aar + daily[1].aar + daily[2].aar,
        1e-14,
        "sum of AARs",
    );
    assert!(
        (caar_cars - sum_aars).abs() > 1e-10,
        "unbalanced CAAR != sum(AAR)"
    );
}

#[test]
fn analytical_brown_warner_cda_exact() {
    // 2 events sharing synchronized estimation window with known alternating residuals.
    let n_days = 20;
    let mut r = vec![0.0_f64; 2 * n_days];
    for t in 0..10 {
        // Est residuals in MarketAdjusted (with zero market return) will equal r[t].
        r[t] = if t % 2 == 0 { 0.01 } else { -0.01 };
        r[n_days + t] = if t % 2 == 0 { 0.03 } else { -0.03 };
    }
    // Portfolio average estimation residual alternates +0.02 and -0.02 (10 days -> S_CDA = sqrt(10*(0.02^2)/9)).
    r[15] = 0.04;
    r[n_days + 15] = 0.06;

    let factors = FactorPanel {
        dates: make_dates(n_days),
        rf: None,
        mkt_raw: Some(vec![0.0; n_days]),
        mkt_excess: None,
        smb: None,
        hml: None,
        rmw: None,
        cma: None,
        umd: None,
        custom_factors: Vec::new(),
    };
    let panel = ReturnPanel {
        security_ids: vec!["A".into(), "B".into()],
        n_days,
        returns: r,
        matched_benchmarks: None,
        market_caps: None,
    };
    let events = [
        EventSpec {
            event_id: "CDA_0".into(),
            security_idx: 0,
            event_day_idx: 15,
            estimation_window: None,
            event_window: None,
            weight: None,
        },
        EventSpec {
            event_id: "CDA_1".into(),
            security_idx: 1,
            event_day_idx: 15,
            estimation_window: None,
            event_window: None,
            weight: None,
        },
    ];
    let est_win = EstimationWindow::new(-15, -6, 6);
    let est0 = estimate_event_model(
        &events[0],
        FactorModel::MarketAdjusted,
        est_win,
        &panel,
        &factors,
        None,
    )
    .expect("e0");
    let est1 = estimate_event_model(
        &events[1],
        FactorModel::MarketAdjusted,
        est_win,
        &panel,
        &factors,
        None,
    )
    .expect("e1");

    let caar = 0.05; // (0.04 + 0.06) / 2
    let cda = brown_warner_cda_t(&[est0, est1], caar, 1).expect("cda");
    let s_cda = (10.0 * 0.02 * 0.02 / 9.0_f64).sqrt();
    assert_close(cda.statistic, caar / s_cda, 1e-13, "exact CDA t");
    assert_eq!(cda.degrees_of_freedom, Some(9.0));
}

#[test]
fn analytical_kp_event_window_overlap_weighting_mode() {
    // 4 events: (0,1) share event day 140, (2,3) share event day 142 (window [-1, +1] has 1-day overlap with [139,141] and [141,143]).
    let (factors, panel, events) =
        build_synthetic_study(
            180,
            4,
            245,
            0.30,
            0.015,
            1.0,
            |i| if i < 2 { 140 } else { 142 },
        );
    let est_win = EstimationWindow::new(-120, -11, 60);
    let ev_win = EventWindow::new(-1, 1, 1);

    let mut ests = Vec::with_capacity(4);
    let mut rets = Vec::with_capacity(4);
    for ev in &events {
        let e = estimate_event_model(
            ev,
            FactorModel::MarketModel,
            est_win,
            &panel,
            &factors,
            None,
        )
        .expect("e");
        let r = compute_event_returns(
            ev,
            &e,
            FactorModel::MarketModel,
            ev_win,
            ScarMethod::ExactCovariance,
            &panel,
            &factors,
        )
        .expect("r");
        ests.push(e);
        rets.push(r);
    }

    let summary = kolari_pynnonen_correlation_summary(
        &ests,
        &rets,
        KpOverlapWeighting::EventWindowOverlap,
        2,
        true,
        2,
    )
    .expect("summary");
    let full =
        kolari_pynnonen_full_matrix(&ests, &rets, KpOverlapWeighting::EventWindowOverlap, 2, 2)
            .expect("full");

    let mut off_sum = 0.0;
    for i in 0..4 {
        for j in (i + 1)..4 {
            off_sum += full.get(i, j).expect("ij");
        }
    }
    assert_close(
        summary.mean_correlation,
        off_sum / 6.0,
        1e-13,
        "EventWindowOverlap cohort vs explicit matrix",
    );
    let mat_sum = summary.full_matrix.as_ref().expect("full_matrix");
    assert_close(
        mat_sum.get(0, 2).expect("02"),
        full.get(0, 2).expect("f02"),
        1e-15,
        "full matrix equality",
    );
}

#[test]
fn edge_panel_bounds_and_custom_model_validation() {
    let (factors, panel, _) = build_synthetic_study(40, 2, 267, 0.0, 0.0, 1.0, |_| 30);

    assert!(matches!(
        panel.get_return(2, 0).unwrap_err(),
        EventstudyError::IndexOutOfBounds {
            entity: "security_idx",
            ..
        }
    ));
    assert!(matches!(
        panel.get_return(0, 40).unwrap_err(),
        EventstudyError::IndexOutOfBounds {
            entity: "day_idx",
            ..
        }
    ));
    assert!(matches!(
        panel.security_row(5).unwrap_err(),
        EventstudyError::IndexOutOfBounds {
            entity: "security_idx",
            ..
        }
    ));
    assert!(matches!(
        factors
            .validate_for_model(FactorModel::Custom {
                factor_count: 0,
                use_excess_returns: false,
            })
            .unwrap_err(),
        EventstudyError::InvalidParameter {
            name: "factor_count",
            ..
        }
    ));
    assert!(matches!(
        factors
            .validate_for_model(FactorModel::Custom {
                factor_count: 2,
                use_excess_returns: false,
            })
            .unwrap_err(),
        EventstudyError::DimensionMismatch { .. }
    ));
}

// ===========================================================================
// 6. Stage 7 Audit Regression Tests (Numerical Stability, Safety, Edge Guards)
// ===========================================================================

#[test]
fn audit_student_t_high_df_and_tiny_t_no_cancellation() {
    // Previously failed 1e-10 parity at df=9999, t=1e-5 (err 3.59e-9) and df=1e6, t=1e-6 (err 7.98e-7).
    let cases = [
        (
            1.136_154_528_176_707_1_f64,
            199.0_f64,
            0.257_258_284_686_653_24_f64,
            1e-14,
        ),
        (1e-5, 9999.0, 0.999_992_021_353_880_7, 1e-14),
        (1e-6, 1e6, 0.999_999_202_115_638_6, 1e-14),
        (1.96, 9999.0, 0.050_023_523_005_210_2, 1e-13),
        (1.96, 1e6, 0.049_996_067_585_269_85, 1e-14),
        (1.96, 1e9, 0.049_995_790_573_729_62, 1e-14),
        (
            8.790_675_336_623_924,
            199.0,
            7.005_839_488_639_984e-16,
            1e-28,
        ),
        (
            9.142_534_386_299_749,
            199.0,
            7.209_036_611_970_927e-17,
            1e-29,
        ),
    ];
    for (t, df, expected, tol) in cases {
        let actual = student_t_two_sided_p(t, df).expect("student_t_two_sided_p");
        assert_close(actual, expected, tol, &format!("student_t(t={t}, df={df})"));
    }

    // Large-N binomial CDF convergence (N = 50,000, k = 25,000, p = 0.5).
    let b_large = binomial_cdf(25_000, 50_000, 0.5).expect("large-N binomial_cdf");
    assert!(b_large > 0.5 && b_large < 0.503);
}

#[test]
fn audit_extreme_scale_moments_pearson_and_json_roundtrip() {
    use eventstudy_core::io::json_format_f64;
    use eventstudy_core::linalg::pearson_corr_unrolled4;

    // 1. Scale-invariant sample_moments on 1e150 and 1e-150 (previously produced NaN skewness).
    let base = [1.0, 2.0, 3.0, 10.0];
    let m_base = sample_moments(&base).expect("base");
    for &scale in &[1e150_f64, 1e-150_f64] {
        let scaled: Vec<f64> = base.iter().map(|&v| v * scale).collect();
        let m = sample_moments(&scaled).expect("scaled");
        assert!(m.std_dev.is_finite() && m.std_dev > 0.0);
        assert!(m.skewness_lbt.is_finite());
        assert_close(
            m.skewness_lbt,
            m_base.skewness_lbt,
            1e-13,
            &format!("skewness scale={scale:e}"),
        );
    }

    // 2. pearson_corr_unrolled4 at 1e-100 and 1e100 (previously underflowed/overflowed vx*vy to 0).
    let xs_tiny = [1e-100, 2e-100, 3e-100, 5e-100];
    let ys_tiny = [2e-100, 4e-100, 6e-100, 10e-100];
    assert_close(
        pearson_corr_unrolled4(&xs_tiny, &ys_tiny),
        1.0,
        1e-14,
        "pearson tiny scale",
    );
    let xs_huge = [1e100, 2e100, 3e100, 5e100];
    let ys_huge = [-2e100, -4e100, -6e100, -10e100];
    assert_close(
        pearson_corr_unrolled4(&xs_huge, &ys_huge),
        -1.0,
        1e-14,
        "pearson huge scale",
    );

    // 3. json_format_f64 lossless IEEE-754 round-trip on tiny p-values & special numbers.
    for &val in &[
        2.528_332_526_423_806e-22_f64,
        7.005_839_488_640_052e-16,
        7.209_036_611_970_898e-17,
        -0.003_240_394_853_671_369_4,
        1.234_567_890_123_456_7e20,
    ] {
        let s = json_format_f64(val);
        let parsed: f64 = s.parse().expect("valid JSON float");
        assert_eq!(
            parsed, val,
            "json_format_f64 round-trip failed for {val:e} -> {s}"
        );
    }
    assert_eq!(json_format_f64(-0.0), "0.0");
    assert_eq!(json_format_f64(f64::NAN), "null");
    assert_eq!(json_format_f64(f64::INFINITY), "null");
}

#[test]
fn audit_per_event_window_override_and_nonparametric_guards() {
    // 1. MarketAdjusted EstimationWindow::validate rejects min_observations = 1.
    assert!(matches!(
        EstimationWindow::new(-10, -1, 1)
            .validate(FactorModel::MarketAdjusted)
            .unwrap_err(),
        EventstudyError::InvalidWindowSpec { .. }
    ));

    // 2. Per-event overlapping window override is rejected by EventStudyEngine and compute_event_returns.
    let (factors, panel, mut events) = build_synthetic_study(160, 3, 707, 0.0, 0.01, 1.0, |_| 140);
    events[1].estimation_window = Some(EstimationWindow::new(-100, -2, 60)); // overlaps default [-5, 5]
    let cfg = StudyConfig {
        model: FactorModel::MarketModel,
        estimation_window: EstimationWindow::new(-120, -11, 60),
        event_window: EventWindow::new(-5, 5, 1),
        bhar_bootstrap_reps: 0,
        ..StudyConfig::default()
    };
    let err = EventStudyEngine::new(cfg)
        .expect("cfg")
        .run(&events, &panel, &factors)
        .unwrap_err();
    assert!(matches!(err, EventstudyError::InvalidWindowSpec { .. }));

    // Standalone compute_event_returns also rejects overlapping estimation & event windows.
    events[1].estimation_window = None;
    let est = estimate_event_model(
        &events[0],
        FactorModel::MarketModel,
        EstimationWindow::new(-120, -11, 60),
        &panel,
        &factors,
        None,
    )
    .expect("est");
    let err_ret = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        EventWindow::new(-15, 5, 1),
        ScarMethod::ExactCovariance,
        &panel,
        &factors,
    )
    .unwrap_err();
    assert!(matches!(err_ret, EventstudyError::InvalidWindowSpec { .. }));

    // 3. Cowan generalized sign rejects NaN residual or NaN CAR instead of silently counting as <= 0.
    let ret = compute_event_returns(
        &events[0],
        &est,
        FactorModel::MarketModel,
        EventWindow::new(-2, 2, 1),
        ScarMethod::ExactCovariance,
        &panel,
        &factors,
    )
    .expect("ret");
    let mut bad_est = est.clone();
    bad_est.residuals[0] = f64::NAN;
    assert!(matches!(
        cowan_generalized_sign_test(
            &[bad_est],
            std::slice::from_ref(&ret),
            EventWindow::new(-2, 2, 1)
        )
        .unwrap_err(),
        EventstudyError::NonFiniteInput { .. }
    ));
    let mut bad_ret = ret.clone();
    bad_ret.car = f64::NAN;
    assert!(matches!(
        cowan_generalized_sign_test(&[est], &[bad_ret], EventWindow::new(-2, 2, 1)).unwrap_err(),
        EventstudyError::NonFiniteInput { .. }
    ));
}
