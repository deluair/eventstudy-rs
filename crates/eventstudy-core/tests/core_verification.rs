//! Comprehensive mathematical, numerical-precision, invariance, and end-to-end
//! verification suite for `eventstudy-core`.

use std::f64::consts::PI;

use eventstudy_core::calendar_time::{
    build_calendar_time_portfolio, run_calendar_time_alpha, CalendarTimeConfig,
};
use eventstudy_core::engine::EventStudyEngine;
use eventstudy_core::error::EventstudyError;
use eventstudy_core::io::{
    json_escape_string, json_format_f64, load_events_csv, load_factor_panel_csv,
    load_return_panel_csv, parse_csv, write_csv_file, IsoDate,
};
use eventstudy_core::linalg::{
    cholesky_lower, dot_compensated, lu_solve, matmul, neumaier_sum, qr_decompose_pivoted,
    quadratic_form_from_qr, solve_ols_qr, Matrix, WelfordStats,
};
use eventstudy_core::ols::{
    cumulative_variance_factor, estimate_event_model, event_window_covariance,
    forecast_variance_factor,
};
use eventstudy_core::returns::{
    aggregate_aar_caar, compound_gross_return, compute_bhar, compute_event_returns,
};
use eventstudy_core::rng::Xoshiro256PlusPlus;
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

fn synthetic_ff6_panel(
    n_days: usize,
    n_sec: usize,
    seed: u64,
    common_resid_rho: f64,
    event_shock: f64,
    event_day_fn: impl Fn(usize) -> usize,
) -> (FactorPanel, ReturnPanel, Vec<EventSpec>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut dates = Vec::with_capacity(n_days);
    for d in 0..n_days {
        let year = 2015 + (d / 252);
        let doy = d % 252;
        let month = 1 + (doy / 21);
        let day = 1 + (doy % 21);
        dates.push(format!("{year:04}-{month:02}-{day:02}"));
    }

    let mut rf = Vec::with_capacity(n_days);
    let mut mkt_excess = Vec::with_capacity(n_days);
    let mut mkt_raw = Vec::with_capacity(n_days);
    let mut smb = Vec::with_capacity(n_days);
    let mut hml = Vec::with_capacity(n_days);
    let mut rmw = Vec::with_capacity(n_days);
    let mut cma = Vec::with_capacity(n_days);
    let mut umd = Vec::with_capacity(n_days);
    let mut common_shock = Vec::with_capacity(n_days);

    for _ in 0..n_days {
        let r_f = 0.0001;
        let m = 0.0004 + 0.011 * rng.next_normal();
        let s = 0.0001 + 0.006 * rng.next_normal();
        let h = 0.0001 + 0.006 * rng.next_normal();
        let r = 0.0001 + 0.004 * rng.next_normal();
        let c = 0.5 * h + 0.003 * rng.next_normal(); // correlated with HML
        let u = 0.0002 + 0.007 * rng.next_normal();
        rf.push(r_f);
        mkt_excess.push(m);
        mkt_raw.push(m + r_f);
        smb.push(s);
        hml.push(h);
        rmw.push(r);
        cma.push(c);
        umd.push(u);
        common_shock.push(rng.next_normal());
    }

    let rho_sqrt = common_resid_rho.clamp(0.0, 0.99).sqrt();
    let idio_sqrt = (1.0 - common_resid_rho.clamp(0.0, 0.99)).sqrt();

    let mut security_ids = Vec::with_capacity(n_sec);
    let mut returns = vec![0.0_f64; n_sec * n_days];
    let mut matched_benchmarks = vec![0.0_f64; n_sec * n_days];
    let mut market_caps = vec![0.0_f64; n_sec * n_days];
    let mut events = Vec::with_capacity(n_sec);

    for s_idx in 0..n_sec {
        security_ids.push(format!("FIRM_{s_idx:04}"));
        let ev_day = event_day_fn(s_idx);
        let alpha = 0.0002 * rng.next_normal();
        let b_mkt = 0.7 + 0.6 * rng.next_f64();
        let b_smb = -0.5 + 1.0 * rng.next_f64();
        let b_hml = -0.5 + 1.0 * rng.next_f64();
        let b_rmw = -0.4 + 0.8 * rng.next_f64();
        let b_cma = -0.4 + 0.8 * rng.next_f64();
        let b_umd = -0.3 + 0.6 * rng.next_f64();
        let sigma = 0.012 + 0.008 * rng.next_f64();
        let base_cap = 100.0 + 900.0 * rng.next_f64();

        for t in 0..n_days {
            let expected_excess = alpha
                + b_mkt * mkt_excess[t]
                + b_smb * smb[t]
                + b_hml * hml[t]
                + b_rmw * rmw[t]
                + b_cma * cma[t]
                + b_umd * umd[t];
            let eps = sigma * (rho_sqrt * common_shock[t] + idio_sqrt * rng.next_normal());
            let shock = if t == ev_day { event_shock } else { 0.0 };
            let r_it = rf[t] + expected_excess + eps + shock;
            returns[s_idx * n_days + t] = r_it;
            matched_benchmarks[s_idx * n_days + t] = rf[t] + expected_excess;
            market_caps[s_idx * n_days + t] = base_cap * (1.0 + 0.01 * ((t % 10) as f64));
        }

        events.push(EventSpec {
            event_id: format!("EVT_{s_idx:04}"),
            security_idx: s_idx,
            event_day_idx: ev_day,
            estimation_window: None,
            event_window: None,
            weight: Some(base_cap),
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
    let ret_panel = ReturnPanel {
        security_ids,
        n_days,
        returns,
        matched_benchmarks: Some(matched_benchmarks),
        market_caps: Some(market_caps),
    };
    (factors, ret_panel, events)
}

#[test]
fn linalg_qr_ols_cholesky_lu_and_stability() {
    // 1. Exact OLS recovery with correlated columns and exact (X'X)^(-1) * (X'X) = I.
    let m = 200;
    let k = 6;
    let mut rng = Xoshiro256PlusPlus::from_seed(42);
    let true_beta = [0.001, 1.15, -0.42, 0.37, 0.28, -0.19];
    let mut x_data = Vec::with_capacity(m * k);
    let mut y = Vec::with_capacity(m);
    for _ in 0..m {
        let f1 = rng.next_normal() * 0.01;
        let f2 = rng.next_normal() * 0.005;
        let f3 = rng.next_normal() * 0.005;
        let f4 = 0.85 * f3 + rng.next_normal() * 0.002; // strongly correlated
        let f5 = rng.next_normal() * 0.004;
        let row = [1.0, f1, f2, f3, f4, f5];
        x_data.extend_from_slice(&row);
        let y_val = dot_compensated(&row, &true_beta).expect("dot") + 0.003 * rng.next_normal();
        y.push(y_val);
    }
    let x = Matrix::from_row_major(m, k, x_data).expect("matrix");
    let sol = solve_ols_qr(&x, &y, None).expect("ols");

    // Verify normal equations X' e = 0 to machine precision.
    let xt = x.transpose().expect("transpose");
    let xte = xt.matvec(&sol.residuals).expect("matvec");
    for (j, &val) in xte.iter().enumerate() {
        assert_close(val, 0.0, 1e-13, &format!("X'e[{j}]"));
    }

    // Verify (X'X) * (X'X)^(-1) = I.
    let xtx = matmul(&xt, &x).expect("xtx");
    let ident = matmul(&xtx, &sol.xtx_inv).expect("ident");
    for i in 0..k {
        for j in 0..k {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(
                ident.get(i, j).expect("get"),
                expected,
                1e-11,
                &format!("I[{i},{j}]"),
            );
        }
    }

    // Verify quadratic_form_from_qr matches explicit v' (X'X)^(-1) v.
    let v = [1.0, 0.02, -0.01, 0.015, -0.005, 0.008];
    let qf_qr = quadratic_form_from_qr(&sol.qr_r, &sol.qr_perm, &v).expect("qf_qr");
    let xtx_inv_v = sol.xtx_inv.matvec(&v).expect("matvec");
    let qf_explicit = dot_compensated(&v, &xtx_inv_v).expect("dot");
    assert_close(qf_qr, qf_explicit, 1e-12, "quadratic_form_from_qr");
    assert!(qf_qr >= 0.0);

    // 2. Rank-deficient design matrix must return SingularDesignMatrix.
    let mut bad_x = vec![0.0; 20 * 3];
    for r in 0..20 {
        let a = (r as f64) * 0.1;
        bad_x[r * 3] = 1.0;
        bad_x[r * 3 + 1] = a;
        bad_x[r * 3 + 2] = 2.0 * a; // exact collinearity
    }
    let bad_mat = Matrix::from_row_major(20, 3, bad_x).expect("bad_mat");
    let qr_bad = qr_decompose_pivoted(&bad_mat, None).expect("qr_bad");
    assert_eq!(qr_bad.rank, 2);
    let err = solve_ols_qr(&bad_mat, &[1.0; 20], None).unwrap_err();
    assert!(matches!(err, EventstudyError::SingularDesignMatrix { .. }));

    // 3. Cholesky decomposition L L' = A and non-SPD rejection.
    let l = cholesky_lower(&xtx).expect("cholesky");
    let lt = l.transpose().expect("lt");
    let recon = matmul(&l, &lt).expect("recon");
    for i in 0..k {
        for j in 0..k {
            assert_close(
                recon.get(i, j).expect("r"),
                xtx.get(i, j).expect("a"),
                1e-12,
                &format!("chol[{i},{j}]"),
            );
        }
    }
    let non_spd = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 1.0]).expect("non_spd");
    assert!(matches!(
        cholesky_lower(&non_spd).unwrap_err(),
        EventstudyError::InvalidVariance { .. }
    ));

    // 4. LU solve exactness.
    let a = Matrix::from_row_major(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0])
        .expect("a");
    let b = [8.0, -11.0, -3.0];
    let x_sol = lu_solve(&a, &b).expect("lu_solve");
    assert_close(x_sol[0], 2.0, 1e-14, "lu x0");
    assert_close(x_sol[1], 3.0, 1e-14, "lu x1");
    assert_close(x_sol[2], -1.0, 1e-14, "lu x2");

    // 5. Welford and Neumaier stability under large constant offset.
    let mut w = WelfordStats::new();
    let shifted = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0];
    for &val in &shifted {
        w.push(val).expect("push");
    }
    assert_close(w.mean().expect("m"), 1e9 + 2.5, 1e-9, "welford mean");
    assert_close(
        w.sample_variance().expect("v"),
        5.0 / 3.0,
        1e-12,
        "welford var",
    );
    assert_close(
        neumaier_sum([1.0, 1e16, 1.0, -1e16]),
        2.0,
        1e-12,
        "neumaier sum",
    );
}

#[test]
fn special_functions_and_distributions_precision() {
    // erfc across all three Cody regions.
    assert_close(erfc(0.0), 1.0, 1e-15, "erfc(0)");
    assert_close(erfc(0.25), 0.7236736098317631, 1e-14, "erfc(0.25)");
    assert_close(erfc(1.0), 0.15729920705028513, 1e-14, "erfc(1.0)");
    assert_close(erfc(-1.0), 2.0 - erfc(1.0), 1e-15, "erfc(-1.0)");
    assert_close(erfc(3.0), 2.209049699858544e-5, 1e-15, "erfc(3.0)");
    assert_close(erfc(5.0), 1.537459794428035e-12, 1e-24, "erfc(5.0)");

    // Standard normal CDF and inverse CDF round-trip.
    assert_close(normal_cdf(0.0), 0.5, 1e-15, "Phi(0)");
    assert_close(
        normal_two_sided_p(1.959963984540054).expect("p"),
        0.05,
        1e-14,
        "p(1.96)",
    );
    for &p in &[
        1e-8,
        1e-5,
        0.001,
        0.025,
        0.1,
        0.5,
        0.9,
        0.975,
        0.999,
        1.0 - 1e-8,
    ] {
        let z = normal_inv_cdf(p).expect("inv_cdf");
        let p_back = normal_cdf(z);
        assert_close(p_back, p, 1e-14, &format!("normal roundtrip p={p}"));
    }

    // ln_gamma against exact analytical values.
    assert_close(ln_gamma(1.0).expect("g1"), 0.0, 1e-14, "ln Gamma(1)");
    assert_close(
        ln_gamma(5.0).expect("g5"),
        24.0_f64.ln(),
        1e-14,
        "ln Gamma(5)",
    );
    assert_close(
        ln_gamma(10.0).expect("g10"),
        362880.0_f64.ln(),
        1e-13,
        "ln Gamma(10)",
    );
    assert_close(
        ln_gamma(0.5).expect("g0.5"),
        0.5 * PI.ln(),
        1e-14,
        "ln Gamma(0.5)",
    );
    // Reflection check: Gamma(0.25) * Gamma(0.75) = pi / sin(pi/4) = sqrt(2) * pi.
    let refl = ln_gamma(0.25).expect("g0.25") + ln_gamma(0.75).expect("g0.75");
    assert_close(refl, (2.0_f64.sqrt() * PI).ln(), 1e-14, "Gamma reflection");

    // Incomplete beta exact closed forms and symmetry.
    assert_close(
        regularized_incomplete_beta(0.3, 1.0, 4.0).expect("ib"),
        1.0 - 0.7_f64.powi(4),
        1e-14,
        "I_0.3(1,4)",
    );
    assert_close(
        regularized_incomplete_beta(0.7, 3.0, 1.0).expect("ib"),
        0.7_f64.powi(3),
        1e-14,
        "I_0.7(3,1)",
    );
    let ib1 = regularized_incomplete_beta(0.4, 2.5, 5.5).expect("ib1");
    let ib2 = regularized_incomplete_beta(0.6, 5.5, 2.5).expect("ib2");
    assert_close(ib1 + ib2, 1.0, 1e-14, "incomplete beta symmetry");

    // Student-t exact closed forms for df=1 (Cauchy) and df=2.
    let t_val = 2.3;
    let p_df1 = student_t_two_sided_p(t_val, 1.0).expect("t1");
    assert_close(p_df1, 1.0 - (2.0 / PI) * t_val.atan(), 1e-14, "t df=1");
    let p_df2 = student_t_two_sided_p(t_val, 2.0).expect("t2");
    assert_close(
        p_df2,
        1.0 - t_val / (2.0 + t_val * t_val).sqrt(),
        1e-14,
        "t df=2",
    );
    assert_close(
        student_t_cdf(0.0, 10.0).expect("tcdf0"),
        0.5,
        1e-15,
        "t cdf(0)",
    );
    let p_large_df = student_t_two_sided_p(1.96, 1e7).expect("t_large");
    let p_norm = normal_two_sided_p(1.96).expect("p_norm");
    assert_close(p_large_df, p_norm, 1e-7, "t -> normal");

    // Binomial exact CDF and two-sided p-value.
    assert_close(
        binomial_cdf(0, 4, 0.5).expect("bcdf"),
        1.0 / 16.0,
        1e-14,
        "binom cdf 0/4",
    );
    assert_close(
        binomial_cdf(2, 4, 0.5).expect("bcdf"),
        11.0 / 16.0,
        1e-14,
        "binom cdf 2/4",
    );
    assert_close(
        binomial_two_sided_p(0, 4, 0.5).expect("bp"),
        2.0 / 16.0,
        1e-14,
        "binom 2-sided 0/4",
    );

    // Mid-ranks with ties.
    let ranks = mid_ranks(&[30.0, 10.0, 20.0, 20.0, 40.0]).expect("mid_ranks");
    assert_eq!(ranks, vec![4.0, 1.0, 2.5, 2.5, 5.0]);
    let sum_r: f64 = ranks.iter().sum();
    assert_close(sum_r, 5.0 * 6.0 / 2.0, 1e-14, "sum of mid ranks");

    // Sample moments: [1, 2, 3, 10] -> mean=4, devs=[-3,-2,-1,6], M2=50, var=50/3, M3=180.
    let moms = sample_moments(&[1.0, 2.0, 3.0, 10.0]).expect("moms");
    assert_close(moms.mean, 4.0, 1e-15, "mean");
    assert_close(moms.variance, 50.0 / 3.0, 1e-14, "var");
    let expected_skew = 180.0 / (4.0 * (50.0 / 3.0_f64).powf(1.5));
    assert_close(moms.skewness_lbt, expected_skew, 1e-14, "skewness_lbt");
}

#[test]
fn market_model_exact_algebraic_identities_and_all_models() {
    let (factors, returns, events) = synthetic_ff6_panel(320, 10, 101, 0.0, 0.025, |_| 280);
    let est_win = EstimationWindow::new(-250, -11, 60);
    let ev_win = EventWindow::new(-5, 5, 1);

    // Test exact closed-form Market Model identities from MATH_SPEC Section 3.2.
    let ev0 = &events[0];
    let est = estimate_event_model(
        ev0,
        FactorModel::MarketModel,
        est_win,
        &returns,
        &factors,
        None,
    )
    .expect("mm est");
    let ret = compute_event_returns(
        ev0,
        &est,
        FactorModel::MarketModel,
        ev_win,
        ScarMethod::ExactCovariance,
        &returns,
        &factors,
    )
    .expect("mm ret");

    let mkt = factors.mkt_raw.as_ref().expect("mkt");
    let m_i = est.n_est as f64;
    let rm_bar = neumaier_sum(est.est_calendar_indices.iter().map(|&t| mkt[t])) / m_i;
    let s_mm = neumaier_sum(est.est_calendar_indices.iter().map(|&t| {
        let d = mkt[t] - rm_bar;
        d * d
    }));

    // Single-day C_{i,tau} identity.
    for (k, &cal_t) in ret.event_calendar_indices.iter().enumerate() {
        let expected_c = 1.0 + 1.0 / m_i + (mkt[cal_t] - rm_bar).powi(2) / s_mm;
        assert_close(
            ret.variance_factors[k],
            expected_c,
            1e-13,
            &format!("MM C_{{i,tau}}[{k}]"),
        );
        let c_direct = forecast_variance_factor(&est, &[1.0, mkt[cal_t]]).expect("fvf");
        assert_close(c_direct, expected_c, 1e-13, "forecast_variance_factor");
    }

    // Multi-day C_i^CAR identity and 1' V_i 1 == sigma^2 * C_i^CAR.
    let w_i = ret.event_calendar_indices.len();
    let sum_rm_ev = neumaier_sum(ret.event_calendar_indices.iter().map(|&t| mkt[t]));
    let expected_c_car = (w_i as f64)
        + (w_i as f64).powi(2) / m_i
        + (sum_rm_ev - (w_i as f64) * rm_bar).powi(2) / s_mm;
    assert_close(ret.car_variance_factor, expected_c_car, 1e-12, "MM C_CAR");

    let c_car_direct =
        cumulative_variance_factor(&est, w_i, &[w_i as f64, sum_rm_ev]).expect("cvf");
    assert_close(
        c_car_direct,
        expected_c_car,
        1e-12,
        "cumulative_variance_factor",
    );

    let mut x_ev_data = Vec::with_capacity(w_i * 2);
    for &t in &ret.event_calendar_indices {
        x_ev_data.push(1.0);
        x_ev_data.push(mkt[t]);
    }
    let x_ev = Matrix::from_row_major(w_i, 2, x_ev_data).expect("x_ev");
    let v_mat = event_window_covariance(&est, &x_ev).expect("v_mat");
    let sum_v = neumaier_sum(v_mat.as_slice().iter().copied());
    assert_close(
        sum_v,
        est.sigma_sq * ret.car_variance_factor,
        1e-14,
        "1' V_i 1 == sigma^2 * C_i^CAR",
    );

    // Exercise ALL built-in FactorModels including Custom.
    let mut custom_factors = factors.clone();
    custom_factors.custom_factors = vec![
        factors.mkt_excess.as_ref().expect("m").clone(),
        factors.smb.as_ref().expect("s").clone(),
    ];
    let models = [
        FactorModel::MarketAdjusted,
        FactorModel::ConstantMean,
        FactorModel::MarketModel,
        FactorModel::MarketModelExcess,
        FactorModel::FamaFrench3,
        FactorModel::Carhart4,
        FactorModel::FamaFrench5,
        FactorModel::FamaFrench6,
        FactorModel::Custom {
            factor_count: 2,
            use_excess_returns: true,
        },
    ];
    for model in models {
        let e = estimate_event_model(ev0, model, est_win, &returns, &custom_factors, None)
            .expect("model est");
        assert_eq!(e.betas.len(), model.param_count());
        let r = compute_event_returns(
            ev0,
            &e,
            model,
            ev_win,
            ScarMethod::ExactCovariance,
            &returns,
            &custom_factors,
        )
        .expect("model ret");
        assert!(r.car.is_finite());
        assert!(r.scar.is_finite());
    }
}

#[test]
fn kolari_pynnonen_cohort_sum_matches_explicit_matrix_and_bmp_invariance() {
    // 1. Clustered events with strong cross-sectional correlation (rho = 0.4).
    let (factors, returns, events) =
        synthetic_ff6_panel(320, 40, 202, 0.40, 0.02, |i| 260 + (i % 5) * 4);
    let est_win = EstimationWindow::new(-220, -11, 60);
    let ev_win = EventWindow::new(-5, 5, 1);

    let mut estimations = Vec::with_capacity(events.len());
    let mut event_returns = Vec::with_capacity(events.len());
    for ev in &events {
        let est = estimate_event_model(
            ev,
            FactorModel::FamaFrench5,
            est_win,
            &returns,
            &factors,
            None,
        )
        .expect("est");
        let ret = compute_event_returns(
            ev,
            &est,
            FactorModel::FamaFrench5,
            ev_win,
            ScarMethod::ExactCovariance,
            &returns,
            &factors,
        )
        .expect("ret");
        estimations.push(est);
        event_returns.push(ret);
    }

    // Verify cohort-sum exactness against full explicit N x N matrix for BOTH weighting modes.
    for weighting in [
        KpOverlapWeighting::EstimationOnly,
        KpOverlapWeighting::EventWindowOverlap,
    ] {
        let summary = kolari_pynnonen_correlation_summary(
            &estimations,
            &event_returns,
            weighting,
            2,
            false,
            4,
        )
        .expect("kp summary");
        let full = kolari_pynnonen_full_matrix(&estimations, &event_returns, weighting, 2, 4)
            .expect("kp full");

        let n = events.len();
        let mut off_sum = 0.0_f64;
        for i in 0..n {
            assert_close(full.get(i, i).expect("diag"), 1.0, 1e-15, "R[i,i]");
            for j in (i + 1)..n {
                let rij = full.get(i, j).expect("rij");
                let rji = full.get(j, i).expect("rji");
                assert_close(rij, rji, 1e-15, "symmetry");
                off_sum += rij;
            }
        }
        let r_bar_explicit = off_sum / ((n * (n - 1) / 2) as f64);
        assert_close(
            summary.mean_correlation,
            r_bar_explicit,
            1e-13,
            &format!("KP cohort-sum vs full matrix ({weighting:?})"),
        );

        // Verify Patell and BMP KP formulas.
        let p_sum = patell_z(&estimations, &event_returns, PatellScaling::SumVariance).expect("p");
        let p_unit =
            patell_z(&estimations, &event_returns, PatellScaling::UnitRescaled).expect("pu");
        assert_close(
            p_sum.statistic,
            p_unit.statistic,
            1e-13,
            "Patell uniform-M identity",
        );

        let bmp = bmp_t(&event_returns, false).expect("bmp");
        let (kp_p, kp_b) = kolari_pynnonen_tests(&p_sum, &bmp, &summary).expect("kp");
        let expected_kp_p = p_sum.statistic / (1.0 + ((n - 1) as f64) * r_bar_explicit).sqrt();
        let expected_kp_b = bmp.statistic
            * ((1.0 - r_bar_explicit) / (1.0 + ((n - 1) as f64) * r_bar_explicit)).sqrt();
        assert_close(kp_p.statistic, expected_kp_p, 1e-13, "KP Patell Z");
        assert_close(kp_b.statistic, expected_kp_b, 1e-13, "KP BMP t");
    }

    // 2. BMP event-induced variance invariance: scaling all SCAR_i by c > 0 leaves t_BMP unchanged!
    let bmp_orig = bmp_t(&event_returns, false).expect("bmp_orig");
    let mut scaled_returns = event_returns.clone();
    for ev in &mut scaled_returns {
        ev.scar *= 2.5;
    }
    let bmp_scaled = bmp_t(&scaled_returns, false).expect("bmp_scaled");
    assert_close(
        bmp_orig.statistic,
        bmp_scaled.statistic,
        1e-13,
        "BMP variance-scale invariance",
    );

    // 3. Cross-sectional t and Brown-Warner CDA sanity checks.
    let cars: Vec<f64> = event_returns.iter().map(|e| e.car).collect();
    let cs = cross_sectional_t(&cars).expect("cs");
    assert!(cs.statistic.is_finite() && cs.p_value >= 0.0 && cs.p_value <= 1.0);
    let (_, caar, sum_aar) = aggregate_aar_caar(&event_returns, ev_win).expect("agg");
    assert_close(caar, sum_aar, 1e-14, "balanced CAAR == sum(AAR)");
    let cda = brown_warner_cda_t(&estimations, caar, ev_win.nominal_len()).expect("cda");
    assert!(cda.statistic.is_finite());
}

#[test]
fn corrado_rank_cowan_sign_and_bhar_tests() {
    let (factors, returns, events) = synthetic_ff6_panel(300, 30, 303, 0.1, 0.03, |_| 270);
    let est_win = EstimationWindow::new(-220, -11, 60);
    let ev_win = EventWindow::new(-3, 3, 1);

    let mut estimations = Vec::new();
    let mut event_returns = Vec::new();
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
        let ret = compute_event_returns(
            ev,
            &est,
            FactorModel::MarketModel,
            ev_win,
            ScarMethod::ExactCovariance,
            &returns,
            &factors,
        )
        .expect("ret");
        estimations.push(est);
        event_returns.push(ret);
    }

    // Corrado (1989) algebraic equivalence on balanced panel (T_i = T, N_r = N).
    let corrado = corrado_rank_test(&estimations, &event_returns, ev_win, 2).expect("corrado");
    let t_total = estimations[0].n_est + event_returns[0].abnormal_returns.len();
    assert_eq!(corrado.combined_days, t_total);

    // Direct textbook Corrado (1989) computation on day tau = 0.
    let n = events.len();
    let half_t = 0.5 * ((t_total + 1) as f64);
    let mut day_k_means = vec![0.0_f64; t_total];
    for i in 0..n {
        let mut combined = estimations[i].residuals.clone();
        combined.extend_from_slice(&event_returns[i].abnormal_returns);
        let ranks = mid_ranks(&combined).expect("ranks");
        for d in 0..t_total {
            day_k_means[d] += (ranks[d] - half_t) / (n as f64);
        }
    }
    let s_k = (day_k_means.iter().map(|v| v * v).sum::<f64>() / (t_total as f64)).sqrt();
    let tau0_idx = estimations[0].n_est + 3; // tau = 0 is offset 3 in [-3, +3]
    let z_tau0_expected = day_k_means[tau0_idx] / s_k;
    let z_tau0_actual = corrado
        .daily
        .iter()
        .find(|&&(tau, _)| tau == 0)
        .expect("tau=0")
        .1
        .statistic;
    assert_close(z_tau0_actual, z_tau0_expected, 1e-13, "Corrado 1989 tau=0");

    // Cowan (1992) generalized sign test.
    let cowan = cowan_generalized_sign_test(&estimations, &event_returns, ev_win).expect("cowan");
    let w = cowan.positive_count as f64;
    let p_hat = cowan.estimation_positive_fraction;
    let z_expected = (w - (n as f64) * p_hat) / ((n as f64) * p_hat * (1.0 - p_hat)).sqrt();
    assert_close(cowan.cumulative.statistic, z_expected, 1e-14, "Cowan Z");
    assert!(cowan.cumulative_exact_binomial_p >= 0.0 && cowan.cumulative_exact_binomial_p <= 1.0);

    // BHAR compounding including bank-failure equity wipeout (-1.0).
    let g_normal = compound_gross_return(&[0.05, -0.02, 0.03]).expect("gross");
    assert_close(g_normal, 1.05 * 0.98 * 1.03, 1e-14, "gross normal");
    let g_wipeout = compound_gross_return(&[0.05, -1.0, 0.20]).expect("wipeout");
    assert_close(g_wipeout, 0.0, 1e-15, "gross equity wipeout");

    // BHAR skewness-adjusted t & thread-count invariance of bootstrap.
    let bhar_ev = compute_bhar(
        &events,
        &event_returns,
        BharBenchmark::ModelExpected,
        &returns,
    )
    .expect("bhar");
    let b1 = bhar_skewness_adjusted_summary(bhar_ev.clone(), 500, 0.25, 777, 1).expect("b1");
    let b4 = bhar_skewness_adjusted_summary(bhar_ev, 500, 0.25, 777, 4).expect("b4");
    assert_eq!(b1.p_value_bootstrap, b4.p_value_bootstrap);

    // Matched-series BHAR mode.
    let bhar_matched = compute_bhar(
        &events,
        &event_returns,
        BharBenchmark::MatchedSeries,
        &returns,
    )
    .expect("bhar_matched");
    assert_eq!(bhar_matched.len(), events.len());
}

#[test]
fn calendar_time_portfolio_alpha_ols_wls_and_newey_west() {
    let (factors, returns, events) =
        synthetic_ff6_panel(400, 50, 404, 0.2, 0.005, |i| 50 + (i * 5) % 250);

    // EW + OLS + Classical vs Newey-West(0) vs Newey-West(auto).
    let cfg_cls = CalendarTimeConfig {
        model: FactorModel::FamaFrench5,
        holding_window: EventWindow::new(0, 20, 1),
        weighting: PortfolioWeighting::EqualWeighted,
        regression: CalendarTimeRegression::Ols,
        covariance: CovarianceEstimator::Classical,
        min_active_firms: 2,
        qr_rank_tol: None,
    };
    let periods =
        build_calendar_time_portfolio(&events, &returns, &factors, &cfg_cls).expect("periods");
    assert!(periods.len() > 20);
    let res_cls = run_calendar_time_alpha(&events, &returns, &factors, &cfg_cls).expect("cls");
    assert!(res_cls.newey_west_lag.is_none());

    let mut cfg_nw = cfg_cls.clone();
    cfg_nw.covariance = CovarianceEstimator::NeweyWest { max_lag: None };
    let res_nw = run_calendar_time_alpha(&events, &returns, &factors, &cfg_nw).expect("nw");
    assert_close(res_cls.alpha, res_nw.alpha, 1e-14, "CTPA alpha match");
    let expected_lag = (4.0 * ((res_nw.n_periods as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
    assert_eq!(res_nw.newey_west_lag, Some(expected_lag));

    // VW + WLS-Count + WLS-SqrtCount.
    let cfg_vw = CalendarTimeConfig {
        model: FactorModel::FamaFrench3,
        holding_window: EventWindow::new(0, 15, 1),
        weighting: PortfolioWeighting::ValueWeighted,
        regression: CalendarTimeRegression::WlsCount,
        covariance: CovarianceEstimator::NeweyWest { max_lag: Some(4) },
        min_active_firms: 1,
        qr_rank_tol: None,
    };
    let res_vw = run_calendar_time_alpha(&events, &returns, &factors, &cfg_vw).expect("vw");
    assert_eq!(res_vw.newey_west_lag, Some(4));
    assert!(res_vw.r_squared.is_finite());

    let mut cfg_wls_sqrt = cfg_vw;
    cfg_wls_sqrt.regression = CalendarTimeRegression::WlsSqrtCount;
    let res_sqrt =
        run_calendar_time_alpha(&events, &returns, &factors, &cfg_wls_sqrt).expect("wls_sqrt");
    assert!(res_sqrt.alpha.is_finite());
}

#[test]
fn engine_end_to_end_and_io_csv_roundtrip() {
    let (factors, returns, events) =
        synthetic_ff6_panel(300, 24, 505, 0.25, 0.02, |i| 260 + (i % 3) * 2);

    let cfg1 = StudyConfig {
        model: FactorModel::FamaFrench5,
        estimation_window: EstimationWindow::new(-220, -11, 60),
        event_window: EventWindow::new(-5, 5, 1),
        bhar_bootstrap_reps: 400,
        bhar_seed: 999,
        num_threads: Some(1),
        ..StudyConfig::default()
    };

    let mut cfg4 = cfg1.clone();
    cfg4.num_threads = Some(4);

    let ct_cfg = CalendarTimeConfig {
        model: FactorModel::FamaFrench5,
        holding_window: EventWindow::new(-5, 5, 1),
        min_active_firms: 2,
        ..CalendarTimeConfig::default()
    };

    let rep1 = EventStudyEngine::new(cfg1)
        .expect("eng1")
        .with_calendar_time(ct_cfg.clone())
        .run(&events, &returns, &factors)
        .expect("rep1");
    let rep4 = EventStudyEngine::new(cfg4)
        .expect("eng4")
        .with_calendar_time(ct_cfg)
        .run(&events, &returns, &factors)
        .expect("rep4");

    assert_eq!(rep1.n_included, 24);
    assert_close(rep1.caar, rep4.caar, 1e-15, "thread invariance caar");
    assert_close(
        rep1.parametric.patell_z.statistic,
        rep4.parametric.patell_z.statistic,
        1e-15,
        "thread invariance patell",
    );
    assert_close(
        rep1.parametric.bmp_t.statistic,
        rep4.parametric.bmp_t.statistic,
        1e-15,
        "thread invariance bmp",
    );
    assert_close(
        rep1.parametric.kp_bmp_t.statistic,
        rep4.parametric.kp_bmp_t.statistic,
        1e-13,
        "thread invariance kp_bmp",
    );
    assert_close(
        rep1.nonparametric.corrado_rank.cumulative.statistic,
        rep4.nonparametric.corrado_rank.cumulative.statistic,
        1e-14,
        "thread invariance corrado",
    );
    assert_close(
        rep1.nonparametric.cowan_gsign.cumulative.statistic,
        rep4.nonparametric.cowan_gsign.cumulative.statistic,
        1e-15,
        "thread invariance cowan",
    );
    assert_eq!(rep1.bhar.p_value_bootstrap, rep4.bhar.p_value_bootstrap);
    assert!(rep1.calendar_time.is_some());

    // CSV parsing edge cases + full CSV disk round-trip.
    let csv_sample = "\u{feff}a,b,c\r\n\"hello, \"\"world\"\"\",1.5,NA\r\nplain,2.25,\n";
    let parsed = parse_csv(csv_sample).expect("parse_csv");
    assert_eq!(parsed.headers, vec!["a", "b", "c"]);
    assert_eq!(parsed.rows.len(), 2);
    assert_eq!(parsed.rows[0][0], "hello, \"world\"");
    assert_eq!(parsed.rows[1][2], "");

    assert_eq!(
        IsoDate::parse("2026-12-28").expect("iso"),
        IsoDate {
            year: 2026,
            month: 12,
            day: 28
        }
    );
    assert_eq!(json_escape_string("a\"b\\c"), "\"a\\\"b\\\\c\"");
    assert_eq!(json_format_f64(f64::NAN), "null");

    // Write synthetic panel to temporary directory and reload through CSV loaders.
    let tmp_dir = std::env::temp_dir().join("eventstudy_rs_io_test");
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let f_path = tmp_dir.join("factors.csv");
    let r_path = tmp_dir.join("returns.csv");
    let e_path = tmp_dir.join("events.csv");

    let mut f_rows = Vec::with_capacity(factors.n_days());
    for t in 0..factors.n_days() {
        f_rows.push(vec![
            factors.dates[t].clone(),
            format!("{:.15}", factors.rf.as_ref().expect("rf")[t]),
            format!("{:.15}", factors.mkt_excess.as_ref().expect("m")[t]),
            format!("{:.15}", factors.smb.as_ref().expect("s")[t]),
            format!("{:.15}", factors.hml.as_ref().expect("h")[t]),
            format!("{:.15}", factors.rmw.as_ref().expect("r")[t]),
            format!("{:.15}", factors.cma.as_ref().expect("c")[t]),
        ]);
    }
    write_csv_file(
        &f_path,
        &["date", "rf", "mkt_rf", "smb", "hml", "rmw", "cma"],
        &f_rows,
    )
    .expect("write factors");

    let mut r_rows = Vec::new();
    for s in 0..4 {
        for (t, date_str) in factors.dates.iter().enumerate() {
            r_rows.push(vec![
                date_str.clone(),
                returns.security_ids[s].clone(),
                format!("{:.15}", returns.get_return(s, t).expect("ret")),
            ]);
        }
    }
    write_csv_file(&r_path, &["date", "security_id", "return"], &r_rows).expect("write returns");

    let mut e_rows = Vec::new();
    for ev in &events[..4] {
        e_rows.push(vec![
            ev.event_id.clone(),
            returns.security_ids[ev.security_idx].clone(),
            factors.dates[ev.event_day_idx].clone(),
        ]);
    }
    write_csv_file(&e_path, &["event_id", "security_id", "event_date"], &e_rows)
        .expect("write events");

    let loaded_f = load_factor_panel_csv(&f_path).expect("load_f");
    let loaded_r = load_return_panel_csv(&r_path, &loaded_f.dates).expect("load_r");
    let loaded_e =
        load_events_csv(&e_path, &loaded_f.dates, &loaded_r.security_ids).expect("load_e");

    let cfg_io = StudyConfig {
        estimation_window: EstimationWindow::new(-220, -11, 60),
        event_window: EventWindow::new(-5, 5, 1),
        bhar_bootstrap_reps: 0,
        ..StudyConfig::default()
    };
    let rep_io = EventStudyEngine::new(cfg_io)
        .expect("eng_io")
        .run(&loaded_e, &loaded_r, &loaded_f)
        .expect("run_io");
    assert_eq!(rep_io.n_included, 4);
    assert!(rep_io.caar.is_finite());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn rng_samplers_empirical_moments() {
    let mut rng = Xoshiro256PlusPlus::from_seed(12345);
    let n = 20_000;
    let mut g_sum = 0.0;
    let mut b_sum = 0.0;
    let mut t_sum = 0.0;
    for _ in 0..n {
        g_sum += rng.next_gamma(2.5, 2.0).expect("gamma");
        b_sum += rng.next_beta(2.0, 5.0).expect("beta");
        t_sum += rng.next_student_t(10.0).expect("student_t");
    }
    // E[Gamma(2.5, 2.0)] = 5.0, E[Beta(2, 5)] = 2/7, E[t(10)] = 0.0
    assert_close(g_sum / (n as f64), 5.0, 0.1, "gamma mean");
    assert_close(b_sum / (n as f64), 2.0 / 7.0, 0.01, "beta mean");
    assert_close(t_sum / (n as f64), 0.0, 0.05, "student_t mean");

    let dir = rng.next_dirichlet(&[1.0, 2.0, 3.0]).expect("dirichlet");
    assert_close(dir.iter().sum(), 1.0, 1e-14, "dirichlet sum");
}
