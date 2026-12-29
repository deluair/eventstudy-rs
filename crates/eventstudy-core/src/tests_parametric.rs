//! Parametric event-study test statistics: Cross-Sectional t, Brown-Warner CDA,
//! Patell (1976), Boehmer-Musumeci-Poulsen (1991, BMP), Kolari-Pynnonen (2010, RFS)
//! exact residual correlation adjustment, and Lyon-Barber-Tsai (1999) BHAR skewness-adjusted t.

use std::collections::BTreeMap;

use crate::error::{EventstudyError, Result};
use crate::linalg::{
    add_unrolled4, all_finite_unrolled4, axpy_centered_unrolled4, axpy_unrolled4, dot_unrolled4,
    mean_and_norm_sq_centered_unrolled4, neumaier_add, neumaier_sum, pearson_corr_unrolled4,
    sum_and_sum_sq_unrolled4, sum_sq_unrolled4, Matrix,
};
use crate::ols::EventEstimation;
use crate::returns::{BharEventResult, BharSummary, EventReturnSeries};
use crate::rng::{FastMod64, Xoshiro256PlusPlus};
use crate::stats::{
    normal_two_sided_p, sample_moments, sample_moments_finite_with_approx_mean,
    student_t_two_sided_p,
};
use crate::types::{KpOverlapWeighting, PatellScaling, StudyConfig, TestStatistic};

/// Diagnostics from the exact Kolari & Pynnonen (2010) cross-event residual correlation analysis.
#[derive(Debug, Clone)]
pub struct CorrelationMatrixSummary {
    /// Number of events `N`.
    pub n_events: usize,
    /// Total unordered event pairs `N * (N - 1) / 2`.
    pub total_pairs: usize,
    /// Number of unordered pairs with overlapping estimation days `m_ij >= min_overlap`.
    pub overlapping_pairs: usize,
    /// Number of distinct calendar-mask cohorts used by the exact cohort-sum algorithm.
    pub n_cohorts: usize,
    /// Mean off-diagonal residual correlation `r_bar = (2 / (N(N-1))) * sum_{i<j} rho_ij`.
    pub mean_correlation: f64,
    /// Kolari-Pynnonen Patell variance inflation factor `1 + (N - 1) * r_bar`.
    pub patell_vif: f64,
    /// Kolari-Pynnonen BMP adjustment multiplier `sqrt((1 - r_bar) / (1 + (N - 1) * r_bar))`.
    pub bmp_adjustment_factor: f64,
    /// Optional materialized dense `N x N` symmetric residual correlation matrix `R_hat`
    /// (populated only when [`StudyConfig::compute_full_correlation_matrix`] is `true`).
    pub full_matrix: Option<Matrix>,
}

/// Parametric test results for a single relative event day `tau`.
#[derive(Debug, Clone)]
pub struct DailyParametricTests {
    /// Relative event day `tau`.
    pub relative_day: isize,
    /// Cross-sectional t-test on `AR_{i,tau}`.
    pub cross_sectional_t: TestStatistic,
    /// Brown-Warner (1980, 1985) Crude Dependence Adjustment t-test on `AAR_tau`.
    pub cda_t: TestStatistic,
    /// Patell (1976) standardized residual Z-test on `SAR_{i,tau}`.
    pub patell_z: TestStatistic,
    /// Boehmer-Musumeci-Poulsen (1991) standardized cross-sectional t-test on `SAR_{i,tau}`.
    pub bmp_t: TestStatistic,
    /// Kolari-Pynnonen (2010) cross-correlation adjusted Patell Z-test.
    pub kp_patell_z: TestStatistic,
    /// Kolari-Pynnonen (2010) cross-correlation adjusted BMP t-test.
    pub kp_bmp_t: TestStatistic,
}

/// Complete battery of cumulative and daily parametric event-study test statistics.
#[derive(Debug, Clone)]
pub struct ParametricTestBattery {
    /// Cross-sectional t-test on `CAR_i`.
    pub cross_sectional_t: TestStatistic,
    /// Brown-Warner (1980, 1985) Crude Dependence Adjustment t-test on `CAAR`.
    pub cda_t: TestStatistic,
    /// Patell (1976) standardized cumulative residual Z-test.
    pub patell_z: TestStatistic,
    /// Boehmer-Musumeci-Poulsen (1991) standardized cross-sectional t-test.
    pub bmp_t: TestStatistic,
    /// Kolari-Pynnonen (2010) cross-correlation adjusted Patell Z-test.
    pub kp_patell_z: TestStatistic,
    /// Kolari-Pynnonen (2010) cross-correlation adjusted BMP t-test.
    pub kp_bmp_t: TestStatistic,
    /// Exact residual correlation diagnostics underlying Kolari-Pynnonen adjustments.
    pub correlation_summary: CorrelationMatrixSummary,
    /// Per-day parametric test statistics for every relative day `tau in [tau_1, tau_2]`.
    pub daily: Vec<DailyParametricTests>,
}

/// Computes the conventional Cross-Sectional t-statistic on a slice of abnormal returns (`CAR_i` or `AR_{i,tau}`).
pub fn cross_sectional_t(values: &[f64]) -> Result<TestStatistic> {
    let n = values.len();
    if n < 2 {
        return Err(EventstudyError::InsufficientEvents {
            found: n,
            required: 2,
        });
    }
    let moments = sample_moments(values)?;
    if !moments.std_dev.is_finite() || moments.std_dev <= 0.0 {
        return Err(EventstudyError::DegenerateVariance {
            context: "cross_sectional_t".to_string(),
            value: moments.variance,
        });
    }
    let t_stat = moments.mean / (moments.std_dev / (n as f64).sqrt());
    let df = (n - 1) as f64;
    let p_value = student_t_two_sided_p(t_stat, df)?;
    let p_value_normal = normal_two_sided_p(t_stat)?;
    Ok(TestStatistic {
        name: "cross_sectional_t",
        statistic: t_stat,
        p_value,
        p_value_normal,
        degrees_of_freedom: Some(df),
        n_events: n,
    })
}

/// Computes the estimation-window CDA time-series standard deviation `S_CDA` and
/// active estimation-day count `L_1^*` using contiguous difference-array counts and
/// 4x-unrolled block-compensated sums (zero `BTreeMap` or `Vec<Vec<f64>>` allocations).
fn compute_cda_std(
    estimations: &[EventEstimation],
    event_day_indices: Option<&[isize]>,
    num_threads: usize,
) -> Result<(f64, usize)> {
    let n = estimations.len();
    if n == 0 {
        return Err(EventstudyError::InsufficientEvents {
            found: 0,
            required: 1,
        });
    }

    let mut min_rel = isize::MAX;
    let mut max_rel = isize::MIN;
    let mut ref_days = Vec::with_capacity(n);
    let mut is_contig_flags = Vec::with_capacity(n);

    for (idx, est) in estimations.iter().enumerate() {
        if est.est_calendar_indices.len() != est.residuals.len() {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!(
                    "est_calendar_indices len {}",
                    est.est_calendar_indices.len()
                ),
                actual: format!("residuals len {}", est.residuals.len()),
            });
        }
        if est.est_calendar_indices.is_empty() {
            ref_days.push(0);
            is_contig_flags.push(true);
            continue;
        }
        let first_cal = est.est_calendar_indices[0];
        let last_cal = *est.est_calendar_indices.last().ok_or_else(|| {
            EventstudyError::InsufficientObservations {
                context: format!("CDA estimation window for '{}'", est.event_id),
                found: 0,
                required: 1,
            }
        })?;
        let ref_day = match event_day_indices {
            Some(days) => days[idx],
            None => last_cal as isize,
        };
        ref_days.push(ref_day);
        let contig =
            last_cal >= first_cal && (last_cal - first_cal + 1) == est.est_calendar_indices.len();
        is_contig_flags.push(contig);
        if contig {
            min_rel = min_rel.min((first_cal as isize) - ref_day);
            max_rel = max_rel.max((last_cal as isize) - ref_day);
        } else {
            for &cal_day in &est.est_calendar_indices {
                let rel = (cal_day as isize) - ref_day;
                min_rel = min_rel.min(rel);
                max_rel = max_rel.max(rel);
            }
        }
    }

    if min_rel > max_rel {
        return Err(EventstudyError::InsufficientObservations {
            context: "brown_warner_cda_t estimation days".to_string(),
            found: 0,
            required: 2,
        });
    }

    let span = (max_rel - min_rel + 1) as usize;
    let threads = if n >= 512 {
        num_threads.max(1).min(n / 128).max(1)
    } else {
        1
    };

    const FLUSH_BLOCK: usize = 256;
    let run_range = |start: usize, end: usize| -> (Vec<f64>, Vec<f64>, Vec<isize>, Vec<usize>) {
        let mut blk_sums = vec![0.0_f64; span];
        let mut acc_sums = vec![0.0_f64; span];
        let mut acc_comps = vec![0.0_f64; span];
        let mut diff_counts = vec![0isize; span + 1];
        let mut sparse_counts = vec![0usize; span];
        let mut in_blk = 0usize;

        for idx in start..end {
            let est = &estimations[idx];
            let m = est.residuals.len();
            if m == 0 {
                continue;
            }
            let ref_day = ref_days[idx];
            if is_contig_flags[idx] && all_finite_unrolled4(&est.residuals) {
                let base = ((est.est_calendar_indices[0] as isize) - ref_day - min_rel) as usize;
                add_unrolled4(&mut blk_sums[base..base + m], &est.residuals);
                diff_counts[base] += 1;
                diff_counts[base + m] -= 1;
            } else {
                for (&cal_day, &resid) in est.est_calendar_indices.iter().zip(est.residuals.iter())
                {
                    if !resid.is_finite() {
                        continue;
                    }
                    let slot = ((cal_day as isize) - ref_day - min_rel) as usize;
                    blk_sums[slot] += resid;
                    sparse_counts[slot] += 1;
                }
            }
            in_blk += 1;
            if in_blk == FLUSH_BLOCK {
                for slot in 0..span {
                    if blk_sums[slot] != 0.0 {
                        neumaier_add(&mut acc_sums[slot], &mut acc_comps[slot], blk_sums[slot]);
                        blk_sums[slot] = 0.0;
                    }
                }
                in_blk = 0;
            }
        }
        if in_blk > 0 {
            for slot in 0..span {
                if blk_sums[slot] != 0.0 {
                    neumaier_add(&mut acc_sums[slot], &mut acc_comps[slot], blk_sums[slot]);
                }
            }
        }
        (acc_sums, acc_comps, diff_counts, sparse_counts)
    };

    let mut sums = vec![0.0_f64; span];
    let mut comps = vec![0.0_f64; span];
    let mut counts = vec![0usize; span];

    if threads == 1 {
        let (ls, lc, ldiff, lsp) = run_range(0, n);
        let mut run_cnt = 0isize;
        for slot in 0..span {
            run_cnt += ldiff[slot];
            sums[slot] = ls[slot];
            comps[slot] = lc[slot];
            counts[slot] = (run_cnt as usize) + lsp[slot];
        }
    } else {
        let chunk_size = n.div_ceil(threads);
        let partials = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let s = tid * chunk_size;
                if s >= n {
                    break;
                }
                let e = (s + chunk_size).min(n);
                handles.push(scope.spawn(move || run_range(s, e)));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                out.push(h.join());
            }
            out
        });
        for p in partials {
            let (ls, lc, ldiff, lsp) = p.map_err(|_| EventstudyError::InvalidParameter {
                name: "brown_warner_cda_worker",
                message: "worker thread panicked during CDA accumulation".to_string(),
            })?;
            let mut run_cnt = 0isize;
            for slot in 0..span {
                run_cnt += ldiff[slot];
                let c = (run_cnt as usize) + lsp[slot];
                if c > 0 {
                    neumaier_add(&mut sums[slot], &mut comps[slot], ls[slot] + lc[slot]);
                    counts[slot] += c;
                }
            }
        }
    }

    let mut daily_means = Vec::with_capacity(span);
    for slot in 0..span {
        if counts[slot] > 0 {
            daily_means.push((sums[slot] + comps[slot]) / (counts[slot] as f64));
        }
    }

    let l1_star = daily_means.len();
    if l1_star < 2 {
        return Err(EventstudyError::InsufficientObservations {
            context: "brown_warner_cda_t estimation days".to_string(),
            found: l1_star,
            required: 2,
        });
    }
    let moments = sample_moments(&daily_means)?;
    if !moments.std_dev.is_finite() || moments.std_dev <= 0.0 {
        return Err(EventstudyError::DegenerateVariance {
            context: "brown_warner_cda_t".to_string(),
            value: moments.variance,
        });
    }
    Ok((moments.std_dev, l1_star))
}

fn cda_from_std(
    s_cda: f64,
    l1_star: usize,
    n_events: usize,
    caar_or_aar: f64,
    window_len: usize,
) -> Result<TestStatistic> {
    if window_len == 0 {
        return Err(EventstudyError::InvalidParameter {
            name: "window_len",
            message: "CDA window_len must be >= 1".to_string(),
        });
    }
    if !caar_or_aar.is_finite() {
        return Err(EventstudyError::NonFiniteInput {
            context: "brown_warner_cda_t".to_string(),
        });
    }
    let t_stat = caar_or_aar / ((window_len as f64).sqrt() * s_cda);
    let df = (l1_star - 1) as f64;
    let p_value = student_t_two_sided_p(t_stat, df)?;
    let p_value_normal = normal_two_sided_p(t_stat)?;
    Ok(TestStatistic {
        name: "cda_t",
        statistic: t_stat,
        p_value,
        p_value_normal,
        degrees_of_freedom: Some(df),
        n_events,
    })
}

/// Computes the Brown & Warner (1980, 1985) Crude Dependence Adjustment (CDA) t-statistic.
pub fn brown_warner_cda_t(
    estimations: &[EventEstimation],
    caar_or_aar: f64,
    window_len: usize,
) -> Result<TestStatistic> {
    let (s_cda, l1_star) = compute_cda_std(estimations, None, 1)?;
    cda_from_std(s_cda, l1_star, estimations.len(), caar_or_aar, window_len)
}

/// Internal Patell Z helper over `(dof_i, standardized_return_i)` pairs.
fn patell_z_from_pairs(pairs: &[(usize, f64)], scaling: PatellScaling) -> Result<TestStatistic> {
    let n = pairs.len();
    if n == 0 {
        return Err(EventstudyError::InsufficientEvents {
            found: 0,
            required: 1,
        });
    }
    for &(dof, s) in pairs {
        if dof <= 2 {
            return Err(EventstudyError::InsufficientDegreesOfFreedom {
                context: "patell_z".to_string(),
                dof: dof as isize,
                required: 3,
            });
        }
        if !s.is_finite() {
            return Err(EventstudyError::NonFiniteInput {
                context: "patell_z".to_string(),
            });
        }
    }

    let z_stat = match scaling {
        PatellScaling::SumVariance => {
            let num = neumaier_sum(pairs.iter().map(|&(_, s)| s));
            let var_sum = neumaier_sum(
                pairs
                    .iter()
                    .map(|&(dof, _)| (dof as f64) / ((dof - 2) as f64)),
            );
            num / var_sum.sqrt()
        }
        PatellScaling::UnitRescaled => {
            let num = neumaier_sum(pairs.iter().map(|&(dof, s)| {
                let scale = (((dof - 2) as f64) / (dof as f64)).sqrt();
                s * scale
            }));
            num / (n as f64).sqrt()
        }
    };

    let p_norm = normal_two_sided_p(z_stat)?;
    Ok(TestStatistic {
        name: "patell_z",
        statistic: z_stat,
        p_value: p_norm,
        p_value_normal: p_norm,
        degrees_of_freedom: None,
        n_events: n,
    })
}

/// Computes the Patell (1976) Standardized Residual Z-statistic across events.
pub fn patell_z(
    estimations: &[EventEstimation],
    event_returns: &[EventReturnSeries],
    scaling: PatellScaling,
) -> Result<TestStatistic> {
    if estimations.len() != event_returns.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("estimations len {}", estimations.len()),
            actual: format!("event_returns len {}", event_returns.len()),
        });
    }
    let pairs: Vec<(usize, f64)> = estimations
        .iter()
        .zip(event_returns.iter())
        .map(|(est, ev)| (est.dof, ev.scar))
        .collect();
    patell_z_from_pairs(&pairs, scaling)
}

/// Internal BMP t helper over standardized values `z_i`.
fn bmp_t_from_values(z_vals: &[f64]) -> Result<TestStatistic> {
    let n = z_vals.len();
    if n < 2 {
        return Err(EventstudyError::InsufficientEvents {
            found: n,
            required: 2,
        });
    }
    let moments = sample_moments(z_vals)?;
    if !moments.std_dev.is_finite() || moments.std_dev <= 0.0 {
        return Err(EventstudyError::DegenerateVariance {
            context: "bmp_t".to_string(),
            value: moments.variance,
        });
    }
    let t_stat = (n as f64).sqrt() * moments.mean / moments.std_dev;
    let df = (n - 1) as f64;
    let p_value = student_t_two_sided_p(t_stat, df)?;
    let p_value_normal = normal_two_sided_p(t_stat)?;
    Ok(TestStatistic {
        name: "bmp_t",
        statistic: t_stat,
        p_value,
        p_value_normal,
        degrees_of_freedom: Some(df),
        n_events: n,
    })
}

/// Computes the Boehmer, Musumeci & Poulsen (1991, BMP) Standardized Cross-Sectional t-statistic.
pub fn bmp_t(
    event_returns: &[EventReturnSeries],
    use_dof_rescaling: bool,
) -> Result<TestStatistic> {
    if event_returns.len() < 2 {
        return Err(EventstudyError::InsufficientEvents {
            found: event_returns.len(),
            required: 2,
        });
    }
    let mut z_vals = Vec::with_capacity(event_returns.len());
    for ev in event_returns {
        if use_dof_rescaling {
            let v = ev.scar_dof_rescaled.ok_or_else(|| {
                EventstudyError::InsufficientDegreesOfFreedom {
                    context: format!("bmp_t DOF rescaling for '{}'", ev.event_id),
                    dof: 2,
                    required: 3,
                }
            })?;
            z_vals.push(v);
        } else {
            z_vals.push(ev.scar);
        }
    }
    bmp_t_from_values(&z_vals)
}

/// Checks whether a strictly increasing slice forms a contiguous `first..=last` range.
#[inline]
fn is_contiguous_range(days: &[usize]) -> bool {
    match (days.first(), days.last()) {
        (Some(&first), Some(&last)) => last >= first && (last - first + 1) == days.len(),
        _ => true,
    }
}

/// Two-pointer intersection of two strictly increasing slices into reusable scratch buffers.
#[inline]
fn sorted_intersection_into(
    a: &[usize],
    b: &[usize],
    pos_a: &mut Vec<usize>,
    pos_b: &mut Vec<usize>,
) {
    pos_a.clear();
    pos_b.clear();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                pos_a.push(i);
                pos_b.push(j);
                i += 1;
                j += 1;
            }
        }
    }
}

/// Two-pointer count of common elements in two strictly increasing slices.
#[inline]
fn sorted_intersection_count(a: &[usize], b: &[usize]) -> usize {
    if let (Some(&a0), Some(&a1), Some(&b0), Some(&b1)) = (a.first(), a.last(), b.first(), b.last())
    {
        if a1 < b0 || b1 < a0 {
            return 0;
        }
        if is_contiguous_range(a) && is_contiguous_range(b) {
            let start = a0.max(b0);
            let end = a1.min(b1);
            return end - start + 1;
        }
    } else {
        return 0;
    }
    let (mut i, mut j, mut count) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

/// Fused 4x-unrolled SIMD normalization and accumulation directly into `acc`:
/// `acc[k] += (x[k] - mean(x)) / ||x - mean(x)||_2`.
///
/// Uses a single-pass `(sum, sum_sq)` fast path when cancellation is at most 1 bit
/// (`norm_sq > 0.5 * sum_sq`), deferring subtraction of the scalar mean bias to the
/// caller once per cohort (`Some(bias_delta)`). Falls back to exact two-pass centering
/// otherwise (returning `Some(0.0)`), or `None` when variance is zero/non-finite.
#[inline]
fn accumulate_normalized_slice(x: &[f64], acc: &mut [f64]) -> Option<f64> {
    let m = x.len();
    if m < 2 {
        return None;
    }
    let (s1, s2) = sum_and_sum_sq_unrolled4(x);
    let mf = m as f64;
    let raw_norm_sq = s2 - (s1 * s1) / mf;
    if raw_norm_sq > 0.5 * s2
        && s2.is_finite()
        && raw_norm_sq.is_finite()
        && (1e-200..=1e200).contains(&raw_norm_sq)
    {
        let inv_norm = 1.0 / raw_norm_sq.sqrt();
        axpy_unrolled4(&mut acc[..m], inv_norm, x);
        return Some(inv_norm * (s1 / mf));
    }
    let (mean, norm_sq) = mean_and_norm_sq_centered_unrolled4(x);
    if !norm_sq.is_finite() || norm_sq <= 0.0 {
        return None;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    axpy_centered_unrolled4(&mut acc[..m], inv_norm, x, mean);
    Some(0.0)
}

/// Gathers `residuals[positions[k]]` into `gather_buf` and fuses SIMD normalization into `acc`.
#[inline]
fn accumulate_normalized_subset(
    residuals: &[f64],
    positions: &[usize],
    gather_buf: &mut Vec<f64>,
    acc: &mut [f64],
) -> Option<f64> {
    let m = positions.len();
    if m < 2 {
        return None;
    }
    gather_buf.clear();
    gather_buf.reserve(m.saturating_sub(gather_buf.capacity()));
    for &p in positions {
        gather_buf.push(residuals[p]);
    }
    accumulate_normalized_slice(gather_buf, acc)
}

/// Reusable per-thread scratch buffers for pairwise residual correlation evaluation.
#[derive(Default)]
struct PairwiseCorrScratch {
    pos_i: Vec<usize>,
    pos_j: Vec<usize>,
    buf_i: Vec<f64>,
    buf_j: Vec<f64>,
}

/// Exact pairwise Pearson correlation between two events' estimation residuals over
/// `E_i ∩ E_j` (with optional event-window overlap scaling), reusing caller scratch buffers.
fn pairwise_residual_correlation_with_buf(
    est_i: &EventEstimation,
    est_j: &EventEstimation,
    ev_i: &EventReturnSeries,
    ev_j: &EventReturnSeries,
    weighting: KpOverlapWeighting,
    min_overlap: usize,
    scratch: &mut PairwiseCorrScratch,
) -> f64 {
    let days_i = &est_i.est_calendar_indices;
    let days_j = &est_j.est_calendar_indices;
    let (Some(&i0), Some(&i1), Some(&j0), Some(&j1)) =
        (days_i.first(), days_i.last(), days_j.first(), days_j.last())
    else {
        return 0.0;
    };
    if i1 < j0 || j1 < i0 {
        return 0.0;
    }
    let weight = match weighting {
        KpOverlapWeighting::EstimationOnly => 1.0,
        KpOverlapWeighting::EventWindowOverlap => {
            let w_ij = sorted_intersection_count(
                &ev_i.event_calendar_indices,
                &ev_j.event_calendar_indices,
            );
            if w_ij == 0 {
                return 0.0;
            }
            let w_i = ev_i.event_calendar_indices.len() as f64;
            let w_j = ev_j.event_calendar_indices.len() as f64;
            (w_ij as f64) / (w_i * w_j).sqrt()
        }
    };

    if is_contiguous_range(days_i) && is_contiguous_range(days_j) {
        let ov_start = i0.max(j0);
        let ov_end = i1.min(j1);
        let m = ov_end - ov_start + 1;
        if m < min_overlap {
            return 0.0;
        }
        let off_i = ov_start - i0;
        let off_j = ov_start - j0;
        let rho = pearson_corr_unrolled4(
            &est_i.residuals[off_i..off_i + m],
            &est_j.residuals[off_j..off_j + m],
        );
        return weight * rho;
    }

    sorted_intersection_into(days_i, days_j, &mut scratch.pos_i, &mut scratch.pos_j);
    let m = scratch.pos_i.len();
    if m < min_overlap {
        return 0.0;
    }
    scratch.buf_i.clear();
    scratch.buf_j.clear();
    for (&pi, &pj) in scratch.pos_i.iter().zip(scratch.pos_j.iter()) {
        scratch.buf_i.push(est_i.residuals[pi]);
        scratch.buf_j.push(est_j.residuals[pj]);
    }
    weight * pearson_corr_unrolled4(&scratch.buf_i, &scratch.buf_j)
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum CalendarMaskKey {
    Empty,
    Contiguous(usize, usize),
    Sparse(Vec<usize>),
}

impl CalendarMaskKey {
    fn from_days(days: &[usize]) -> Self {
        match (days.first(), days.last()) {
            (None, _) => Self::Empty,
            (Some(&first), Some(&last)) if is_contiguous_range(days) => {
                Self::Contiguous(first, last)
            }
            _ => Self::Sparse(days.to_vec()),
        }
    }
}

struct Cohort {
    est_days: Vec<usize>,
    est_first: usize,
    est_last: usize,
    est_contiguous: bool,
    ev_days: Vec<usize>,
    members: Vec<usize>,
}

/// Computes exact Kolari & Pynnonen (2010) mean off-diagonal residual correlation `r_bar`
/// via the exact algebraic cohort-sum algorithm (and optionally materializes `R_hat`).
pub fn kolari_pynnonen_correlation_summary(
    estimations: &[EventEstimation],
    event_returns: &[EventReturnSeries],
    weighting: KpOverlapWeighting,
    min_overlap: usize,
    materialize_matrix: bool,
    num_threads: usize,
) -> Result<CorrelationMatrixSummary> {
    let n = estimations.len();
    if n != event_returns.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("estimations len {n}"),
            actual: format!("event_returns len {}", event_returns.len()),
        });
    }
    if n < 2 {
        return Err(EventstudyError::InsufficientEvents {
            found: n,
            required: 2,
        });
    }
    if min_overlap < 2 {
        return Err(EventstudyError::InvalidParameter {
            name: "min_overlap",
            message: "min_overlap must be >= 2".to_string(),
        });
    }

    // Partition events into cohorts sharing identical calendar masks without allocating
    // per-event index vectors for contiguous estimation/event windows.
    let mut cohort_map: BTreeMap<(CalendarMaskKey, CalendarMaskKey), Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let est_key = CalendarMaskKey::from_days(&estimations[i].est_calendar_indices);
        let ev_key = match weighting {
            KpOverlapWeighting::EstimationOnly => CalendarMaskKey::Empty,
            KpOverlapWeighting::EventWindowOverlap => {
                CalendarMaskKey::from_days(&event_returns[i].event_calendar_indices)
            }
        };
        cohort_map.entry((est_key, ev_key)).or_default().push(i);
    }

    let cohorts: Vec<Cohort> = cohort_map
        .into_iter()
        .map(|((est_key, ev_key), members)| {
            let rep = members[0];
            let (est_days, est_first, est_last, est_contiguous) = match est_key {
                CalendarMaskKey::Empty => (Vec::new(), 0, 0, true),
                CalendarMaskKey::Contiguous(first, last) => (Vec::new(), first, last, true),
                CalendarMaskKey::Sparse(v) => {
                    let first = v.first().copied().unwrap_or(0);
                    let last = v.last().copied().unwrap_or(0);
                    (v, first, last, false)
                }
            };
            let ev_days = match ev_key {
                CalendarMaskKey::Empty => Vec::new(),
                CalendarMaskKey::Contiguous(_, _) => {
                    event_returns[rep].event_calendar_indices.clone()
                }
                CalendarMaskKey::Sparse(v) => v,
            };
            Cohort {
                est_days,
                est_first,
                est_last,
                est_contiguous,
                ev_days,
                members,
            }
        })
        .collect();
    let n_cohorts = cohorts.len();

    let cohort_est_len = |c: &Cohort| -> usize {
        if c.est_contiguous {
            if c.est_last >= c.est_first
                && !c.members.is_empty()
                && !estimations[c.members[0]].est_calendar_indices.is_empty()
            {
                c.est_last - c.est_first + 1
            } else {
                0
            }
        } else {
            c.est_days.len()
        }
    };

    // Pre-filter active unordered cohort pairs (g, h) with g <= h that actually overlap
    // in estimation range (and event window when EventWindowOverlap) so workers stay balanced.
    let mut active_pairs: Vec<(usize, usize)> = Vec::new();
    for g in 0..n_cohorts {
        let cg = &cohorts[g];
        let g_len = cohort_est_len(cg);
        if g_len >= min_overlap
            && cg.members.len() >= 2
            && (weighting == KpOverlapWeighting::EstimationOnly || !cg.ev_days.is_empty())
        {
            active_pairs.push((g, g));
        }
        if g_len < min_overlap {
            continue;
        }
        for (h, ch) in cohorts.iter().enumerate().skip(g + 1) {
            if cohort_est_len(ch) < min_overlap {
                continue;
            }
            if cg.est_last < ch.est_first || ch.est_last < cg.est_first {
                continue;
            }
            let ov_bound = cg.est_last.min(ch.est_last) - cg.est_first.max(ch.est_first) + 1;
            if ov_bound < min_overlap {
                continue;
            }
            if weighting == KpOverlapWeighting::EventWindowOverlap
                && sorted_intersection_count(&cg.ev_days, &ch.ev_days) == 0
            {
                continue;
            }
            active_pairs.push((g, h));
        }
    }

    let (total_corr_sum, overlapping_pairs) = if active_pairs.is_empty() {
        (0.0_f64, 0usize)
    } else {
        let threads = num_threads.max(1).min(active_pairs.len());

        let worker_results: Result<Vec<(f64, usize)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            let pairs_ref = &active_pairs;
            let cohorts_ref = &cohorts;
            for tid in 0..threads {
                handles.push(scope.spawn(move || -> Result<(f64, usize)> {
                    let mut sum_corr = 0.0_f64;
                    let mut comp_corr = 0.0_f64;
                    let mut overlap_pairs = 0usize;
                    let mut sum_u = Vec::new();
                    let mut sum_v = Vec::new();
                    let mut gather_buf = Vec::new();
                    let mut pos_g = Vec::new();
                    let mut pos_h = Vec::new();

                    let mut idx = tid;
                    while idx < pairs_ref.len() {
                        let (g, h) = pairs_ref[idx];
                        idx += threads;
                        let cg = &cohorts_ref[g];
                        if g == h {
                            let m_gg = if cg.est_contiguous {
                                cg.est_last - cg.est_first + 1
                            } else {
                                cg.est_days.len()
                            };
                            let k_g = cg.members.len();
                            overlap_pairs += k_g * (k_g - 1) / 2;
                            sum_u.clear();
                            sum_u.resize(m_gg, 0.0);
                            let mut nonzero_count = 0usize;
                            let mut bias_u = 0.0_f64;
                            for &i in &cg.members {
                                if let Some(b) = accumulate_normalized_slice(
                                    &estimations[i].residuals,
                                    &mut sum_u,
                                ) {
                                    nonzero_count += 1;
                                    bias_u += b;
                                }
                            }
                            if bias_u != 0.0 {
                                for v in &mut sum_u {
                                    *v -= bias_u;
                                }
                            }
                            let norm_sq = sum_sq_unrolled4(&sum_u);
                            let pair_sum = 0.5 * (norm_sq - (nonzero_count as f64));
                            neumaier_add(&mut sum_corr, &mut comp_corr, pair_sum);
                        } else {
                            let ch = &cohorts_ref[h];
                            let weight = match weighting {
                                KpOverlapWeighting::EstimationOnly => 1.0,
                                KpOverlapWeighting::EventWindowOverlap => {
                                    let w_gh = sorted_intersection_count(&cg.ev_days, &ch.ev_days);
                                    if w_gh == 0 {
                                        continue;
                                    }
                                    (w_gh as f64)
                                        / ((cg.ev_days.len() as f64) * (ch.ev_days.len() as f64))
                                            .sqrt()
                                }
                            };

                            if cg.est_contiguous && ch.est_contiguous {
                                let ov_start = cg.est_first.max(ch.est_first);
                                let ov_end = cg.est_last.min(ch.est_last);
                                let m_gh = ov_end - ov_start + 1;
                                if m_gh < min_overlap {
                                    continue;
                                }
                                overlap_pairs += cg.members.len() * ch.members.len();
                                let off_g = ov_start - cg.est_first;
                                let off_h = ov_start - ch.est_first;

                                if cg.members.len() == 1 && ch.members.len() == 1 {
                                    let rho = pearson_corr_unrolled4(
                                        &estimations[cg.members[0]].residuals[off_g..off_g + m_gh],
                                        &estimations[ch.members[0]].residuals[off_h..off_h + m_gh],
                                    );
                                    neumaier_add(&mut sum_corr, &mut comp_corr, weight * rho);
                                } else {
                                    sum_u.clear();
                                    sum_u.resize(m_gh, 0.0);
                                    sum_v.clear();
                                    sum_v.resize(m_gh, 0.0);

                                    let mut bias_u = 0.0_f64;
                                    for &i in &cg.members {
                                        let slice = &estimations[i].residuals[off_g..off_g + m_gh];
                                        if let Some(b) =
                                            accumulate_normalized_slice(slice, &mut sum_u)
                                        {
                                            bias_u += b;
                                        }
                                    }
                                    if bias_u != 0.0 {
                                        for v in &mut sum_u {
                                            *v -= bias_u;
                                        }
                                    }
                                    let mut bias_v = 0.0_f64;
                                    for &j in &ch.members {
                                        let slice = &estimations[j].residuals[off_h..off_h + m_gh];
                                        if let Some(b) =
                                            accumulate_normalized_slice(slice, &mut sum_v)
                                        {
                                            bias_v += b;
                                        }
                                    }
                                    if bias_v != 0.0 {
                                        for v in &mut sum_v {
                                            *v -= bias_v;
                                        }
                                    }

                                    let dot = dot_unrolled4(&sum_u, &sum_v);
                                    neumaier_add(&mut sum_corr, &mut comp_corr, weight * dot);
                                }
                            } else {
                                let days_g = if cg.est_contiguous {
                                    &estimations[cg.members[0]].est_calendar_indices
                                } else {
                                    &cg.est_days
                                };
                                let days_h = if ch.est_contiguous {
                                    &estimations[ch.members[0]].est_calendar_indices
                                } else {
                                    &ch.est_days
                                };
                                sorted_intersection_into(days_g, days_h, &mut pos_g, &mut pos_h);
                                let m_gh = pos_g.len();
                                if m_gh < min_overlap {
                                    continue;
                                }
                                overlap_pairs += cg.members.len() * ch.members.len();

                                sum_u.clear();
                                sum_u.resize(m_gh, 0.0);
                                sum_v.clear();
                                sum_v.resize(m_gh, 0.0);

                                let mut bias_u = 0.0_f64;
                                for &i in &cg.members {
                                    if let Some(b) = accumulate_normalized_subset(
                                        &estimations[i].residuals,
                                        &pos_g,
                                        &mut gather_buf,
                                        &mut sum_u,
                                    ) {
                                        bias_u += b;
                                    }
                                }
                                if bias_u != 0.0 {
                                    for v in &mut sum_u {
                                        *v -= bias_u;
                                    }
                                }
                                let mut bias_v = 0.0_f64;
                                for &j in &ch.members {
                                    if let Some(b) = accumulate_normalized_subset(
                                        &estimations[j].residuals,
                                        &pos_h,
                                        &mut gather_buf,
                                        &mut sum_v,
                                    ) {
                                        bias_v += b;
                                    }
                                }
                                if bias_v != 0.0 {
                                    for v in &mut sum_v {
                                        *v -= bias_v;
                                    }
                                }

                                let dot = dot_unrolled4(&sum_u, &sum_v);
                                neumaier_add(&mut sum_corr, &mut comp_corr, weight * dot);
                            }
                        }
                    }
                    Ok((sum_corr + comp_corr, overlap_pairs))
                }));
            }

            let mut out = Vec::with_capacity(handles.len());
            for handle in handles {
                let res = handle
                    .join()
                    .map_err(|_| EventstudyError::InvalidParameter {
                        name: "kolari_pynnonen_worker",
                        message: "worker thread panicked during cohort-sum correlation".to_string(),
                    })??;
                out.push(res);
            }
            Ok(out)
        });

        let worker_results = worker_results?;
        let corr_sum = neumaier_sum(worker_results.iter().map(|&(s, _)| s));
        let ov_pairs: usize = worker_results.iter().map(|&(_, c)| c).sum();
        (corr_sum, ov_pairs)
    };
    let total_pairs = n * (n - 1) / 2;
    let mean_correlation = total_corr_sum / (total_pairs as f64);

    let patell_vif = 1.0 + ((n - 1) as f64) * mean_correlation;
    if !patell_vif.is_finite() || patell_vif <= 0.0 {
        return Err(EventstudyError::InvalidVariance {
            context: "kolari_pynnonen patell_vif = 1 + (N - 1) * r_bar".to_string(),
            value: patell_vif,
        });
    }
    let one_minus_r = 1.0 - mean_correlation;
    if !one_minus_r.is_finite() || one_minus_r <= 0.0 {
        return Err(EventstudyError::InvalidVariance {
            context: "kolari_pynnonen (1 - r_bar)".to_string(),
            value: one_minus_r,
        });
    }
    let bmp_adjustment_factor = (one_minus_r / patell_vif).sqrt();

    let full_matrix = if materialize_matrix {
        Some(kolari_pynnonen_full_matrix(
            estimations,
            event_returns,
            weighting,
            min_overlap,
            num_threads,
        )?)
    } else {
        None
    };

    Ok(CorrelationMatrixSummary {
        n_events: n,
        total_pairs,
        overlapping_pairs,
        n_cohorts,
        mean_correlation,
        patell_vif,
        bmp_adjustment_factor,
        full_matrix,
    })
}

/// Materializes the full explicit symmetric `N x N` estimation-window residual correlation
/// matrix `R_hat` via parallel tiled overlap blocks.
pub fn kolari_pynnonen_full_matrix(
    estimations: &[EventEstimation],
    event_returns: &[EventReturnSeries],
    weighting: KpOverlapWeighting,
    min_overlap: usize,
    num_threads: usize,
) -> Result<Matrix> {
    let n = estimations.len();
    if n != event_returns.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("estimations len {n}"),
            actual: format!("event_returns len {}", event_returns.len()),
        });
    }
    if min_overlap < 2 {
        return Err(EventstudyError::InvalidParameter {
            name: "min_overlap",
            message: "min_overlap must be >= 2".to_string(),
        });
    }

    let mut mat = Matrix::zeros(n, n)?;
    if n == 0 {
        return Ok(mat);
    }

    type MatrixRowChunk = Vec<(usize, Vec<f64>)>;
    let threads = num_threads.max(1).min(n);
    // Assign rows round-robin across workers so upper-triangle work is evenly balanced.
    let worker_rows: Result<Vec<MatrixRowChunk>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            handles.push(scope.spawn(move || {
                let mut rows_out = Vec::new();
                let mut scratch = PairwiseCorrScratch::default();
                let mut i = tid;
                while i < n {
                    let mut upper = Vec::with_capacity(n - i - 1);
                    for j in (i + 1)..n {
                        let rho = pairwise_residual_correlation_with_buf(
                            &estimations[i],
                            &estimations[j],
                            &event_returns[i],
                            &event_returns[j],
                            weighting,
                            min_overlap,
                            &mut scratch,
                        );
                        upper.push(rho);
                    }
                    rows_out.push((i, upper));
                    i += threads;
                }
                rows_out
            }));
        }

        let mut all = Vec::with_capacity(handles.len());
        for handle in handles {
            let chunk = handle
                .join()
                .map_err(|_| EventstudyError::InvalidParameter {
                    name: "kolari_pynnonen_full_matrix",
                    message: "worker thread panicked while building correlation matrix".to_string(),
                })?;
            all.push(chunk);
        }
        Ok(all)
    });

    for i in 0..n {
        mat.set(i, i, 1.0)?;
    }
    for chunk in worker_rows? {
        for (i, upper) in chunk {
            for (offset, rho) in upper.into_iter().enumerate() {
                let j = i + 1 + offset;
                mat.set(i, j, rho)?;
                mat.set(j, i, rho)?;
            }
        }
    }
    Ok(mat)
}

/// Computes the Kolari-Pynnonen (2010) adjusted Patell Z and adjusted BMP t statistics
/// from unadjusted Patell Z, unadjusted BMP t, and [`CorrelationMatrixSummary`].
pub fn kolari_pynnonen_tests(
    patell: &TestStatistic,
    bmp: &TestStatistic,
    corr: &CorrelationMatrixSummary,
) -> Result<(TestStatistic, TestStatistic)> {
    if !corr.patell_vif.is_finite() || corr.patell_vif <= 0.0 {
        return Err(EventstudyError::InvalidVariance {
            context: "kolari_pynnonen_tests patell_vif".to_string(),
            value: corr.patell_vif,
        });
    }
    if !corr.bmp_adjustment_factor.is_finite() || corr.bmp_adjustment_factor <= 0.0 {
        return Err(EventstudyError::InvalidVariance {
            context: "kolari_pynnonen_tests bmp_adjustment_factor".to_string(),
            value: corr.bmp_adjustment_factor,
        });
    }

    let kp_patell_val = patell.statistic / corr.patell_vif.sqrt();
    let kp_patell_p = normal_two_sided_p(kp_patell_val)?;
    let kp_patell = TestStatistic {
        name: "kp_patell_z",
        statistic: kp_patell_val,
        p_value: kp_patell_p,
        p_value_normal: kp_patell_p,
        degrees_of_freedom: None,
        n_events: patell.n_events,
    };

    let kp_bmp_val = bmp.statistic * corr.bmp_adjustment_factor;
    let kp_bmp_p_norm = normal_two_sided_p(kp_bmp_val)?;
    let kp_bmp_p = match bmp.degrees_of_freedom {
        Some(df) => student_t_two_sided_p(kp_bmp_val, df)?,
        None => kp_bmp_p_norm,
    };
    let kp_bmp = TestStatistic {
        name: "kp_bmp_t",
        statistic: kp_bmp_val,
        p_value: kp_bmp_p,
        p_value_normal: kp_bmp_p_norm,
        degrees_of_freedom: bmp.degrees_of_freedom,
        n_events: bmp.n_events,
    };

    Ok((kp_patell, kp_bmp))
}

/// Evaluates the full parametric test battery for both the cumulative event window
/// and every relative event day.
pub fn run_parametric_tests(
    estimations: &[EventEstimation],
    event_returns: &[EventReturnSeries],
    config: &StudyConfig,
) -> Result<ParametricTestBattery> {
    let n = estimations.len();
    if n != event_returns.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("estimations len {n}"),
            actual: format!("event_returns len {}", event_returns.len()),
        });
    }
    if n < 2 {
        return Err(EventstudyError::InsufficientEvents {
            found: n,
            required: 2,
        });
    }

    let num_threads = match config.num_threads {
        Some(t) if t >= 1 => t,
        _ => match std::thread::available_parallelism() {
            Ok(p) => p.get(),
            Err(_) => 1,
        },
    };

    // Recover exact event_day_idx t_i^* for every event to align relative estimation days in CDA.
    let mut event_day_indices = Vec::with_capacity(n);
    for ev in event_returns {
        let first_cal = *ev.event_calendar_indices.first().ok_or_else(|| {
            EventstudyError::EmptyEventWindow {
                event_id: ev.event_id.clone(),
            }
        })?;
        let first_tau =
            *ev.relative_days
                .first()
                .ok_or_else(|| EventstudyError::EmptyEventWindow {
                    event_id: ev.event_id.clone(),
                })?;
        event_day_indices.push((first_cal as isize) - first_tau);
    }

    let cars: Vec<f64> = event_returns.iter().map(|ev| ev.car).collect();
    let caar = neumaier_sum(cars.iter().copied()) / (n as f64);

    let cs_t = cross_sectional_t(&cars)?;
    let (s_cda, l1_star) = compute_cda_std(estimations, Some(&event_day_indices), num_threads)?;
    let cda_t = cda_from_std(
        s_cda,
        l1_star,
        n,
        caar,
        config.event_window.nominal_len().max(1),
    )?;
    let patell = patell_z(estimations, event_returns, config.patell_scaling)?;
    let bmp = bmp_t(event_returns, config.bmp_dof_rescale)?;
    let corr_summary = kolari_pynnonen_correlation_summary(
        estimations,
        event_returns,
        config.kp_overlap_weighting,
        config.kp_min_overlap,
        config.compute_full_correlation_matrix,
        num_threads,
    )?;
    let (kp_patell_z, kp_bmp_t) = kolari_pynnonen_tests(&patell, &bmp, &corr_summary)?;

    // Daily parametric test statistics for each relative day tau in [tau_1, tau_2].
    let mut daily = Vec::with_capacity(config.event_window.nominal_len());
    let mut day_event_idxs = Vec::with_capacity(n);
    let mut day_ars = Vec::with_capacity(n);
    let mut day_patell_pairs = Vec::with_capacity(n);
    let mut day_bmp_z = Vec::with_capacity(n);

    for tau in config.event_window.start..=config.event_window.end {
        day_event_idxs.clear();
        day_ars.clear();
        day_patell_pairs.clear();
        day_bmp_z.clear();

        for (i, (est, ev)) in estimations.iter().zip(event_returns.iter()).enumerate() {
            let found_pos = if let Some(&first_tau) = ev.relative_days.first() {
                let guess = tau - first_tau;
                if guess >= 0
                    && (guess as usize) < ev.relative_days.len()
                    && ev.relative_days[guess as usize] == tau
                {
                    Some(guess as usize)
                } else {
                    ev.relative_days.binary_search(&tau).ok()
                }
            } else {
                None
            };
            if let Some(pos) = found_pos {
                let ar = ev.abnormal_returns[pos];
                let sar = ev.standardized_ar[pos];
                day_event_idxs.push(i);
                day_ars.push(ar);
                day_patell_pairs.push((est.dof, sar));
                if config.bmp_dof_rescale {
                    if est.dof <= 2 {
                        return Err(EventstudyError::InsufficientDegreesOfFreedom {
                            context: format!("daily BMP DOF rescaling for '{}'", ev.event_id),
                            dof: est.dof as isize,
                            required: 3,
                        });
                    }
                    let scale = (((est.dof - 2) as f64) / (est.dof as f64)).sqrt();
                    day_bmp_z.push(sar * scale);
                } else {
                    day_bmp_z.push(sar);
                }
            }
        }

        if day_event_idxs.len() < 2 {
            continue;
        }

        let n_tau = day_event_idxs.len();
        let aar_tau = neumaier_sum(day_ars.iter().copied()) / (n_tau as f64);
        let d_cs = cross_sectional_t(&day_ars)?;
        let d_cda = cda_from_std(s_cda, l1_star, n_tau, aar_tau, 1)?;
        let d_patell = patell_z_from_pairs(&day_patell_pairs, config.patell_scaling)?;
        let d_bmp = bmp_t_from_values(&day_bmp_z)?;

        let (d_kp_patell, d_kp_bmp) = if n_tau == n {
            kolari_pynnonen_tests(&d_patell, &d_bmp, &corr_summary)?
        } else {
            let sub_est: Vec<EventEstimation> = day_event_idxs
                .iter()
                .map(|&idx| estimations[idx].clone())
                .collect();
            let sub_ev: Vec<EventReturnSeries> = day_event_idxs
                .iter()
                .map(|&idx| event_returns[idx].clone())
                .collect();
            let sub_corr = kolari_pynnonen_correlation_summary(
                &sub_est,
                &sub_ev,
                config.kp_overlap_weighting,
                config.kp_min_overlap,
                false,
                num_threads,
            )?;
            kolari_pynnonen_tests(&d_patell, &d_bmp, &sub_corr)?
        };

        daily.push(DailyParametricTests {
            relative_day: tau,
            cross_sectional_t: d_cs,
            cda_t: d_cda,
            patell_z: d_patell,
            bmp_t: d_bmp,
            kp_patell_z: d_kp_patell,
            kp_bmp_t: d_kp_bmp,
        });
    }

    Ok(ParametricTestBattery {
        cross_sectional_t: cs_t,
        cda_t,
        patell_z: patell,
        bmp_t: bmp,
        kp_patell_z,
        kp_bmp_t,
        correlation_summary: corr_summary,
        daily,
    })
}

/// Computes the Johnson (1978) / Lyon, Barber & Tsai (1999, Eq. 5) skewness-adjusted
/// BHAR t-statistic and optional deterministic bootstrap p-value.
pub fn bhar_skewness_adjusted_summary(
    bhar_events: Vec<BharEventResult>,
    bootstrap_reps: usize,
    subsample_ratio: f64,
    seed: u64,
    num_threads: usize,
) -> Result<BharSummary> {
    let n = bhar_events.len();
    if n < 2 {
        return Err(EventstudyError::InsufficientEvents {
            found: n,
            required: 2,
        });
    }
    if !subsample_ratio.is_finite() || subsample_ratio <= 0.0 || subsample_ratio > 1.0 {
        return Err(EventstudyError::InvalidParameter {
            name: "subsample_ratio",
            message: format!("subsample_ratio must lie in (0, 1], got {subsample_ratio}"),
        });
    }

    let vals: Vec<f64> = bhar_events.iter().map(|e| e.bhar).collect();
    let moments = sample_moments(&vals)?;
    if !moments.std_dev.is_finite() || moments.std_dev <= 0.0 {
        return Err(EventstudyError::DegenerateVariance {
            context: "bhar_skewness_adjusted_summary".to_string(),
            value: moments.variance,
        });
    }

    let mut sorted = vals.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median_bhar = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };

    let nf = n as f64;
    let s = moments.mean / moments.std_dev;
    let gamma = moments.skewness_lbt;
    let t_unadjusted = nf.sqrt() * s;
    let t_skewness_adjusted = nf.sqrt() * (s + (1.0 / 3.0) * gamma * s * s + gamma / (6.0 * nf));
    let p_value_parametric = student_t_two_sided_p(t_skewness_adjusted, (n - 1) as f64)?;

    let p_value_bootstrap = if bootstrap_reps == 0 {
        None
    } else {
        let centered: Vec<f64> = vals.iter().map(|&v| v - moments.mean).collect();
        let n_b = ((nf * subsample_ratio).floor() as usize).clamp(2, n);
        let n_bf = n_b as f64;
        let sqrt_nb = n_bf.sqrt();
        let abs_t_obs = t_skewness_adjusted.abs();

        // Partition bootstrap replications into fixed blocks of 64 so the stream
        // is bit-for-bit invariant to the number of worker threads.
        const BLOCK_SIZE: usize = 64;
        let n_blocks = bootstrap_reps.div_ceil(BLOCK_SIZE);
        let threads = num_threads.max(1).min(n_blocks);
        let base_rng = Xoshiro256PlusPlus::from_seed(seed);

        let fm = FastMod64::new(n as u64);

        let exceed_total: Result<usize> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let centered_ref = &centered;
                let base_ref = &base_rng;
                handles.push(scope.spawn(move || -> Result<usize> {
                    let mut exceed = 0usize;
                    let mut sample = Vec::with_capacity(n_b);
                    let quads = n_b / 4;
                    let rem = n_b % 4;
                    let mut block_idx = tid;
                    while block_idx < n_blocks {
                        let start_rep = block_idx * BLOCK_SIZE;
                        let end_rep = (start_rep + BLOCK_SIZE).min(bootstrap_reps);
                        let mut rng = base_ref.fork_stream(block_idx as u64);
                        for _ in start_rep..end_rep {
                            sample.clear();
                            let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                            for _ in 0..quads {
                                let v0 = centered_ref[rng.next_usize_fast(&fm)];
                                let v1 = centered_ref[rng.next_usize_fast(&fm)];
                                let v2 = centered_ref[rng.next_usize_fast(&fm)];
                                let v3 = centered_ref[rng.next_usize_fast(&fm)];
                                sample.extend_from_slice(&[v0, v1, v2, v3]);
                                s0 += v0;
                                s1 += v1;
                                s2 += v2;
                                s3 += v3;
                            }
                            let mut sr = 0.0_f64;
                            for _ in 0..rem {
                                let v = centered_ref[rng.next_usize_fast(&fm)];
                                sample.push(v);
                                sr += v;
                            }
                            let m0 = (((s0 + s1) + (s2 + s3)) + sr) / n_bf;
                            let bm = sample_moments_finite_with_approx_mean(&sample, m0);
                            let t_b = if bm.std_dev > 0.0 {
                                let sb = bm.mean / bm.std_dev;
                                let gb = bm.skewness_lbt;
                                sqrt_nb * (sb + (1.0 / 3.0) * gb * sb * sb + gb / (6.0 * n_bf))
                            } else {
                                0.0
                            };
                            if t_b.abs() >= abs_t_obs {
                                exceed += 1;
                            }
                        }
                        block_idx += threads;
                    }
                    Ok(exceed)
                }));
            }
            let mut total = 0usize;
            for handle in handles {
                total += handle
                    .join()
                    .map_err(|_| EventstudyError::InvalidParameter {
                        name: "bhar_bootstrap_worker",
                        message: "worker thread panicked during BHAR bootstrap".to_string(),
                    })??;
            }
            Ok(total)
        });

        let exceed = exceed_total?;
        Some(((1 + exceed) as f64) / ((bootstrap_reps + 1) as f64))
    };

    Ok(BharSummary {
        n_events: n,
        mean_bhar: moments.mean,
        median_bhar,
        std_bhar: moments.std_dev,
        skewness: gamma,
        t_unadjusted,
        t_skewness_adjusted,
        p_value_parametric,
        p_value_bootstrap,
        events: bhar_events,
    })
}
