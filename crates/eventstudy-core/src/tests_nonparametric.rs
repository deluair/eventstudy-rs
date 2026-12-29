//! Non-parametric event-study tests: Corrado (1989) / Corrado-Zivney (1992) Rank Test
//! and Cowan (1992) Generalized Sign Test.

use crate::error::{EventstudyError, Result};
use crate::linalg::{all_finite_unrolled4, neumaier_add, neumaier_sum};
use crate::ols::EventEstimation;
use crate::returns::EventReturnSeries;
use crate::stats::{binomial_two_sided_p, normal_two_sided_p};
use crate::types::{EventWindow, TestStatistic};

/// Maps any finite `f64` (normalizing `-0.0` to `+0.0`) onto an order-preserving `u64`
/// for single-instruction unsigned comparisons in sorting and exact tie detection.
#[inline]
fn f64_to_sortable_u64(v: f64) -> u64 {
    let x = if v == 0.0 { 0.0 } else { v };
    let bits = x.to_bits();
    let mask = (((bits as i64) >> 63) as u64) | (1u64 << 63);
    bits ^ mask
}

/// Checks whether a strictly increasing slice forms a contiguous `first..=last` range.
#[inline]
fn is_contiguous_range(days: &[usize]) -> bool {
    match (days.first(), days.last()) {
        (Some(&first), Some(&last)) => last >= first && (last - first + 1) == days.len(),
        _ => true,
    }
}

/// Branch-free 4x-unrolled positive count over finite values (`Err` on any `NaN`/`±inf`).
#[inline]
fn count_positive_checked_unrolled4(xs: &[f64]) -> Option<usize> {
    const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
    let (chunks, rem) = xs.as_chunks::<4>();
    let mut pos = 0usize;
    for &[x0, x1, x2, x3] in chunks {
        let non_finite = ((x0.to_bits() & EXP_MASK) == EXP_MASK)
            | ((x1.to_bits() & EXP_MASK) == EXP_MASK)
            | ((x2.to_bits() & EXP_MASK) == EXP_MASK)
            | ((x3.to_bits() & EXP_MASK) == EXP_MASK);
        if non_finite {
            return None;
        }
        pos +=
            (x0 > 0.0) as usize + (x1 > 0.0) as usize + (x2 > 0.0) as usize + (x3 > 0.0) as usize;
    }
    for &v in rem {
        if (v.to_bits() & EXP_MASK) == EXP_MASK {
            return None;
        }
        pos += (v > 0.0) as usize;
    }
    Some(pos)
}

/// Output of the Corrado (1989) / Corrado-Zivney (1992) non-parametric rank test.
#[derive(Debug, Clone)]
pub struct CorradoRankResult {
    /// Cumulative multi-day event-window rank statistic `Z_Corrado(tau_1, tau_2)`
    /// (Cowan 1992; Campbell & Wasley 1993, Eq. 9).
    pub cumulative: TestStatistic,
    /// Per-day Corrado rank statistics `(relative_day, TestStatistic)` across `[tau_1, tau_2]`.
    pub daily: Vec<(isize, TestStatistic)>,
    /// Combined-window time-series rank standard deviation `S(U)`.
    pub rank_std_dev: f64,
    /// Number of combined relative days `T_rel` entering `S(U)`.
    pub combined_days: usize,
}

/// Output of the Cowan (1992) Generalized Sign Test.
#[derive(Debug, Clone)]
pub struct GeneralizedSignResult {
    /// Cumulative event-window generalized sign Z-statistic on `CAR_i > 0`.
    pub cumulative: TestStatistic,
    /// Exact two-sided finite-sample binomial p-value for the cumulative positive count.
    pub cumulative_exact_binomial_p: f64,
    /// Number of events with strictly positive `CAR_i > 0` (`w`).
    pub positive_count: usize,
    /// Estimation-window empirical fraction of positive abnormal returns `p_hat`.
    pub estimation_positive_fraction: f64,
    /// Per-day generalized sign statistics `(relative_day, positive_count, TestStatistic)`.
    pub daily: Vec<(isize, usize, TestStatistic)>,
}

/// Bundled non-parametric test battery (Corrado rank + Cowan generalized sign).
#[derive(Debug, Clone)]
pub struct NonParametricTestBattery {
    /// Corrado (1989) / Corrado-Zivney (1992) rank test results.
    pub corrado_rank: CorradoRankResult,
    /// Cowan (1992) generalized sign test results.
    pub cowan_gsign: GeneralizedSignResult,
}

/// Computes the Corrado (1989) / Corrado-Zivney (1992) rank test across the combined
/// estimation and event windows, using exact mid-ranks for ties.
pub fn corrado_rank_test(
    estimations: &[EventEstimation],
    event_returns: &[EventReturnSeries],
    event_window: EventWindow,
    num_threads: usize,
) -> Result<CorradoRankResult> {
    let n = estimations.len();
    if n != event_returns.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("estimations len {n}"),
            actual: format!("event_returns len {}", event_returns.len()),
        });
    }
    if n == 0 {
        return Err(EventstudyError::InsufficientEvents {
            found: 0,
            required: 1,
        });
    }
    if event_window.end < event_window.start {
        return Err(EventstudyError::InvalidWindowSpec {
            message: format!(
                "event window end ({}) precedes start ({})",
                event_window.end, event_window.start
            ),
        });
    }

    // First pass: validate per-event shapes and determine global relative-day span [min_rel, max_rel]
    // using O(1) endpoint checks on contiguous estimation/event windows.
    let mut min_rel = isize::MAX;
    let mut max_rel = isize::MIN;
    let mut event_day_indices = Vec::with_capacity(n);
    let mut est_contig = Vec::with_capacity(n);
    let mut ev_contig = Vec::with_capacity(n);
    let mut common_len: Option<usize> = None;
    let mut all_same_len = true;

    for (est, ev) in estimations.iter().zip(event_returns.iter()) {
        if est.est_calendar_indices.len() != est.residuals.len() {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!(
                    "est_calendar_indices len {}",
                    est.est_calendar_indices.len()
                ),
                actual: format!("residuals len {}", est.residuals.len()),
            });
        }
        if ev.relative_days.len() != ev.abnormal_returns.len() {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("relative_days len {}", ev.relative_days.len()),
                actual: format!("abnormal_returns len {}", ev.abnormal_returns.len()),
            });
        }
        if ev.event_calendar_indices.len() != ev.relative_days.len() {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!(
                    "event_calendar_indices len {}",
                    ev.event_calendar_indices.len()
                ),
                actual: format!("relative_days len {}", ev.relative_days.len()),
            });
        }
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
        let event_day_idx = (first_cal as isize) - first_tau;
        event_day_indices.push(event_day_idx);

        let total_len = est.residuals.len() + ev.abnormal_returns.len();
        if total_len < 2 {
            return Err(EventstudyError::InsufficientObservations {
                context: format!("Corrado combined window for '{}'", ev.event_id),
                found: total_len,
                required: 2,
            });
        }
        match common_len {
            None => common_len = Some(total_len),
            Some(l) if l != total_len => all_same_len = false,
            _ => {}
        }

        let last_tau = ev.relative_days[ev.relative_days.len() - 1];
        let ev_is_contig =
            last_tau >= first_tau && (last_tau - first_tau + 1) as usize == ev.relative_days.len();
        ev_contig.push(ev_is_contig);
        if ev_is_contig {
            min_rel = min_rel.min(first_tau);
            max_rel = max_rel.max(last_tau);
        } else {
            for &tau in &ev.relative_days {
                min_rel = min_rel.min(tau);
                max_rel = max_rel.max(tau);
            }
        }

        let est_is_contig = is_contiguous_range(&est.est_calendar_indices);
        est_contig.push(est_is_contig);
        if est_is_contig {
            if let (Some(&e0), Some(&e1)) = (
                est.est_calendar_indices.first(),
                est.est_calendar_indices.last(),
            ) {
                min_rel = min_rel.min((e0 as isize) - event_day_idx);
                max_rel = max_rel.max((e1 as isize) - event_day_idx);
            }
        } else {
            for &cal_idx in &est.est_calendar_indices {
                let rel = (cal_idx as isize) - event_day_idx;
                min_rel = min_rel.min(rel);
                max_rel = max_rel.max(rel);
            }
        }
    }

    if min_rel > max_rel {
        return Err(EventstudyError::InsufficientObservations {
            context: "corrado_rank_test combined relative days".to_string(),
            found: 0,
            required: 1,
        });
    }
    let span = (max_rel - min_rel + 1) as usize;

    let threads = num_threads.max(1).min(n);
    let chunk_size = n.div_ceil(threads);
    let balanced_len = if all_same_len { common_len } else { None };

    let (u_tildes, total_counts, t_rel, s_u) = if let Some(expected_len) = balanced_len {
        // Exact integer two-rank accumulation: 2 * r_k = (i + 1 + j) is an exact integer,
        // eliminating per-element neumaier_add branches and guaranteeing thread-count invariance.
        type BalancedAccum = (Vec<u64>, Vec<usize>);
        let worker_accums: Result<Vec<BalancedAccum>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            let est_contig_ref = &est_contig;
            let ev_contig_ref = &ev_contig;
            for chunk_idx in 0..threads {
                let start = chunk_idx * chunk_size;
                if start >= n {
                    break;
                }
                let end = (start + chunk_size).min(n);
                let est_chunk = &estimations[start..end];
                let ev_chunk = &event_returns[start..end];
                let ev_day_chunk = &event_day_indices[start..end];
                let ec_chunk = &est_contig_ref[start..end];
                let wc_chunk = &ev_contig_ref[start..end];
                handles.push(scope.spawn(move || -> Result<BalancedAccum> {
                    let mut local_two_ranks = vec![0_u64; span];
                    let mut local_counts = vec![0usize; span];
                    let mut pairs: Vec<(u64, usize)> = Vec::with_capacity(expected_len);

                    for ((((est, ev), &event_day_idx), &est_c), &ev_c) in est_chunk
                        .iter()
                        .zip(ev_chunk.iter())
                        .zip(ev_day_chunk.iter())
                        .zip(ec_chunk.iter())
                        .zip(wc_chunk.iter())
                    {
                        if !all_finite_unrolled4(&est.residuals) {
                            return Err(EventstudyError::NonFiniteInput {
                                context: "corrado_rank_test estimation residual".to_string(),
                            });
                        }
                        if !all_finite_unrolled4(&ev.abnormal_returns) {
                            return Err(EventstudyError::NonFiniteInput {
                                context: "corrado_rank_test abnormal return".to_string(),
                            });
                        }
                        pairs.clear();
                        if est_c {
                            if let Some(&first_est) = est.est_calendar_indices.first() {
                                let base =
                                    ((first_est as isize) - event_day_idx - min_rel) as usize;
                                for (off, &resid) in est.residuals.iter().enumerate() {
                                    pairs.push((f64_to_sortable_u64(resid), base + off));
                                }
                            }
                        } else {
                            for (&cal_idx, &resid) in
                                est.est_calendar_indices.iter().zip(est.residuals.iter())
                            {
                                let slot = ((cal_idx as isize) - event_day_idx - min_rel) as usize;
                                pairs.push((f64_to_sortable_u64(resid), slot));
                            }
                        }
                        if ev_c {
                            let base = (ev.relative_days[0] - min_rel) as usize;
                            for (off, &ar) in ev.abnormal_returns.iter().enumerate() {
                                pairs.push((f64_to_sortable_u64(ar), base + off));
                            }
                        } else {
                            for (&tau, &ar) in
                                ev.relative_days.iter().zip(ev.abnormal_returns.iter())
                            {
                                let slot = (tau - min_rel) as usize;
                                pairs.push((f64_to_sortable_u64(ar), slot));
                            }
                        }

                        pairs.sort_unstable_by_key(|&(k, _)| k);
                        let mut i = 0usize;
                        while i < expected_len {
                            let key_i = pairs[i].0;
                            let mut j = i + 1;
                            while j < expected_len && pairs[j].0 == key_i {
                                j += 1;
                            }
                            let two_rank = (i + 1 + j) as u64;
                            for &(_, slot) in &pairs[i..j] {
                                local_two_ranks[slot] += two_rank;
                                local_counts[slot] += 1;
                            }
                            i = j;
                        }
                    }
                    Ok((local_two_ranks, local_counts))
                }));
            }

            let mut all = Vec::with_capacity(handles.len());
            for handle in handles {
                let acc = handle
                    .join()
                    .map_err(|_| EventstudyError::InvalidParameter {
                        name: "corrado_rank_worker",
                        message: "worker thread panicked during Corrado ranking".to_string(),
                    })??;
                all.push(acc);
            }
            Ok(all)
        });

        let mut total_two_ranks = vec![0_u64; span];
        let mut total_counts = vec![0usize; span];
        for (tr, lc) in worker_accums? {
            for slot in 0..span {
                total_two_ranks[slot] += tr[slot];
                total_counts[slot] += lc[slot];
            }
        }

        let two_denom = 2.0 * ((expected_len + 1) as f64);
        let mut u_tildes = vec![0.0_f64; span];
        let mut t_rel = 0usize;
        let mut sq_sum = 0.0_f64;
        let mut sq_comp = 0.0_f64;
        for slot in 0..span {
            let nr = total_counts[slot];
            if nr > 0 {
                let sum_u = (total_two_ranks[slot] as f64) / two_denom - 0.5 * (nr as f64);
                let u_tilde = sum_u / (nr as f64).sqrt();
                u_tildes[slot] = u_tilde;
                neumaier_add(&mut sq_sum, &mut sq_comp, u_tilde * u_tilde);
                t_rel += 1;
            }
        }
        if t_rel == 0 {
            return Err(EventstudyError::InsufficientObservations {
                context: "corrado_rank_test combined relative days".to_string(),
                found: 0,
                required: 1,
            });
        }
        let s_u = ((sq_sum + sq_comp) / (t_rel as f64)).sqrt();
        (u_tildes, total_counts, t_rel, s_u)
    } else {
        type ThreadRankAccum = (Vec<f64>, Vec<f64>, Vec<usize>);
        let worker_accums: Result<Vec<ThreadRankAccum>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            let est_contig_ref = &est_contig;
            let ev_contig_ref = &ev_contig;
            for chunk_idx in 0..threads {
                let start = chunk_idx * chunk_size;
                if start >= n {
                    break;
                }
                let end = (start + chunk_size).min(n);
                let est_chunk = &estimations[start..end];
                let ev_chunk = &event_returns[start..end];
                let ev_day_chunk = &event_day_indices[start..end];
                let ec_chunk = &est_contig_ref[start..end];
                let wc_chunk = &ev_contig_ref[start..end];
                handles.push(scope.spawn(move || -> Result<ThreadRankAccum> {
                    let mut local_sums = vec![0.0_f64; span];
                    let mut local_comps = vec![0.0_f64; span];
                    let mut local_counts = vec![0usize; span];
                    let mut pairs: Vec<(u64, usize)> = Vec::with_capacity(span);

                    for ((((est, ev), &event_day_idx), &est_c), &ev_c) in est_chunk
                        .iter()
                        .zip(ev_chunk.iter())
                        .zip(ev_day_chunk.iter())
                        .zip(ec_chunk.iter())
                        .zip(wc_chunk.iter())
                    {
                        if !all_finite_unrolled4(&est.residuals) {
                            return Err(EventstudyError::NonFiniteInput {
                                context: "corrado_rank_test estimation residual".to_string(),
                            });
                        }
                        if !all_finite_unrolled4(&ev.abnormal_returns) {
                            return Err(EventstudyError::NonFiniteInput {
                                context: "corrado_rank_test abnormal return".to_string(),
                            });
                        }
                        pairs.clear();
                        if est_c {
                            if let Some(&first_est) = est.est_calendar_indices.first() {
                                let base =
                                    ((first_est as isize) - event_day_idx - min_rel) as usize;
                                for (off, &resid) in est.residuals.iter().enumerate() {
                                    pairs.push((f64_to_sortable_u64(resid), base + off));
                                }
                            }
                        } else {
                            for (&cal_idx, &resid) in
                                est.est_calendar_indices.iter().zip(est.residuals.iter())
                            {
                                let slot = ((cal_idx as isize) - event_day_idx - min_rel) as usize;
                                pairs.push((f64_to_sortable_u64(resid), slot));
                            }
                        }
                        if ev_c {
                            let base = (ev.relative_days[0] - min_rel) as usize;
                            for (off, &ar) in ev.abnormal_returns.iter().enumerate() {
                                pairs.push((f64_to_sortable_u64(ar), base + off));
                            }
                        } else {
                            for (&tau, &ar) in
                                ev.relative_days.iter().zip(ev.abnormal_returns.iter())
                            {
                                let slot = (tau - min_rel) as usize;
                                pairs.push((f64_to_sortable_u64(ar), slot));
                            }
                        }

                        let total_len = pairs.len();
                        pairs.sort_unstable_by_key(|&(k, _)| k);

                        let denom = (total_len + 1) as f64;
                        let mut i = 0usize;
                        while i < total_len {
                            let key_i = pairs[i].0;
                            let mut j = i + 1;
                            while j < total_len && pairs[j].0 == key_i {
                                j += 1;
                            }
                            let u_centered = (0.5 * ((i + 1 + j) as f64)) / denom - 0.5;
                            for &(_, slot) in &pairs[i..j] {
                                neumaier_add(
                                    &mut local_sums[slot],
                                    &mut local_comps[slot],
                                    u_centered,
                                );
                                local_counts[slot] += 1;
                            }
                            i = j;
                        }
                    }
                    Ok((local_sums, local_comps, local_counts))
                }));
            }

            let mut all = Vec::with_capacity(handles.len());
            for handle in handles {
                let acc = handle
                    .join()
                    .map_err(|_| EventstudyError::InvalidParameter {
                        name: "corrado_rank_worker",
                        message: "worker thread panicked during Corrado ranking".to_string(),
                    })??;
                all.push(acc);
            }
            Ok(all)
        });

        let mut total_sums = vec![0.0_f64; span];
        let mut total_comps = vec![0.0_f64; span];
        let mut total_counts = vec![0usize; span];
        for (ls, lc, ln) in worker_accums? {
            for slot in 0..span {
                if ln[slot] > 0 {
                    neumaier_add(
                        &mut total_sums[slot],
                        &mut total_comps[slot],
                        ls[slot] + lc[slot],
                    );
                    total_counts[slot] += ln[slot];
                }
            }
        }

        let mut u_tildes = vec![0.0_f64; span];
        let mut t_rel = 0usize;
        let mut sq_sum = 0.0_f64;
        let mut sq_comp = 0.0_f64;
        for slot in 0..span {
            let nr = total_counts[slot];
            if nr > 0 {
                let u_tilde = (total_sums[slot] + total_comps[slot]) / (nr as f64).sqrt();
                u_tildes[slot] = u_tilde;
                neumaier_add(&mut sq_sum, &mut sq_comp, u_tilde * u_tilde);
                t_rel += 1;
            }
        }
        if t_rel == 0 {
            return Err(EventstudyError::InsufficientObservations {
                context: "corrado_rank_test combined relative days".to_string(),
                found: 0,
                required: 1,
            });
        }
        let s_u = ((sq_sum + sq_comp) / (t_rel as f64)).sqrt();
        (u_tildes, total_counts, t_rel, s_u)
    };
    if !s_u.is_finite() || s_u <= 0.0 {
        return Err(EventstudyError::DegenerateVariance {
            context: "corrado_rank_test S(U)".to_string(),
            value: s_u,
        });
    }

    let mut daily = Vec::with_capacity(event_window.nominal_len());
    let mut ev_u_sum = 0.0_f64;
    let mut ev_u_comp = 0.0_f64;
    let mut l2_star = 0usize;
    for tau in event_window.start..=event_window.end {
        if tau >= min_rel && tau <= max_rel {
            let slot = (tau - min_rel) as usize;
            let n_tau = total_counts[slot];
            if n_tau > 0 {
                let u_tau = u_tildes[slot];
                let z_tau = u_tau / s_u;
                let p_tau = normal_two_sided_p(z_tau)?;
                daily.push((
                    tau,
                    TestStatistic {
                        name: "corrado_rank_z",
                        statistic: z_tau,
                        p_value: p_tau,
                        p_value_normal: p_tau,
                        degrees_of_freedom: None,
                        n_events: n_tau,
                    },
                ));
                neumaier_add(&mut ev_u_sum, &mut ev_u_comp, u_tau);
                l2_star += 1;
            }
        }
    }

    if l2_star == 0 {
        return Err(EventstudyError::InsufficientObservations {
            context: "corrado_rank_test event window".to_string(),
            found: 0,
            required: 1,
        });
    }

    let z_cum = (ev_u_sum + ev_u_comp) / ((l2_star as f64).sqrt() * s_u);
    let p_cum = normal_two_sided_p(z_cum)?;
    let cumulative = TestStatistic {
        name: "corrado_rank_z",
        statistic: z_cum,
        p_value: p_cum,
        p_value_normal: p_cum,
        degrees_of_freedom: None,
        n_events: n,
    };

    Ok(CorradoRankResult {
        cumulative,
        daily,
        rank_std_dev: s_u,
        combined_days: t_rel,
    })
}

/// Computes the Cowan (1992) Generalized Sign Test for both cumulative `CAR_i`
/// and every relative day in the event window (single-threaded convenience wrapper).
pub fn cowan_generalized_sign_test(
    estimations: &[EventEstimation],
    event_returns: &[EventReturnSeries],
    event_window: EventWindow,
) -> Result<GeneralizedSignResult> {
    cowan_generalized_sign_test_with_threads(estimations, event_returns, event_window, 1)
}

/// Computes the Cowan (1992) Generalized Sign Test using up to `num_threads` workers
/// for the per-event estimation-window positive-fraction scan.
pub(crate) fn cowan_generalized_sign_test_with_threads(
    estimations: &[EventEstimation],
    event_returns: &[EventReturnSeries],
    event_window: EventWindow,
    num_threads: usize,
) -> Result<GeneralizedSignResult> {
    let n = estimations.len();
    if n != event_returns.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("estimations len {n}"),
            actual: format!("event_returns len {}", event_returns.len()),
        });
    }
    if n == 0 {
        return Err(EventstudyError::InsufficientEvents {
            found: 0,
            required: 1,
        });
    }
    if event_window.end < event_window.start {
        return Err(EventstudyError::InvalidWindowSpec {
            message: format!(
                "event window end ({}) precedes start ({})",
                event_window.end, event_window.start
            ),
        });
    }

    let compute_chunk = |est_slice: &[EventEstimation]| -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(est_slice.len());
        for est in est_slice {
            if est.residuals.is_empty() {
                return Err(EventstudyError::InsufficientObservations {
                    context: format!("cowan_generalized_sign_test for '{}'", est.event_id),
                    found: 0,
                    required: 1,
                });
            }
            let pos_est = count_positive_checked_unrolled4(&est.residuals).ok_or_else(|| {
                EventstudyError::NonFiniteInput {
                    context: format!(
                        "cowan_generalized_sign_test estimation residual for '{}'",
                        est.event_id
                    ),
                }
            })?;
            out.push((pos_est as f64) / (est.residuals.len() as f64));
        }
        Ok(out)
    };

    let threads = if n >= 512 {
        num_threads.max(1).min(n / 128).max(1)
    } else {
        1
    };

    let p_hat_per_event: Vec<f64> = if threads == 1 {
        compute_chunk(estimations)?
    } else {
        let chunk_size = n.div_ceil(threads);
        let parts: Result<Vec<Vec<f64>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for chunk in estimations.chunks(chunk_size) {
                handles.push(scope.spawn(move || compute_chunk(chunk)));
            }
            let mut all = Vec::with_capacity(handles.len());
            for h in handles {
                all.push(h.join().map_err(|_| EventstudyError::InvalidParameter {
                    name: "cowan_gsign_worker",
                    message: "worker thread panicked during Cowan sign count".to_string(),
                })??);
            }
            Ok(all)
        });
        let mut merged = Vec::with_capacity(n);
        for part in parts? {
            merged.extend(part);
        }
        merged
    };

    let p_hat = neumaier_sum(p_hat_per_event.iter().copied()) / (n as f64);
    if !p_hat.is_finite() || p_hat <= 0.0 || p_hat >= 1.0 {
        return Err(EventstudyError::DegenerateVariance {
            context: "cowan_generalized_sign_test p_hat".to_string(),
            value: p_hat,
        });
    }

    let nf = n as f64;
    let mut positive_count = 0usize;
    for ev in event_returns {
        if !ev.car.is_finite() {
            return Err(EventstudyError::NonFiniteInput {
                context: format!("cowan_generalized_sign_test CAR for '{}'", ev.event_id),
            });
        }
        if ev.relative_days.len() != ev.abnormal_returns.len() {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("relative_days len {}", ev.relative_days.len()),
                actual: format!("abnormal_returns len {}", ev.abnormal_returns.len()),
            });
        }
        if ev.car > 0.0 {
            positive_count += 1;
        }
    }
    let var_cum = nf * p_hat * (1.0 - p_hat);
    let z_cum = ((positive_count as f64) - nf * p_hat) / var_cum.sqrt();
    let p_cum_norm = normal_two_sided_p(z_cum)?;
    let cumulative_exact_binomial_p = binomial_two_sided_p(positive_count, n, p_hat)?;

    let cumulative = TestStatistic {
        name: "cowan_gsign_z",
        statistic: z_cum,
        p_value: p_cum_norm,
        p_value_normal: p_cum_norm,
        degrees_of_freedom: None,
        n_events: n,
    };

    let n_days = event_window.nominal_len();
    let mut day_n = vec![0usize; n_days];
    let mut day_w = vec![0usize; n_days];
    let mut day_p_sum = vec![0.0_f64; n_days];
    let mut day_p_comp = vec![0.0_f64; n_days];

    for (i, ev) in event_returns.iter().enumerate() {
        let p_i = p_hat_per_event[i];
        for (&tau, &ar) in ev.relative_days.iter().zip(ev.abnormal_returns.iter()) {
            if !ar.is_finite() {
                return Err(EventstudyError::NonFiniteInput {
                    context: format!("cowan_generalized_sign_test daily AR for '{}'", ev.event_id),
                });
            }
            if tau >= event_window.start && tau <= event_window.end {
                let idx = (tau - event_window.start) as usize;
                day_n[idx] += 1;
                if ar > 0.0 {
                    day_w[idx] += 1;
                }
                neumaier_add(&mut day_p_sum[idx], &mut day_p_comp[idx], p_i);
            }
        }
    }

    let mut daily = Vec::with_capacity(n_days);
    for idx in 0..n_days {
        let n_tau = day_n[idx];
        if n_tau == 0 {
            continue;
        }
        let tau = event_window.start + (idx as isize);
        let w_tau = day_w[idx];
        let n_tau_f = n_tau as f64;
        let p_hat_tau = (day_p_sum[idx] + day_p_comp[idx]) / n_tau_f;
        if !p_hat_tau.is_finite() || p_hat_tau <= 0.0 || p_hat_tau >= 1.0 {
            return Err(EventstudyError::DegenerateVariance {
                context: format!("cowan_generalized_sign_test daily p_hat at tau={tau}"),
                value: p_hat_tau,
            });
        }
        let z_tau = ((w_tau as f64) - n_tau_f * p_hat_tau)
            / (n_tau_f * p_hat_tau * (1.0 - p_hat_tau)).sqrt();
        let p_tau = normal_two_sided_p(z_tau)?;
        daily.push((
            tau,
            w_tau,
            TestStatistic {
                name: "cowan_gsign_z",
                statistic: z_tau,
                p_value: p_tau,
                p_value_normal: p_tau,
                degrees_of_freedom: None,
                n_events: n_tau,
            },
        ));
    }

    Ok(GeneralizedSignResult {
        cumulative,
        cumulative_exact_binomial_p,
        positive_count,
        estimation_positive_fraction: p_hat,
        daily,
    })
}
