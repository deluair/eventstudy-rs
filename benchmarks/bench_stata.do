// Independent StataNow 19.5 SE reference oracle & benchmark for eventstudy-rs.
// Implements the exact FF5 corporate finance event-study pipeline specified in
// docs/MATH_SPEC.md (matching benchmarks/bench_python.py and eventstudy-core):
//   - Per-event estimation-window OLS via built-in Stata `regress` loop
//   - Exact out-of-sample AR, CAR, SAR, SCAR, forecast-error variance factors C_tau & C_CAR
//   - Cross-Sectional t, Brown-Warner (1980, 1985) CDA t, Patell (1976) Z, BMP (1991) t
//   - Kolari-Pynnonen (2010, RFS) exact residual correlation adjustment (cohort-sum + dense N x N check)
//   - Corrado (1989) / Corrado-Zivney (1992) rank test (average mid-ranks)
//   - Cowan (1992) generalized sign test (normal Z + exact two-sided binomial p-value)
//   - BHAR (log-space expm1/ln1p + wipeout fallback), Lyon-Barber-Tsai (1999) t_sa & bootstrap
//   - Calendar-Time Portfolio Alpha (EW, built-in Stata `newey` HAC SEs)
//
// Usage (from repository root):
//   stata-se -b -q do benchmarks/bench_stata.do

clear all
set more off
set type double
set seed 42
timer clear

// ---------------------------------------------------------------------------
// Mata Reference Kernel Definitions
// ---------------------------------------------------------------------------
mata:
mata set matastrict off

struct es_result {
    real scalar n_included, n_days, n_securities
    real scalar caar, sum_of_aar, car_std_dev
    real scalar cs_t, cs_p, cda_t, cda_p
    real scalar patell_z, patell_p, bmp_t, bmp_p
    real scalar kp_patell_z, kp_patell_p, kp_bmp_t, kp_bmp_p
    real scalar kp_mean_corr, kp_patell_vif, kp_bmp_adj
    real scalar kp_n_cohorts, kp_overlapping_pairs, kp_dense_diff
    real scalar corrado_z, corrado_p, corrado_s_u, corrado_combined_days
    real scalar cowan_z, cowan_p, cowan_pos_cnt, cowan_p_hat, cowan_binom_p
    real scalar bhar_mean, bhar_median, bhar_std, bhar_skew
    real scalar bhar_t_unadj, bhar_t_sa, bhar_p_param, bhar_p_boot
    real matrix daily
    real scalar has_ct, ct_alpha, ct_alpha_se, ct_alpha_t, ct_p_value
    real scalar ct_r2, ct_adj_r2, ct_n_periods, ct_dof, ct_nw_lag
    real rowvector ct_coefs, ct_ses, ct_tstats
    string colvector ev_ids
    real colvector ev_n_est, ev_dof, ev_sigma, ev_sigma_sq, ev_sse
    real colvector ev_r2, ev_adj_r2, ev_car, ev_car_vf, ev_car_se, ev_scar, ev_bhar
    real matrix ev_betas, ev_beta_ses
}

string scalar json_num(real scalar x)
{
    string scalar s
    if (missing(x)) return("null")
    if (x == 0) return("0.0")
    s = strtrim(sprintf("%25.17g", x))
    if (substr(s, 1, 1) == ".") s = "0" + s
    if (substr(s, 1, 2) == "-.") s = "-0." + substr(s, 3, .)
    return(s)
}

string scalar json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(sprintf("%20.0f", round(x))))
}

string scalar json_str(string scalar s)
{
    string scalar out, q
    q = char(34)
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, q, "\" + q, .)
    return(q + out + q)
}

real scalar compound_gross_vec(real rowvector r)
{
    real scalar j, prod_val
    if (cols(r) == 0) return(1)
    if (any(r :<= -1)) {
        prod_val = 1
        for (j = 1; j <= cols(r); j++) {
            prod_val = prod_val * (1 + r[j])
        }
        return(prod_val)
    }
    return(1 + expm1(quadsum(ln1p(r))))
}

pointer(real colvector) scalar clone_colvec(real colvector x)
{
    real colvector copy_x
    copy_x = x
    return(&copy_x)
}

pointer(real matrix) scalar clone_matrix(real matrix x)
{
    real matrix copy_x
    copy_x = x
    return(&copy_x)
}

real colvector mid_ranks(real colvector v)
{
    real scalar n, i, j, avg_r
    real colvector ranks
    real matrix sorted_pair

    n = rows(v)
    if (n == 0) return(J(0, 1, .))
    sorted_pair = sort((v, (1::n)), 1)
    ranks = J(n, 1, 0)
    i = 1
    while (i <= n) {
        j = i + 1
        while (j <= n) {
            if (sorted_pair[j, 1] != sorted_pair[i, 1]) break
            j++
        }
        avg_r = 0.5 * (i + j - 1)
        ranks[sorted_pair[i::(j - 1), 2]] = J(j - i, 1, avg_r)
        i = j
    }
    return(ranks)
}

real scalar binom_two_sided_p(real scalar w, real scalar n, real scalar p)
{
    real scalar ln_nf, ln_p, ln_q, obs_lp, thresh, s, k, lp
    if (n == 0) return(1)
    if (p <= 0) return(w == 0 ? 1 : 0)
    if (p >= 1) return(w == n ? 1 : 0)
    ln_nf = lngamma(n + 1)
    ln_p = ln(p)
    ln_q = ln1p(-p)
    obs_lp = ln_nf - lngamma(w + 1) - lngamma(n - w + 1) + w * ln_p + (n - w) * ln_q
    thresh = obs_lp + 1e-12
    s = 0
    for (k = 0; k <= n; k++) {
        lp = ln_nf - lngamma(k + 1) - lngamma(n - k + 1) + k * ln_p + (n - k) * ln_q
        if (lp <= thresh) s = s + exp(lp)
    }
    if (s > 1) s = 1
    if (s < 0) s = 0
    return(s)
}

real scalar kp_cohort_mean_corr(
    pointer(real colvector) colvector res_ptrs,
    pointer(real colvector) colvector day_ptrs,
    real scalar n_cohorts_out,
    real scalar ov_pairs_out
)
{
    real scalar n, i, g, h, n_c, k_g, k_h, total_sum, ov_pairs
    real scalar m_gg, m_gh, ov_s, ov_e, pos
    string colvector keys, u_keys
    real colvector g_members, h_members, d_g, d_h
    real colvector g_first, g_last, g_contig, sum_u, sum_v
    real matrix mat_g, mat_h, c_mat, u_mat
    real colvector norms, valid, pos_g, pos_h
    real scalar pa, pb
    pointer(real colvector) colvector cohort_members, cohort_days
    pointer(real matrix) colvector cohort_mats

    n = rows(res_ptrs)
    keys = J(n, 1, "")
    for (i = 1; i <= n; i++) {
        d_g = *day_ptrs[i]
        m_gg = rows(d_g)
        if (m_gg == 0) {
            keys[i] = "EMPTY"
        }
        else if (d_g[m_gg] - d_g[1] + 1 == m_gg) {
            keys[i] = sprintf("C:%f:%f", d_g[1], d_g[m_gg])
        }
        else {
            keys[i] = "S:" + invtokens(strofreal(d_g', "%12.0f"), ",")
        }
    }

    u_keys = uniqrows(keys)
    n_c = rows(u_keys)
    n_cohorts_out = n_c

    cohort_members = J(n_c, 1, NULL)
    cohort_days = J(n_c, 1, NULL)
    g_first = J(n_c, 1, 0)
    g_last = J(n_c, 1, 0)
    g_contig = J(n_c, 1, 0)

    for (g = 1; g <= n_c; g++) {
        g_members = selectindex(keys :== u_keys[g])
        cohort_members[g] = clone_colvec(g_members)
        d_g = *day_ptrs[g_members[1]]
        cohort_days[g] = clone_colvec(d_g)
        m_gg = rows(d_g)
        if (m_gg > 0) {
            g_first[g] = d_g[1]
            g_last[g] = d_g[m_gg]
            g_contig[g] = (d_g[m_gg] - d_g[1] + 1 == m_gg)
        }
    }

    // Pre-stack contiguous cohort residual matrices for fast vectorized BLAS operations.
    cohort_mats = J(n_c, 1, NULL)
    for (g = 1; g <= n_c; g++) {
        if (g_contig[g] & g_first[g] > 0) {
            g_members = *cohort_members[g]
            k_g = rows(g_members)
            m_gg = g_last[g] - g_first[g] + 1
            mat_g = J(k_g, m_gg, 0)
            for (pos = 1; pos <= k_g; pos++) {
                mat_g[pos, ] = (*res_ptrs[g_members[pos]])'
            }
            cohort_mats[g] = clone_matrix(mat_g)
        }
    }

    total_sum = 0
    ov_pairs = 0

    for (g = 1; g <= n_c; g++) {
        g_members = *cohort_members[g]
        k_g = rows(g_members)
        d_g = *cohort_days[g]
        m_gg = rows(d_g)
        if (m_gg < 2) continue

        if (k_g >= 2) {
            ov_pairs = ov_pairs + k_g * (k_g - 1) / 2
            if (g_contig[g]) {
                mat_g = *cohort_mats[g]
            }
            else {
                mat_g = J(k_g, m_gg, 0)
                for (pos = 1; pos <= k_g; pos++) {
                    mat_g[pos, ] = (*res_ptrs[g_members[pos]])'
                }
            }
            c_mat = mat_g :- (quadrowsum(mat_g) :/ cols(mat_g))
            norms = sqrt(rowsum(c_mat :* c_mat))
            valid = selectindex((norms :> 0) :& (norms :< .))
            if (rows(valid) > 0) {
                u_mat = c_mat[valid, ] :/ norms[valid]
                sum_u = quadcolsum(u_mat)'
                total_sum = total_sum + 0.5 * (quadcross(sum_u, sum_u) - rows(valid))
            }
        }

        for (h = g + 1; h <= n_c; h++) {
            h_members = *cohort_members[h]
            k_h = rows(h_members)
            d_h = *cohort_days[h]
            if (rows(d_h) < 2 | g_last[g] < g_first[h] | g_last[h] < g_first[g]) continue

            if (g_contig[g] & g_contig[h]) {
                ov_s = max((g_first[g], g_first[h]))
                ov_e = min((g_last[g], g_last[h]))
                m_gh = ov_e - ov_s + 1
                if (m_gh < 2) continue
                ov_pairs = ov_pairs + k_g * k_h
                mat_g = (*cohort_mats[g])[, (ov_s - g_first[g] + 1)..(ov_e - g_first[g] + 1)]
                mat_h = (*cohort_mats[h])[, (ov_s - g_first[h] + 1)..(ov_e - g_first[h] + 1)]
            }
            else {
                // Sorted intersection of d_g and d_h.
                pos_g = J(0, 1, 0)
                pos_h = J(0, 1, 0)
                pa = 1
                pb = 1
                while (pa <= rows(d_g) & pb <= rows(d_h)) {
                    if (d_g[pa] < d_h[pb]) pa++
                    else if (d_g[pa] > d_h[pb]) pb++
                    else {
                        pos_g = pos_g \ pa
                        pos_h = pos_h \ pb
                        pa++
                        pb++
                    }
                }
                if (rows(pos_g) < 2) continue
                ov_pairs = ov_pairs + k_g * k_h
                mat_g = J(k_g, rows(pos_g), 0)
                for (pos = 1; pos <= k_g; pos++) {
                    mat_g[pos, ] = (*res_ptrs[g_members[pos]])[pos_g]'
                }
                mat_h = J(k_h, rows(pos_h), 0)
                for (pos = 1; pos <= k_h; pos++) {
                    mat_h[pos, ] = (*res_ptrs[h_members[pos]])[pos_h]'
                }
            }

            c_mat = mat_g :- (quadrowsum(mat_g) :/ cols(mat_g))
            norms = sqrt(rowsum(c_mat :* c_mat))
            valid = selectindex((norms :> 0) :& (norms :< .))
            if (rows(valid) == 0) continue
            sum_u = quadcolsum(c_mat[valid, ] :/ norms[valid])'

            c_mat = mat_h :- (quadrowsum(mat_h) :/ cols(mat_h))
            norms = sqrt(rowsum(c_mat :* c_mat))
            valid = selectindex((norms :> 0) :& (norms :< .))
            if (rows(valid) == 0) continue
            sum_v = quadcolsum(c_mat[valid, ] :/ norms[valid])'

            total_sum = total_sum + quadcross(sum_u, sum_v)
        }
    }

    ov_pairs_out = ov_pairs
    return(total_sum / (n * (n - 1) / 2))
}

real scalar kp_dense_mean_corr(
    pointer(real colvector) colvector res_ptrs,
    pointer(real colvector) colvector day_ptrs
)
{
    real scalar n, i, j, ov_s, ov_e, m, ni, nj, rho, sum_r
    real colvector di, dj, ri, rj, xi, xj, ci, cj
    real scalar pa, pb
    real colvector pi, pj

    n = rows(res_ptrs)
    sum_r = 0
    for (i = 1; i <= n; i++) {
        di = *day_ptrs[i]
        ri = *res_ptrs[i]
        for (j = i + 1; j <= n; j++) {
            dj = *day_ptrs[j]
            rj = *res_ptrs[j]
            if (di[rows(di)] - di[1] + 1 == rows(di) & dj[rows(dj)] - dj[1] + 1 == rows(dj)) {
                ov_s = max((di[1], dj[1]))
                ov_e = min((di[rows(di)], dj[rows(dj)]))
                m = ov_e - ov_s + 1
                if (m < 2) {
                    rho = 0
                }
                else {
                    xi = ri[(ov_s - di[1] + 1)..(ov_e - di[1] + 1)]
                    xj = rj[(ov_s - dj[1] + 1)..(ov_e - dj[1] + 1)]
                    ci = xi :- mean(xi)
                    cj = xj :- mean(xj)
                    ni = sqrt(quadcross(ci, ci))
                    nj = sqrt(quadcross(cj, cj))
                    rho = (ni > 0 & nj > 0) ? (quadcross(ci, cj) / (ni * nj)) : 0
                }
            }
            else {
                pi = J(0, 1, 0)
                pj = J(0, 1, 0)
                pa = 1
                pb = 1
                while (pa <= rows(di) & pb <= rows(dj)) {
                    if (di[pa] < dj[pb]) pa++
                    else if (di[pa] > dj[pb]) pb++
                    else {
                        pi = (pi \ pa)
                        pj = (pj \ pb)
                        pa++
                        pb++
                    }
                }
                if (rows(pi) < 2) rho = 0
                else {
                    ci = ri[pi] :- mean(ri[pi])
                    cj = rj[pj] :- mean(rj[pj])
                    ni = sqrt(quadcross(ci, ci))
                    nj = sqrt(quadcross(cj, cj))
                    rho = (ni > 0 & nj > 0) ? (quadcross(ci, cj) / (ni * nj)) : 0
                }
            }
            sum_r = sum_r + rho
        }
    }
    return(sum_r / (n * (n - 1) / 2))
}

struct es_result scalar run_event_study_stata(
    real scalar with_ct,
    real scalar verify_dense_kp,
    real scalar bhar_reps
)
{
    struct es_result scalar res
    real scalar est_start, est_end, ev_start, ev_end, l1_nom, l2_nom, k_par
    real colvector sec_vec, day_vec, ret_vec, rf_vec, yex_vec, is_ev, csv_ord
    real matrix X_raw_all, obs_lookup, F_day, X_full
    real colvector day_valid, ev_obs, ev_sec, ev_day, sec_lo, sec_hi
    string colvector ev_id_all, ev_ids
    real scalar n_obs, n_days, n_sec, n_ev, i, s, d, r
    real scalar es0, es1, ev0, ev1, r_es0, r_es1, r_ev0, r_ev1
    real scalar contig_est, contig_ev, m_i, dof_i, sig, sig_sq, sse, r2, adj_r2
    real rowvector b_raw, b_ord, perm, x_sum
    real matrix V_raw, V, xtx_inv, X_est, X_ev, ar_mat, sar_mat, real_mat, exp_mat
    real colvector y_est, resid_i, rf_ev, r_ev, fit_ex_ev, exp_ev, ar_ev, c_tau, sar_ev
    real colvector car_vec, car_vf_vec, car_se_vec, scar_vec, dofs_vec, n_est_vec
    real colvector sig_vec, sig_sq_vec, sse_vec, r2_vec, adj_r2_vec
    real matrix betas_mat, beta_ses_mat
    pointer(real colvector) colvector res_ptrs, day_ptrs
    real matrix ev_sort
    real colvector e_days, e_rows, w_days, w_rows, taus, ok_e, ok_w
    real scalar c0, c1, w0, w1, c_car_i, car_i, car_se_i
    real scalar all_balanced
    real matrix est_resid_mat
    real rowvector aar, cum_aar, cs_std_daily, mean_sar_daily
    real scalar caar, sum_of_aar, car_std_dev, d_off
    real colvector fin_d, ar_d
    real colvector aar_est_ts, est_sum, est_cnt, nz_est, rel_e
    real scalar l1_star, s_cda
    real colvector pat_var_terms
    real scalar n_cohorts, ov_pairs, r_bar, patell_vif, bmp_adj, r_bar_dense
    real scalar min_rel, max_rel, span_c, t_rel, s_u, l2_star, t_tot
    real colvector u_sums, u_cnts, nz_c, u_tilde_full, ev_slots, corrado_daily
    real colvector pool_i, slots_i, rk_i, u_ci, fin_w, e_rel, w_rel
    real matrix comb, u_cent
    real colvector p_hat_i
    real scalar p_hat, w_pos
    real matrix daily_mat
    real scalar nt, d_pat_z, d_bmp_t, d_kp_pat_z, d_kp_bmp_t, wt, pt, d_gsign_z
    real scalar sub_r, sub_vif, sub_adj, sub_c, sub_ov
    real colvector sar_d, d_pat_var
    real colvector bhar_vec, sorted_bhar, centered, samp, diff_b, idx_b
    real scalar fg, bg, m_bhar, med_bhar, sd_bhar, m3_bhar, sk_bhar, s_bh, t_unadj, t_sa
    real scalar n_b, sqrt_nb, exceed, rep, bm, bs, b_g, b_r, tb
    real colvector ct_num, ct_cnt, ct_valid, ct_idx, y_p
    real matrix X_p
    real scalar t_idx, t0, t1, r_ct, T_p, nw_lag

    est_start = -250
    est_end = -11
    ev_start = -5
    ev_end = 5
    l1_nom = est_end - est_start + 1
    l2_nom = ev_end - ev_start + 1
    k_par = 6
    perm = (6, 1, 2, 3, 4, 5)

    sec_vec   = st_data(., "sec_idx")
    day_vec   = st_data(., "day_idx")
    ret_vec   = st_data(., "return")
    rf_vec    = st_data(., "rf")
    yex_vec   = st_data(., "y_ex")
    X_raw_all = st_data(., ("mkt_rf", "smb", "hml", "rmw", "cma"))
    is_ev     = st_data(., "is_event")
    csv_ord   = st_data(., "csv_row")
    ev_id_all = st_sdata(., "event_id")

    n_obs  = rows(sec_vec)
    n_days = max(day_vec)
    n_sec  = max(sec_vec)

    obs_lookup = J(n_sec, n_days, 0)
    sec_lo = J(n_sec, 1, .)
    sec_hi = J(n_sec, 1, .)
    F_day = J(n_days, 6, .)

    for (r = 1; r <= n_obs; r++) {
        s = sec_vec[r]
        d = day_vec[r]
        obs_lookup[s, d] = r
        if (missing(sec_lo[s])) sec_lo[s] = r
        sec_hi[s] = r
        if (missing(F_day[d, 1]) & !missing(rf_vec[r])) F_day[d, 1] = rf_vec[r]
        if (missing(F_day[d, 2]) & !missing(X_raw_all[r, 1])) F_day[d, 2] = X_raw_all[r, 1]
        if (missing(F_day[d, 3]) & !missing(X_raw_all[r, 2])) F_day[d, 3] = X_raw_all[r, 2]
        if (missing(F_day[d, 4]) & !missing(X_raw_all[r, 3])) F_day[d, 4] = X_raw_all[r, 3]
        if (missing(F_day[d, 5]) & !missing(X_raw_all[r, 4])) F_day[d, 5] = X_raw_all[r, 4]
        if (missing(F_day[d, 6]) & !missing(X_raw_all[r, 5])) F_day[d, 6] = X_raw_all[r, 5]
    }

    X_full = (J(n_days, 1, 1), F_day[, 2..6])
    day_valid = (rowmissing(F_day) :== 0)

    ev_obs = selectindex(is_ev :== 1)
    // Preserve original CSV file row ordering for event records.
    ev_sort = sort((ev_obs, csv_ord[ev_obs]), 2)
    ev_obs = ev_sort[, 1]
    n_ev = rows(ev_obs)
    ev_sec = sec_vec[ev_obs]
    ev_day = day_vec[ev_obs]
    ev_ids = ev_id_all[ev_obs]

    betas_mat    = J(n_ev, k_par, .)
    beta_ses_mat = J(n_ev, k_par, .)
    n_est_vec    = J(n_ev, 1, .)
    dofs_vec     = J(n_ev, 1, .)
    sig_vec      = J(n_ev, 1, .)
    sig_sq_vec   = J(n_ev, 1, .)
    sse_vec      = J(n_ev, 1, .)
    r2_vec       = J(n_ev, 1, .)
    adj_r2_vec   = J(n_ev, 1, .)

    ar_mat   = J(n_ev, l2_nom, .)
    sar_mat  = J(n_ev, l2_nom, .)
    real_mat = J(n_ev, l2_nom, .)
    exp_mat  = J(n_ev, l2_nom, .)
    car_vec    = J(n_ev, 1, .)
    car_vf_vec = J(n_ev, 1, .)
    car_se_vec = J(n_ev, 1, .)
    scar_vec   = J(n_ev, 1, .)

    res_ptrs = J(n_ev, 1, NULL)
    day_ptrs = J(n_ev, 1, NULL)

    all_balanced = 1
    est_resid_mat = J(n_ev, l1_nom, .)

    for (i = 1; i <= n_ev; i++) {
        s = ev_sec[i]
        d = ev_day[i]
        es0 = d + est_start
        es1 = d + est_end
        ev0 = d + ev_start
        ev1 = d + ev_end

        contig_est = 0
        if (es0 >= 1 & es1 <= n_days) {
            if (all(day_valid[es0..es1])) {
                r_es0 = obs_lookup[s, es0]
                r_es1 = obs_lookup[s, es1]
                if (r_es0 > 0 & r_es1 > 0 & (r_es1 - r_es0 + 1 == l1_nom)) {
                    if (missing(yex_vec[r_es0..r_es1]) == 0) {
                        contig_est = 1
                    }
                }
            }
        }

        if (contig_est) {
            stata(sprintf("quietly regress y_ex mkt_rf smb hml rmw cma in %f/%f", r_es0, r_es1), 1)
            e_days = (es0::es1)
            e_rows = (r_es0::r_es1)
        }
        else {
            all_balanced = 0
            c0 = max((1, es0))
            c1 = min((n_days, es1))
            e_days = (c0::c1)
            e_rows = obs_lookup[s, e_days]'
            ok_e = (e_rows :> 0) :& day_valid[e_days]
            e_days = select(e_days, ok_e)
            e_rows = select(e_rows, ok_e)
            ok_e = (yex_vec[e_rows] :< .)
            e_days = select(e_days, ok_e)
            e_rows = select(e_rows, ok_e)
            stata(sprintf("quietly regress y_ex mkt_rf smb hml rmw cma if day_idx >= %f & day_idx <= %f in %f/%f", es0, es1, sec_lo[s], sec_hi[s]), 1)
        }

        b_raw  = st_matrix("e(b)")
        b_ord  = b_raw[perm]
        V_raw  = st_matrix("e(V)")
        V      = V_raw[perm, perm]
        sig    = st_numscalar("e(rmse)")
        sig_sq = sig * sig
        sse    = st_numscalar("e(rss)")
        r2     = st_numscalar("e(r2)")
        adj_r2 = st_numscalar("e(r2_a)")
        m_i    = st_numscalar("e(N)")
        dof_i  = st_numscalar("e(df_r)")
        xtx_inv = V :/ sig_sq

        X_est   = X_full[e_days, ]
        y_est   = yex_vec[e_rows]
        resid_i = y_est - X_est * b_ord'

        betas_mat[i, ]    = b_ord
        beta_ses_mat[i, ] = sqrt(diagonal(V))'
        n_est_vec[i]      = m_i
        dofs_vec[i]       = dof_i
        sig_vec[i]        = sig
        sig_sq_vec[i]     = sig_sq
        sse_vec[i]        = sse
        r2_vec[i]         = r2
        adj_r2_vec[i]     = adj_r2

        res_ptrs[i] = clone_colvec(resid_i)
        day_ptrs[i] = clone_colvec(e_days)
        if (contig_est) {
            est_resid_mat[i, ] = resid_i'
        }

        contig_ev = 0
        if (ev0 >= 1 & ev1 <= n_days) {
            if (all(day_valid[ev0..ev1])) {
                r_ev0 = obs_lookup[s, ev0]
                r_ev1 = obs_lookup[s, ev1]
                if (r_ev0 > 0 & r_ev1 > 0 & (r_ev1 - r_ev0 + 1 == l2_nom)) {
                    if (missing(ret_vec[r_ev0..r_ev1]) == 0) {
                        contig_ev = 1
                    }
                }
            }
        }

        if (contig_ev) {
            w_days = (ev0::ev1)
            w_rows = (r_ev0::r_ev1)
        }
        else {
            all_balanced = 0
            w0 = max((1, ev0))
            w1 = min((n_days, ev1))
            w_days = (w0::w1)
            w_rows = obs_lookup[s, w_days]'
            ok_w = (w_rows :> 0) :& day_valid[w_days]
            w_days = select(w_days, ok_w)
            w_rows = select(w_rows, ok_w)
            ok_w = (ret_vec[w_rows] :< .)
            w_days = select(w_days, ok_w)
            w_rows = select(w_rows, ok_w)
        }

        X_ev      = X_full[w_days, ]
        rf_ev     = F_day[w_days, 1]
        r_ev      = ret_vec[w_rows]
        fit_ex_ev = X_ev * b_ord'
        exp_ev    = rf_ev + fit_ex_ev
        ar_ev     = (r_ev - rf_ev) - fit_ex_ev
        c_tau     = 1 :+ rowsum((X_ev * xtx_inv) :* X_ev)
        sar_ev    = ar_ev :/ (sig * sqrt(c_tau))

        car_i     = quadsum(ar_ev)
        x_sum     = quadcolsum(X_ev)
        c_car_i   = rows(w_days) + (x_sum * xtx_inv * x_sum')
        car_se_i  = sig * sqrt(c_car_i)

        if (contig_ev) {
            ar_mat[i, ]   = ar_ev'
            sar_mat[i, ]  = sar_ev'
            real_mat[i, ] = r_ev'
            exp_mat[i, ]  = exp_ev'
        }
        else {
            taus = w_days :- d :- ev_start :+ 1
            ar_mat[i, taus]   = ar_ev'
            sar_mat[i, taus]  = sar_ev'
            real_mat[i, taus] = r_ev'
            exp_mat[i, taus]  = exp_ev'
        }

        car_vec[i]    = car_i
        car_vf_vec[i] = c_car_i
        car_se_vec[i] = car_se_i
        scar_vec[i]   = car_i / car_se_i
    }

    // Cross-sectional AAR and CAAR.
    aar = J(1, l2_nom, .)
    cs_std_daily = J(1, l2_nom, .)
    mean_sar_daily = J(1, l2_nom, .)
    for (d_off = 1; d_off <= l2_nom; d_off++) {
        fin_d = selectindex(ar_mat[, d_off] :< .)
        ar_d = ar_mat[fin_d, d_off]
        aar[d_off] = mean(ar_d)
        cs_std_daily[d_off] = sqrt(variance(ar_d))
        mean_sar_daily[d_off] = mean(sar_mat[fin_d, d_off])
    }
    cum_aar = runningsum(aar')'
    caar = mean(car_vec)
    sum_of_aar = quadsum(aar)
    car_std_dev = sqrt(variance(car_vec))

    // 1. Cross-Sectional t.
    res.cs_t = caar / (car_std_dev / sqrt(n_ev))
    res.cs_p = 2 * ttail(n_ev - 1, abs(res.cs_t))

    // 2. Brown-Warner (1980, 1985) CDA t.
    if (all_balanced) {
        aar_est_ts = mean(est_resid_mat)'
        l1_star = l1_nom
    }
    else {
        est_sum = J(l1_nom, 1, 0)
        est_cnt = J(l1_nom, 1, 0)
        for (i = 1; i <= n_ev; i++) {
            rel_e = (*day_ptrs[i]) :- ev_day[i] :- est_start :+ 1
            est_sum[rel_e] = est_sum[rel_e] + (*res_ptrs[i])
            est_cnt[rel_e] = est_cnt[rel_e] :+ 1
        }
        nz_est = selectindex(est_cnt :> 0)
        aar_est_ts = est_sum[nz_est] :/ est_cnt[nz_est]
        l1_star = rows(nz_est)
    }
    s_cda = sqrt(variance(aar_est_ts))
    res.cda_t = caar / (sqrt(l2_nom) * s_cda)
    res.cda_p = 2 * ttail(l1_star - 1, abs(res.cda_t))

    // 3. Patell (1976) Z.
    pat_var_terms = dofs_vec :/ (dofs_vec :- 2)
    res.patell_z = quadsum(scar_vec) / sqrt(quadsum(pat_var_terms))
    res.patell_p = 2 * normal(-abs(res.patell_z))

    // 4. Boehmer-Musumeci-Poulsen (1991, BMP) t.
    res.bmp_t = sqrt(n_ev) * mean(scar_vec) / sqrt(variance(scar_vec))
    res.bmp_p = 2 * ttail(n_ev - 1, abs(res.bmp_t))

    // 5. Kolari-Pynnonen (2010, RFS) exact residual correlation adjustment.
    n_cohorts = 0
    ov_pairs = 0
    r_bar = kp_cohort_mean_corr(res_ptrs, day_ptrs, n_cohorts, ov_pairs)
    res.kp_dense_diff = .
    if (verify_dense_kp) {
        r_bar_dense = kp_dense_mean_corr(res_ptrs, day_ptrs)
        res.kp_dense_diff = abs(r_bar - r_bar_dense)
    }
    patell_vif = 1 + (n_ev - 1) * r_bar
    bmp_adj    = sqrt((1 - r_bar) / patell_vif)
    res.kp_mean_corr  = r_bar
    res.kp_patell_vif = patell_vif
    res.kp_bmp_adj    = bmp_adj
    res.kp_n_cohorts  = n_cohorts
    res.kp_overlapping_pairs = ov_pairs
    res.kp_patell_z = res.patell_z / sqrt(patell_vif)
    res.kp_patell_p = 2 * normal(-abs(res.kp_patell_z))
    res.kp_bmp_t    = res.bmp_t * bmp_adj
    res.kp_bmp_p    = 2 * ttail(n_ev - 1, abs(res.kp_bmp_t))

    // 6. Corrado (1989) / Corrado-Zivney (1992) Rank Test (average mid-ranks).
    min_rel = min((est_start, ev_start))
    max_rel = max((est_end, ev_end))
    span_c = max_rel - min_rel + 1
    u_sums = J(span_c, 1, 0)
    u_cnts = J(span_c, 1, 0)

    if (all_balanced) {
        comb = (est_resid_mat, ar_mat)
        t_tot = l1_nom + l2_nom
        u_cent = J(n_ev, t_tot, 0)
        for (i = 1; i <= n_ev; i++) {
            rk_i = mid_ranks(comb[i, ]')
            u_cent[i, ] = (rk_i' :/ (t_tot + 1)) :- 0.5
        }
        u_tilde_full = quadcolsum(u_cent)' :/ sqrt(n_ev)
        t_rel = t_tot
        s_u = sqrt(mean(u_tilde_full :* u_tilde_full))
        ev_slots = ((l1_nom + 1)::t_tot)
        corrado_daily = u_tilde_full[ev_slots] :/ s_u
        res.corrado_z = quadsum(u_tilde_full[ev_slots]) / (sqrt(l2_nom) * s_u)
    }
    else {
        for (i = 1; i <= n_ev; i++) {
            e_rel = (*day_ptrs[i]) :- ev_day[i] :- min_rel :+ 1
            fin_w = selectindex(ar_mat[i, ]' :< .)
            w_rel = fin_w :+ (ev_start - min_rel)
            pool_i = (*res_ptrs[i]) \ ar_mat[i, fin_w]'
            slots_i = e_rel \ w_rel
            rk_i = mid_ranks(pool_i)
            u_ci = (rk_i :/ (rows(pool_i) + 1)) :- 0.5
            u_sums[slots_i] = u_sums[slots_i] + u_ci
            u_cnts[slots_i] = u_cnts[slots_i] :+ 1
        }
        nz_c = selectindex(u_cnts :> 0)
        u_tilde_full = J(span_c, 1, 0)
        u_tilde_full[nz_c] = u_sums[nz_c] :/ sqrt(u_cnts[nz_c])
        t_rel = rows(nz_c)
        s_u = sqrt(quadsum(u_tilde_full[nz_c] :^ 2) / t_rel)
        ev_slots = ((ev_start - min_rel + 1)::(ev_end - min_rel + 1))
        corrado_daily = u_tilde_full[ev_slots] :/ s_u
        l2_star = sum(u_cnts[ev_slots] :> 0)
        res.corrado_z = quadsum(u_tilde_full[ev_slots]) / (sqrt(l2_star) * s_u)
    }
    res.corrado_p = 2 * normal(-abs(res.corrado_z))
    res.corrado_s_u = s_u
    res.corrado_combined_days = t_rel

    // 7. Cowan (1992) Generalized Sign Test.
    p_hat_i = J(n_ev, 1, 0)
    if (all_balanced) {
        p_hat_i = rowsum(est_resid_mat :> 0) :/ l1_nom
    }
    else {
        for (i = 1; i <= n_ev; i++) {
            p_hat_i[i] = mean((*res_ptrs[i]) :> 0)
        }
    }
    p_hat = mean(p_hat_i)
    w_pos = sum(car_vec :> 0)
    res.cowan_z = (w_pos - n_ev * p_hat) / sqrt(n_ev * p_hat * (1 - p_hat))
    res.cowan_p = 2 * normal(-abs(res.cowan_z))
    res.cowan_pos_cnt = w_pos
    res.cowan_p_hat = p_hat
    res.cowan_binom_p = binom_two_sided_p(w_pos, n_ev, p_hat)

    // Daily parametric + non-parametric tests.
    daily_mat = J(l2_nom, 12, .)
    for (d_off = 1; d_off <= l2_nom; d_off++) {
        fin_d = selectindex(ar_mat[, d_off] :< .)
        nt = rows(fin_d)
        sar_d = sar_mat[fin_d, d_off]
        d_pat_var = dofs_vec[fin_d] :/ (dofs_vec[fin_d] :- 2)
        d_pat_z = quadsum(sar_d) / sqrt(quadsum(d_pat_var))
        d_bmp_t = sqrt(nt) * mean(sar_d) / sqrt(variance(sar_d))
        if (nt == n_ev) {
            d_kp_pat_z = d_pat_z / sqrt(patell_vif)
            d_kp_bmp_t = d_bmp_t * bmp_adj
        }
        else {
            sub_c = 0
            sub_ov = 0
            sub_r = kp_cohort_mean_corr(res_ptrs[fin_d], day_ptrs[fin_d], sub_c, sub_ov)
            sub_vif = 1 + (nt - 1) * sub_r
            sub_adj = sqrt((1 - sub_r) / sub_vif)
            d_kp_pat_z = d_pat_z / sqrt(sub_vif)
            d_kp_bmp_t = d_bmp_t * sub_adj
        }
        wt = sum(ar_mat[fin_d, d_off] :> 0)
        pt = mean(p_hat_i[fin_d])
        d_gsign_z = (wt - nt * pt) / sqrt(nt * pt * (1 - pt))

        daily_mat[d_off, ] = (
            ev_start + d_off - 1,
            nt,
            aar[d_off],
            cum_aar[d_off],
            cs_std_daily[d_off],
            mean_sar_daily[d_off],
            d_pat_z,
            d_bmp_t,
            d_kp_pat_z,
            d_kp_bmp_t,
            corrado_daily[d_off],
            d_gsign_z
        )
    }

    // 8. BHAR & Lyon-Barber-Tsai (1999) skewness-adjusted t + bootstrap.
    bhar_vec = J(n_ev, 1, 0)
    for (i = 1; i <= n_ev; i++) {
        if (all_balanced) {
            fg = compound_gross_vec(real_mat[i, ])
            bg = compound_gross_vec(exp_mat[i, ])
        }
        else {
            fin_w = selectindex(real_mat[i, ]' :< .)
            fg = compound_gross_vec(real_mat[i, fin_w])
            bg = compound_gross_vec(exp_mat[i, fin_w])
        }
        bhar_vec[i] = fg - bg
    }

    m_bhar = mean(bhar_vec)
    sorted_bhar = sort(bhar_vec, 1)
    if (mod(n_ev, 2) == 1) {
        med_bhar = sorted_bhar[(n_ev + 1) / 2]
    }
    else {
        med_bhar = 0.5 * (sorted_bhar[n_ev / 2] + sorted_bhar[n_ev / 2 + 1])
    }
    sd_bhar = sqrt(variance(bhar_vec))
    m3_bhar = quadsum((bhar_vec :- m_bhar) :^ 3)
    sk_bhar = m3_bhar / (n_ev * (sd_bhar^3))
    s_bh = m_bhar / sd_bhar
    t_unadj = sqrt(n_ev) * s_bh
    t_sa = sqrt(n_ev) * (s_bh + (1/3) * sk_bhar * s_bh * s_bh + sk_bhar / (6 * n_ev))
    res.bhar_mean    = m_bhar
    res.bhar_median  = med_bhar
    res.bhar_std     = sd_bhar
    res.bhar_skew    = sk_bhar
    res.bhar_t_unadj = t_unadj
    res.bhar_t_sa    = t_sa
    res.bhar_p_param = 2 * ttail(n_ev - 1, abs(t_sa))

    res.bhar_p_boot = .
    if (bhar_reps > 0) {
        centered = bhar_vec :- m_bhar
        n_b = max((2, min((n_ev, floor(n_ev * 0.25)))))
        sqrt_nb = sqrt(n_b)
        exceed = 0
        for (rep = 1; rep <= bhar_reps; rep++) {
            idx_b = runiformint(n_b, 1, 1, n_ev)
            samp = centered[idx_b]
            bm = mean(samp)
            diff_b = samp :- bm
            bs = sqrt(quadcross(diff_b, diff_b) / (n_b - 1))
            if (bs > 0 & bs < .) {
                b_g = quadsum(diff_b :^ 3) / (n_b * bs * bs * bs)
                b_r = bm / bs
                tb = sqrt_nb * (b_r + (1/3) * b_g * b_r * b_r + b_g / (6 * n_b))
            }
            else {
                tb = 0
            }
            if (abs(tb) >= abs(t_sa)) exceed++
        }
        res.bhar_p_boot = (1 + exceed) / (bhar_reps + 1)
    }

    // 9. Optional Calendar-Time Portfolio Alpha via built-in Stata `newey`.
    res.has_ct = 0
    if (with_ct) {
        ct_num = J(n_days, 1, 0)
        ct_cnt = J(n_days, 1, 0)
        for (i = 1; i <= n_ev; i++) {
            s = ev_sec[i]
            d = ev_day[i]
            t0 = max((1, d + ev_start))
            t1 = min((n_days, d + ev_end))
            for (t_idx = t0; t_idx <= t1; t_idx++) {
                r_ct = obs_lookup[s, t_idx]
                if (r_ct > 0) {
                    if (!missing(ret_vec[r_ct])) {
                        ct_num[t_idx] = ct_num[t_idx] + ret_vec[r_ct]
                        ct_cnt[t_idx] = ct_cnt[t_idx] + 1
                    }
                }
            }
        }
        ct_valid = (ct_cnt :>= 1) :& day_valid
        ct_idx = selectindex(ct_valid)
        T_p = rows(ct_idx)
        if (T_p > k_par) {
            res.has_ct = 1
            y_p = (ct_num[ct_idx] :/ ct_cnt[ct_idx]) :- F_day[ct_idx, 1]
            X_p = F_day[ct_idx, 2..6]
            nw_lag = min((floor(4 * ((T_p / 100)^(2/9))), max((0, T_p - 1))))

            stata("capture frame drop ct_frame", 1)
            stata("frame create ct_frame", 1)
            stata("frame change ct_frame", 1)
            st_addobs(T_p)
            (void) st_addvar("long", "ct_t")
            (void) st_addvar("double", ("ct_y", "mkt_rf", "smb", "hml", "rmw", "cma"))
            st_store(., "ct_t", (1::T_p))
            st_store(., ("ct_y", "mkt_rf", "smb", "hml", "rmw", "cma"), (y_p, X_p))
            stata("quietly tsset ct_t", 1)
            stata("quietly regress ct_y mkt_rf smb hml rmw cma", 1)
            res.ct_r2     = st_numscalar("e(r2)")
            res.ct_adj_r2 = st_numscalar("e(r2_a)")
            stata(sprintf("quietly newey ct_y mkt_rf smb hml rmw cma, lag(%f)", nw_lag), 1)
            b_raw = st_matrix("e(b)")
            V_raw = st_matrix("e(V)")
            res.ct_coefs     = b_raw[perm]
            res.ct_ses       = sqrt(diagonal(V_raw[perm, perm]))'
            res.ct_tstats    = res.ct_coefs :/ res.ct_ses
            res.ct_n_periods = T_p
            res.ct_dof       = st_numscalar("e(df_r)")
            res.ct_nw_lag    = nw_lag
            res.ct_alpha     = res.ct_coefs[1]
            res.ct_alpha_se  = res.ct_ses[1]
            res.ct_alpha_t   = res.ct_tstats[1]
            res.ct_p_value   = 2 * ttail(res.ct_dof, abs(res.ct_alpha_t))
            stata("frame change default", 1)
            stata("capture frame drop ct_frame", 1)
        }
    }

    res.n_included   = n_ev
    res.n_days       = n_days
    res.n_securities = n_sec
    res.caar         = caar
    res.sum_of_aar   = sum_of_aar
    res.car_std_dev  = car_std_dev
    res.daily        = daily_mat

    res.ev_ids       = ev_ids
    res.ev_n_est     = n_est_vec
    res.ev_dof       = dofs_vec
    res.ev_sigma     = sig_vec
    res.ev_sigma_sq  = sig_sq_vec
    res.ev_sse       = sse_vec
    res.ev_r2        = r2_vec
    res.ev_adj_r2    = adj_r2_vec
    res.ev_car       = car_vec
    res.ev_car_vf    = car_vf_vec
    res.ev_car_se    = car_se_vec
    res.ev_scar      = scar_vec
    res.ev_bhar      = bhar_vec
    res.ev_betas     = betas_mat
    res.ev_beta_ses  = beta_ses_mat

    return(res)
}

void push_json_metrics_scalars(struct es_result scalar res, string scalar prefix)
{
    st_local(prefix + "_n_included", json_int(res.n_included))
    st_local(prefix + "_n_days", json_int(res.n_days))
    st_local(prefix + "_n_securities", json_int(res.n_securities))
    st_local(prefix + "_caar", json_num(res.caar))
    st_local(prefix + "_sum_of_aar", json_num(res.sum_of_aar))
    st_local(prefix + "_car_std_dev", json_num(res.car_std_dev))
    st_local(prefix + "_cs_t", json_num(res.cs_t))
    st_local(prefix + "_cs_p", json_num(res.cs_p))
    st_local(prefix + "_cda_t", json_num(res.cda_t))
    st_local(prefix + "_cda_p", json_num(res.cda_p))
    st_local(prefix + "_patell_z", json_num(res.patell_z))
    st_local(prefix + "_patell_p", json_num(res.patell_p))
    st_local(prefix + "_bmp_t", json_num(res.bmp_t))
    st_local(prefix + "_bmp_p", json_num(res.bmp_p))
    st_local(prefix + "_kp_patell_z", json_num(res.kp_patell_z))
    st_local(prefix + "_kp_patell_p", json_num(res.kp_patell_p))
    st_local(prefix + "_kp_bmp_t", json_num(res.kp_bmp_t))
    st_local(prefix + "_kp_bmp_p", json_num(res.kp_bmp_p))
    st_local(prefix + "_kp_mean_corr", json_num(res.kp_mean_corr))
    st_local(prefix + "_kp_patell_vif", json_num(res.kp_patell_vif))
    st_local(prefix + "_kp_bmp_adj", json_num(res.kp_bmp_adj))
    st_local(prefix + "_kp_n_cohorts", json_int(res.kp_n_cohorts))
    st_local(prefix + "_kp_ov_pairs", json_int(res.kp_overlapping_pairs))
    st_local(prefix + "_kp_dense_diff", json_num(res.kp_dense_diff))
    st_local(prefix + "_corrado_z", json_num(res.corrado_z))
    st_local(prefix + "_corrado_p", json_num(res.corrado_p))
    st_local(prefix + "_corrado_s_u", json_num(res.corrado_s_u))
    st_local(prefix + "_corrado_days", json_int(res.corrado_combined_days))
    st_local(prefix + "_cowan_z", json_num(res.cowan_z))
    st_local(prefix + "_cowan_p", json_num(res.cowan_p))
    st_local(prefix + "_cowan_pos", json_int(res.cowan_pos_cnt))
    st_local(prefix + "_cowan_p_hat", json_num(res.cowan_p_hat))
    st_local(prefix + "_cowan_binom_p", json_num(res.cowan_binom_p))
    st_local(prefix + "_bhar_mean", json_num(res.bhar_mean))
    st_local(prefix + "_bhar_median", json_num(res.bhar_median))
    st_local(prefix + "_bhar_std", json_num(res.bhar_std))
    st_local(prefix + "_bhar_skew", json_num(res.bhar_skew))
    st_local(prefix + "_bhar_t_unadj", json_num(res.bhar_t_unadj))
    st_local(prefix + "_bhar_t_sa", json_num(res.bhar_t_sa))
    st_local(prefix + "_bhar_p_param", json_num(res.bhar_p_param))
    st_local(prefix + "_bhar_p_boot", json_num(res.bhar_p_boot))

    if (res.has_ct) {
        st_local(prefix + "_has_ct", "1")
        st_local(prefix + "_ct_alpha", json_num(res.ct_alpha))
        st_local(prefix + "_ct_alpha_se", json_num(res.ct_alpha_se))
        st_local(prefix + "_ct_alpha_t", json_num(res.ct_alpha_t))
        st_local(prefix + "_ct_p_value", json_num(res.ct_p_value))
        st_local(prefix + "_ct_r2", json_num(res.ct_r2))
        st_local(prefix + "_ct_adj_r2", json_num(res.ct_adj_r2))
        st_local(prefix + "_ct_n_periods", json_int(res.ct_n_periods))
        st_local(prefix + "_ct_dof", json_int(res.ct_dof))
        st_local(prefix + "_ct_nw_lag", json_int(res.ct_nw_lag))
        st_local(prefix + "_ct_coefs", "[" + json_num(res.ct_coefs[1]) + "," + json_num(res.ct_coefs[2]) + "," + json_num(res.ct_coefs[3]) + "," + json_num(res.ct_coefs[4]) + "," + json_num(res.ct_coefs[5]) + "," + json_num(res.ct_coefs[6]) + "]")
        st_local(prefix + "_ct_ses", "[" + json_num(res.ct_ses[1]) + "," + json_num(res.ct_ses[2]) + "," + json_num(res.ct_ses[3]) + "," + json_num(res.ct_ses[4]) + "," + json_num(res.ct_ses[5]) + "," + json_num(res.ct_ses[6]) + "]")
        st_local(prefix + "_ct_tstats", "[" + json_num(res.ct_tstats[1]) + "," + json_num(res.ct_tstats[2]) + "," + json_num(res.ct_tstats[3]) + "," + json_num(res.ct_tstats[4]) + "," + json_num(res.ct_tstats[5]) + "," + json_num(res.ct_tstats[6]) + "]")
    }
    else {
        st_local(prefix + "_has_ct", "0")
    }
}

void push_daily_row_locals(struct es_result scalar res, real scalar idx)
{
    st_local("d_tau", json_int(res.daily[idx, 1]))
    st_local("d_n", json_int(res.daily[idx, 2]))
    st_local("d_aar", json_num(res.daily[idx, 3]))
    st_local("d_caar", json_num(res.daily[idx, 4]))
    st_local("d_cs_std", json_num(res.daily[idx, 5]))
    st_local("d_msar", json_num(res.daily[idx, 6]))
    st_local("d_pat", json_num(res.daily[idx, 7]))
    st_local("d_bmp", json_num(res.daily[idx, 8]))
    st_local("d_kppat", json_num(res.daily[idx, 9]))
    st_local("d_kpbmp", json_num(res.daily[idx, 10]))
    st_local("d_corr", json_num(res.daily[idx, 11]))
    st_local("d_gsign", json_num(res.daily[idx, 12]))
}

void push_event_row_locals(struct es_result scalar res, real scalar idx)
{
    st_local("e_id", json_str(res.ev_ids[idx]))
    st_local("e_n_est", json_int(res.ev_n_est[idx]))
    st_local("e_dof", json_int(res.ev_dof[idx]))
    st_local("e_betas", "[" + json_num(res.ev_betas[idx, 1]) + "," + json_num(res.ev_betas[idx, 2]) + "," + json_num(res.ev_betas[idx, 3]) + "," + json_num(res.ev_betas[idx, 4]) + "," + json_num(res.ev_betas[idx, 5]) + "," + json_num(res.ev_betas[idx, 6]) + "]")
    st_local("e_bses", "[" + json_num(res.ev_beta_ses[idx, 1]) + "," + json_num(res.ev_beta_ses[idx, 2]) + "," + json_num(res.ev_beta_ses[idx, 3]) + "," + json_num(res.ev_beta_ses[idx, 4]) + "," + json_num(res.ev_beta_ses[idx, 5]) + "," + json_num(res.ev_beta_ses[idx, 6]) + "]")
    st_local("e_sigma", json_num(res.ev_sigma[idx]))
    st_local("e_sigsq", json_num(res.ev_sigma_sq[idx]))
    st_local("e_sse", json_num(res.ev_sse[idx]))
    st_local("e_r2", json_num(res.ev_r2[idx]))
    st_local("e_adj_r2", json_num(res.ev_adj_r2[idx]))
    st_local("e_car", json_num(res.ev_car[idx]))
    st_local("e_car_vf", json_num(res.ev_car_vf[idx]))
    st_local("e_car_se", json_num(res.ev_car_se[idx]))
    st_local("e_scar", json_num(res.ev_scar[idx]))
    st_local("e_bhar", json_num(res.ev_bhar[idx]))
}
end

// ---------------------------------------------------------------------------
// 1. Parity Dataset Benchmark & Full Reference Check (200 events x 400 days)
// ---------------------------------------------------------------------------
timer on 3
import delimited using "benchmarks/data/parity.csv", clear
timer off 3
quietly timer list 3
local p_load_ms = r(t3) * 1000

timer on 1
gen long csv_row = _n
gen double y_ex = return - rf
egen long day_idx = group(date)
egen long sec_idx = group(security_id)
sort sec_idx day_idx
mata: p_res = run_event_study_stata(1, 1, 500)
timer off 1
quietly timer list 1
local p_ms = r(t1) * 1000
local p_total_ms = `p_load_ms' + `p_ms'

mata:
st_local("p_load_ms_s", json_num(strtoreal(st_local("p_load_ms"))))
st_local("p_ms_s", json_num(strtoreal(st_local("p_ms"))))
st_local("p_total_ms_s", json_num(strtoreal(st_local("p_total_ms"))))
push_json_metrics_scalars(p_res, "p")
st_local("p_n_daily", strofreal(rows(p_res.daily)))
end

// ---------------------------------------------------------------------------
// 2. Scale Dataset Benchmark (10,000 events x 2,500 days)
// ---------------------------------------------------------------------------
// Run full 10,000-event regress loop + Mata pipeline; cap iterations cleanly at 1
// (instead of 3 warm iterations) if single-run time > 15s so total batch runtime stays < 60s.
timer on 4
import delimited using "benchmarks/data/scale.csv", clear
timer off 4
quietly timer list 4
local s_load_ms = r(t4) * 1000

timer on 2
gen long csv_row = _n
gen double y_ex = return - rf
egen long day_idx = group(date)
egen long sec_idx = group(security_id)
sort sec_idx day_idx
mata: s_res = run_event_study_stata(0, 0, 2000)
timer off 2
quietly timer list 2
local s_run1_ms = r(t2) * 1000

local s_med_ms = `s_run1_ms'
mata: st_local("scale_runs_json", "[" + json_num(strtoreal(st_local("s_run1_ms"))) + "]")
local scale_note "Full 10,000-event scale.csv run via Stata regress loop + Mata (2,000 BHAR bootstrap reps); capped at 1 iteration instead of 3 to stay within 60s batch timeout."

if `s_run1_ms' < 15000 {
    timer clear 5
    timer on 5
    mata: s_res = run_event_study_stata(0, 0, 2000)
    timer off 5
    quietly timer list 5
    local s_run2_ms = r(t5) * 1000

    timer clear 6
    timer on 6
    mata: s_res = run_event_study_stata(0, 0, 2000)
    timer off 6
    quietly timer list 6
    local s_run3_ms = r(t6) * 1000

    mata:
    r1v = strtoreal(st_local("s_run1_ms"))
    r2v = strtoreal(st_local("s_run2_ms"))
    r3v = strtoreal(st_local("s_run3_ms"))
    runs_v = sort((r1v \ r2v \ r3v), 1)
    st_local("s_med_ms", sprintf("%25.17g", runs_v[2]))
    st_local("scale_runs_json", "[" + json_num(r1v) + ", " + json_num(r2v) + ", " + json_num(r3v) + "]")
    end
    local scale_note "Full 10,000-event scale.csv across 3 iterations via Stata regress loop + Mata (uncapped)."
}

local stata_ver "StataNow `c(stata_version)' SE (born `c(born_date)')"
local s_total_ms = `s_load_ms' + `s_med_ms'
mata:
st_local("s_load_ms_s", json_num(strtoreal(st_local("s_load_ms"))))
st_local("s_med_ms_s", json_num(strtoreal(st_local("s_med_ms"))))
st_local("s_total_ms_s", json_num(strtoreal(st_local("s_total_ms"))))
st_local("s_runs_s", strtrim(st_local("scale_runs_json")))
push_json_metrics_scalars(s_res, "s")
st_local("s_n_daily", strofreal(rows(s_res.daily)))
end

// ---------------------------------------------------------------------------
// 3. Emit Strict RFC-8259 JSON via Stata `file open` / `file write`
// ---------------------------------------------------------------------------
file open fh using "benchmarks/stata_results.json", write replace

file write fh `"{"' _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": "`stata_ver'","' _n
file write fh `"  "parity_ms": `p_ms_s',"' _n
file write fh `"  "parity_load_ms": `p_load_ms_s',"' _n
file write fh `"  "parity_total_ms": `p_total_ms_s',"' _n
file write fh `"  "scale_ms_median": `s_med_ms_s',"' _n
file write fh `"  "scale_load_ms": `s_load_ms_s',"' _n
file write fh `"  "scale_total_ms": `s_total_ms_s',"' _n
file write fh `"  "scale_runs_ms": `s_runs_s',"' _n
file write fh `"  "scale_n": `s_n_included',"' _n
file write fh `"  "scale_note": "`scale_note'","' _n

file write fh `"  "parity_metrics": {"' _n
file write fh `"    "model": "ff5","' _n
file write fh `"    "n_included": `p_n_included',"' _n
file write fh `"    "n_days": `p_n_days',"' _n
file write fh `"    "n_securities": `p_n_securities',"' _n
file write fh `"    "load_ms": `p_load_ms_s',"' _n
file write fh `"    "compute_ms": `p_ms_s',"' _n
file write fh `"    "elapsed_ms": `p_total_ms_s',"' _n
file write fh `"    "caar": `p_caar',"' _n
file write fh `"    "sum_of_aar": `p_sum_of_aar',"' _n
file write fh `"    "car_std_dev": `p_car_std_dev',"' _n
file write fh `"    "cross_sectional_t": `p_cs_t',"' _n
file write fh `"    "cross_sectional_p": `p_cs_p',"' _n
file write fh `"    "cda_t": `p_cda_t',"' _n
file write fh `"    "cda_p": `p_cda_p',"' _n
file write fh `"    "patell_z": `p_patell_z',"' _n
file write fh `"    "patell_p": `p_patell_p',"' _n
file write fh `"    "bmp_t": `p_bmp_t',"' _n
file write fh `"    "bmp_p": `p_bmp_p',"' _n
file write fh `"    "kp_patell_z": `p_kp_patell_z',"' _n
file write fh `"    "kp_patell_p": `p_kp_patell_p',"' _n
file write fh `"    "kp_bmp_t": `p_kp_bmp_t',"' _n
file write fh `"    "kp_bmp_p": `p_kp_bmp_p',"' _n
file write fh `"    "kp_mean_correlation": `p_kp_mean_corr',"' _n
file write fh `"    "kp_patell_vif": `p_kp_patell_vif',"' _n
file write fh `"    "kp_bmp_adjustment_factor": `p_kp_bmp_adj',"' _n
file write fh `"    "kp_n_cohorts": `p_kp_n_cohorts',"' _n
file write fh `"    "kp_overlapping_pairs": `p_kp_ov_pairs',"' _n
file write fh `"    "kp_dense_vs_cohort_diff": `p_kp_dense_diff',"' _n
file write fh `"    "corrado_rank_z": `p_corrado_z',"' _n
file write fh `"    "corrado_rank_p": `p_corrado_p',"' _n
file write fh `"    "corrado_rank_std_dev": `p_corrado_s_u',"' _n
file write fh `"    "corrado_combined_days": `p_corrado_days',"' _n
file write fh `"    "cowan_gsign_z": `p_cowan_z',"' _n
file write fh `"    "cowan_gsign_p": `p_cowan_p',"' _n
file write fh `"    "cowan_positive_count": `p_cowan_pos',"' _n
file write fh `"    "cowan_estimation_positive_fraction": `p_cowan_p_hat',"' _n
file write fh `"    "cowan_exact_binomial_p": `p_cowan_binom_p',"' _n
file write fh `"    "bhar": {"' _n
file write fh `"      "n_events": `p_n_included',"' _n
file write fh `"      "mean_bhar": `p_bhar_mean',"' _n
file write fh `"      "median_bhar": `p_bhar_median',"' _n
file write fh `"      "std_bhar": `p_bhar_std',"' _n
file write fh `"      "skewness": `p_bhar_skew',"' _n
file write fh `"      "t_unadjusted": `p_bhar_t_unadj',"' _n
file write fh `"      "t_skewness_adjusted": `p_bhar_t_sa',"' _n
file write fh `"      "p_value_parametric": `p_bhar_p_param',"' _n
file write fh `"      "p_value_bootstrap": `p_bhar_p_boot'"' _n
file write fh `"    },"' _n
file write fh `"    "mean_bhar": `p_bhar_mean',"' _n
file write fh `"    "bhar_t_sa": `p_bhar_t_sa',"' _n

file write fh `"    "daily": ["' _n
forvalues d = 1/`p_n_daily' {
    mata: push_daily_row_locals(p_res, `d')
    local comma ","
    if `d' == `p_n_daily' local comma ""
    file write fh `"      {"tau": `d_tau', "n_events": `d_n', "aar": `d_aar', "cumulative_aar": `d_caar', "cross_sectional_std": `d_cs_std', "mean_sar": `d_msar', "patell_z": `d_pat', "bmp_t": `d_bmp', "kp_patell_z": `d_kppat', "kp_bmp_t": `d_kpbmp', "corrado_rank_z": `d_corr', "cowan_gsign_z": `d_gsign'}`comma'"' _n
}
file write fh `"    ],"' _n

if "`p_has_ct'" == "1" {
    file write fh `"    "calendar_time": {"' _n
    file write fh `"      "alpha": `p_ct_alpha',"' _n
    file write fh `"      "alpha_se": `p_ct_alpha_se',"' _n
    file write fh `"      "alpha_t": `p_ct_alpha_t',"' _n
    file write fh `"      "p_value": `p_ct_p_value',"' _n
    file write fh `"      "r_squared": `p_ct_r2',"' _n
    file write fh `"      "adj_r_squared": `p_ct_adj_r2',"' _n
    file write fh `"      "n_periods": `p_ct_n_periods',"' _n
    file write fh `"      "dof": `p_ct_dof',"' _n
    file write fh `"      "newey_west_lag": `p_ct_nw_lag',"' _n
    file write fh `"      "coefficients": `p_ct_coefs',"' _n
    file write fh `"      "std_errors": `p_ct_ses',"' _n
    file write fh `"      "t_stats": `p_ct_tstats'"' _n
    file write fh `"    },"' _n
}
else {
    file write fh `"    "calendar_time": null,"' _n
}

file write fh `"    "events": ["' _n
forvalues i = 1/`p_n_included' {
    mata: push_event_row_locals(p_res, `i')
    local comma ","
    if `i' == `p_n_included' local comma ""
    file write fh `"      {"event_id": `e_id', "n_est": `e_n_est', "dof": `e_dof', "betas": `e_betas', "beta_std_errors": `e_bses', "sigma": `e_sigma', "sigma_sq": `e_sigsq', "sse": `e_sse', "r_squared": `e_r2', "adj_r_squared": `e_adj_r2', "car": `e_car', "car_variance_factor": `e_car_vf', "car_std_error": `e_car_se', "scar": `e_scar', "bhar": `e_bhar'}`comma'"' _n
}
file write fh `"    ]"' _n
file write fh `"  },"' _n

file write fh `"  "scale_metrics": {"' _n
file write fh `"    "model": "ff5","' _n
file write fh `"    "n_included": `s_n_included',"' _n
file write fh `"    "n_days": `s_n_days',"' _n
file write fh `"    "n_securities": `s_n_securities',"' _n
file write fh `"    "load_ms": `s_load_ms_s',"' _n
file write fh `"    "compute_ms": `s_med_ms_s',"' _n
file write fh `"    "median_ms": `s_med_ms_s',"' _n
file write fh `"    "total_ms": `s_total_ms_s',"' _n
file write fh `"    "caar": `s_caar',"' _n
file write fh `"    "sum_of_aar": `s_sum_of_aar',"' _n
file write fh `"    "car_std_dev": `s_car_std_dev',"' _n
file write fh `"    "cross_sectional_t": `s_cs_t',"' _n
file write fh `"    "cross_sectional_p": `s_cs_p',"' _n
file write fh `"    "cda_t": `s_cda_t',"' _n
file write fh `"    "cda_p": `s_cda_p',"' _n
file write fh `"    "patell_z": `s_patell_z',"' _n
file write fh `"    "patell_p": `s_patell_p',"' _n
file write fh `"    "bmp_t": `s_bmp_t',"' _n
file write fh `"    "bmp_p": `s_bmp_p',"' _n
file write fh `"    "kp_patell_z": `s_kp_patell_z',"' _n
file write fh `"    "kp_patell_p": `s_kp_patell_p',"' _n
file write fh `"    "kp_bmp_t": `s_kp_bmp_t',"' _n
file write fh `"    "kp_bmp_p": `s_kp_bmp_p',"' _n
file write fh `"    "kp_mean_correlation": `s_kp_mean_corr',"' _n
file write fh `"    "kp_patell_vif": `s_kp_patell_vif',"' _n
file write fh `"    "kp_bmp_adjustment_factor": `s_kp_bmp_adj',"' _n
file write fh `"    "kp_n_cohorts": `s_kp_n_cohorts',"' _n
file write fh `"    "kp_overlapping_pairs": `s_kp_ov_pairs',"' _n
file write fh `"    "corrado_rank_z": `s_corrado_z',"' _n
file write fh `"    "corrado_rank_p": `s_corrado_p',"' _n
file write fh `"    "corrado_rank_std_dev": `s_corrado_s_u',"' _n
file write fh `"    "corrado_combined_days": `s_corrado_days',"' _n
file write fh `"    "cowan_gsign_z": `s_cowan_z',"' _n
file write fh `"    "cowan_gsign_p": `s_cowan_p',"' _n
file write fh `"    "cowan_positive_count": `s_cowan_pos',"' _n
file write fh `"    "cowan_estimation_positive_fraction": `s_cowan_p_hat',"' _n
file write fh `"    "cowan_exact_binomial_p": `s_cowan_binom_p',"' _n
file write fh `"    "bhar": {"' _n
file write fh `"      "n_events": `s_n_included',"' _n
file write fh `"      "mean_bhar": `s_bhar_mean',"' _n
file write fh `"      "median_bhar": `s_bhar_median',"' _n
file write fh `"      "std_bhar": `s_bhar_std',"' _n
file write fh `"      "skewness": `s_bhar_skew',"' _n
file write fh `"      "t_unadjusted": `s_bhar_t_unadj',"' _n
file write fh `"      "t_skewness_adjusted": `s_bhar_t_sa',"' _n
file write fh `"      "p_value_parametric": `s_bhar_p_param',"' _n
file write fh `"      "p_value_bootstrap": `s_bhar_p_boot'"' _n
file write fh `"    },"' _n
file write fh `"    "mean_bhar": `s_bhar_mean',"' _n
file write fh `"    "bhar_t_sa": `s_bhar_t_sa'"' _n
file write fh `"  }"' _n
file write fh `"}"' _n

file close fh
exit, clear
