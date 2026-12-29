#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle and benchmark for eventstudy-rs.
#
# Uses ONLY pre-installed base/recommended/benchmark-host packages:
#   base, stats, data.table, sandwich
# Zero install.packages() calls and zero external JSON packages (pure base R JSON).
#
# Implements the exact FF5 event-study specification from docs/MATH_SPEC.md
# and benchmarks/bench_python.py:
#   - Fama-French 5-factor estimation-window OLS via Householder QR with column pivoting
#   - AR, CAR, AAR, CAAR, exact forecast-error variance factors C_tau and C_CAR, SAR, SCAR
#   - Cross-Sectional t, Brown-Warner (1980, 1985) CDA t, Patell (1976) Z, BMP (1991) t
#   - Kolari-Pynnonen (2010, RFS) exact residual correlation adjustment (cohort-sum
#     acceleration + explicit dense N x N verification on parity.csv)
#   - Corrado (1989) / Corrado-Zivney (1992) non-parametric rank test (average mid-ranks)
#   - Cowan (1992) generalized sign test (normal Z + exact two-sided binomial p-value)
#   - BHAR (log-space expm1/log1p + wipeout fallback), Lyon-Barber-Tsai (1999) t_sa,
#     and deterministic bootstrap
#   - Calendar-Time Portfolio Alpha (EW, OLS, Newey-West 1987 HAC via sandwich::NeweyWest)
#
# Usage:
#   Rscript benchmarks/bench_r.R [--parity-csv PATH] [--scale-csv PATH]
#                                [--runs 3] [--bhar-reps 2000] [--output PATH]

suppressPackageStartupMessages({
  library(data.table)
  library(stats)
  library(sandwich)
})

EST_START <- -250L
EST_END   <- -11L
EV_START  <- -5L
EV_END    <- 5L
MAX_TOTAL_SCALE_MS <- 45000.0
SINGLE_RUN_CAP_MS  <- 15000.0

parse_args <- function(raw_args) {
  cfg <- list(
    parity_csv = "benchmarks/data/parity.csv",
    scale_csv  = "benchmarks/data/scale.csv",
    runs       = 3L,
    bhar_reps  = 2000L,
    output     = "benchmarks/r_results.json"
  )
  i <- 1L
  n <- length(raw_args)
  while (i <= n) {
    flag <- raw_args[i]
    if (flag == "--parity-csv" && i < n) {
      i <- i + 1L
      cfg$parity_csv <- raw_args[i]
    } else if (flag == "--scale-csv" && i < n) {
      i <- i + 1L
      cfg$scale_csv <- raw_args[i]
    } else if (flag == "--runs" && i < n) {
      i <- i + 1L
      cfg$runs <- max(1L, as.integer(raw_args[i]))
    } else if (flag == "--bhar-reps" && i < n) {
      i <- i + 1L
      cfg$bhar_reps <- max(0L, as.integer(raw_args[i]))
    } else if (flag == "--output" && i < n) {
      i <- i + 1L
      cfg$output <- raw_args[i]
    } else if (flag == "--help" || flag == "-h") {
      cat(paste(
        "Usage: Rscript benchmarks/bench_r.R",
        "[--parity-csv PATH] [--scale-csv PATH]",
        "[--runs 3] [--bhar-reps 2000] [--output PATH]\n"
      ))
      quit(save = "no", status = 0L)
    } else {
      stop(sprintf("Unknown or incomplete argument: %s", flag))
    }
    i <- i + 1L
  }
  cfg
}

extract_factor_col <- function(dt, col_name, day_idx, first_pos, n_days) {
  if (!col_name %in% names(dt)) return(NULL)
  arr <- rep(NA_real_, n_days)
  vals <- as.numeric(dt[[col_name]])
  # First row per date matches pandas drop_duplicates(subset=["date"], keep="first")
  arr[day_idx[first_pos]] <- vals[first_pos]
  if (anyNA(arr)) {
    fin_pos <- which(is.finite(vals))
    for (pos in fin_pos) {
      di <- day_idx[pos]
      if (is.na(arr[di])) arr[di] <- vals[pos]
    }
  }
  arr
}

load_unified_panel_r <- function(csv_path) {
  if (!file.exists(csv_path)) {
    stop(sprintf("Input CSV not found: %s", csv_path))
  }
  t0 <- proc.time()[["elapsed"]]
  dt <- data.table::fread(
    csv_path,
    colClasses = c(
      date        = "character",
      security_id = "character",
      event_id    = "character"
    ),
    na.strings   = c("NA", ""),
    showProgress = FALSE,
    data.table   = TRUE
  )

  d_col <- dt[["date"]]
  dates <- sort(unique(d_col[!is.na(d_col)]))
  n_days <- length(dates)
  day_idx <- match(d_col, dates)

  # Preserve first-seen security ordering matching Rust and Python loaders
  s_col <- dt[["security_id"]]
  sec_ids <- unique(s_col[!is.na(s_col)])
  n_sec <- length(sec_ids)
  sec_idx <- match(s_col, sec_ids)

  returns <- matrix(NA_real_, nrow = n_sec, ncol = n_days)
  r_vals <- as.numeric(dt[["return"]])
  valid_cell <- !is.na(sec_idx) & !is.na(day_idx)
  flat_idx <- sec_idx[valid_cell] + (day_idx[valid_cell] - 1L) * n_sec
  returns[flat_idx] <- r_vals[valid_cell]

  first_pos <- which(!duplicated(day_idx) & !is.na(day_idx))
  factors <- list(
    dates  = dates,
    rf     = extract_factor_col(dt, "rf", day_idx, first_pos, n_days),
    mkt_rf = extract_factor_col(dt, "mkt_rf", day_idx, first_pos, n_days),
    smb    = extract_factor_col(dt, "smb", day_idx, first_pos, n_days),
    hml    = extract_factor_col(dt, "hml", day_idx, first_pos, n_days),
    rmw    = extract_factor_col(dt, "rmw", day_idx, first_pos, n_days),
    cma    = extract_factor_col(dt, "cma", day_idx, first_pos, n_days),
    umd    = extract_factor_col(dt, "umd", day_idx, first_pos, n_days)
  )

  is_ev <- dt[["is_event"]]
  ev_rows <- which(!is.na(is_ev) & is_ev == 1)
  ev_sec <- sec_idx[ev_rows]
  ev_day <- day_idx[ev_rows]
  ev_ids <- as.character(dt[["event_id"]][ev_rows])
  ev_weights <- if ("weight" %in% names(dt)) {
    as.numeric(dt[["weight"]][ev_rows])
  } else {
    rep(NA_real_, length(ev_rows))
  }

  load_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  list(
    dates      = dates,
    sec_ids    = sec_ids,
    n_days     = n_days,
    n_sec      = n_sec,
    returns    = returns,
    factors    = factors,
    event_ids  = ev_ids,
    ev_sec_idx = ev_sec,
    ev_day_idx = ev_day,
    ev_weights = ev_weights,
    load_ms    = load_ms
  )
}

compound_gross_returns <- function(ret_mat) {
  # prod(1 + r_t) via 1 + expm1(sum(log1p(r_t))), exact wipeout fallback when r_t <= -1
  hit_floor <- rowSums(ret_mat <= -1.0) > 0L
  safe_r <- ret_mat
  if (any(hit_floor)) {
    safe_r[hit_floor, ] <- 0.0
  }
  gross <- 1.0 + expm1(rowSums(log1p(safe_r)))
  if (any(hit_floor)) {
    floor_idx <- which(hit_floor)
    for (idx in floor_idx) {
      gross[idx] <- prod(1.0 + ret_mat[idx, ])
    }
  }
  gross
}

kp_mean_corr_cohort_sum <- function(residuals_list, est_days_list) {
  # Exact algebraic cohort-sum Kolari-Pynnonen (2010) mean off-diagonal correlation
  n <- length(residuals_list)
  if (n < 2L) {
    stop("At least 2 events are required for Kolari-Pynnonen correlation")
  }

  # Partition events by exact valid estimation-window calendar-day mask
  keys <- character(n)
  c_first <- integer(n)
  c_last <- integer(n)
  c_contig <- logical(n)
  for (i in seq_len(n)) {
    days <- est_days_list[[i]]
    m <- length(days)
    if (m == 0L) {
      keys[i] <- ""
      c_first[i] <- 0L
      c_last[i] <- 0L
      c_contig[i] <- TRUE
    } else if ((days[m] - days[1L] + 1L) == m) {
      keys[i] <- paste0("C:", days[1L], ":", days[m])
      c_first[i] <- days[1L]
      c_last[i] <- days[m]
      c_contig[i] <- TRUE
    } else {
      keys[i] <- paste0("N:", paste(days, collapse = ","))
      c_first[i] <- days[1L]
      c_last[i] <- days[m]
      c_contig[i] <- FALSE
    }
  }

  cohort_groups <- split(seq_len(n), keys)
  u_keys <- names(cohort_groups)
  n_cohorts <- length(u_keys)

  cohort_first <- integer(n_cohorts)
  cohort_last <- integer(n_cohorts)
  cohort_contig <- logical(n_cohorts)
  cohort_days <- vector("list", n_cohorts)
  cohort_members <- vector("list", n_cohorts)
  cohort_mats <- vector("list", n_cohorts)

  for (g in seq_len(n_cohorts)) {
    members <- cohort_groups[[g]]
    rep_i <- members[1L]
    cohort_first[g] <- c_first[rep_i]
    cohort_last[g] <- c_last[rep_i]
    cohort_contig[g] <- c_contig[rep_i]
    cohort_days[[g]] <- est_days_list[[rep_i]]
    cohort_members[[g]] <- members
    if (cohort_contig[g] && length(est_days_list[[rep_i]]) > 0L) {
      m_len <- length(est_days_list[[rep_i]])
      mat_g <- matrix(0.0, nrow = length(members), ncol = m_len)
      for (pos in seq_along(members)) {
        mat_g[pos, ] <- residuals_list[[members[pos]]]
      }
      cohort_mats[[g]] <- mat_g
    }
  }

  total_corr_sum <- 0.0
  overlapping_pairs <- 0.0

  for (g in seq_len(n_cohorts)) {
    g_first <- cohort_first[g]
    g_last <- cohort_last[g]
    g_contig <- cohort_contig[g]
    g_days <- cohort_days[[g]]
    g_members <- cohort_members[[g]]
    g_len <- if (g_contig) (if (length(g_days) == 0L) 0L else g_last - g_first + 1L) else length(g_days)
    if (g_len < 2L) next

    # Within-cohort exact identity: 0.5 * (||sum u_i||^2 - count_nonzero)
    k_g <- length(g_members)
    if (k_g >= 2L) {
      overlapping_pairs <- overlapping_pairs + as.double(k_g) * as.double(k_g - 1L) * 0.5
      mat_g <- if (g_contig) {
        cohort_mats[[g]]
      } else {
        tmp <- matrix(0.0, nrow = k_g, ncol = g_len)
        for (pos in seq_len(k_g)) tmp[pos, ] <- residuals_list[[g_members[pos]]]
        tmp
      }
      centered_g <- mat_g - rowMeans(mat_g)
      norms_g <- sqrt(rowSums(centered_g * centered_g))
      valid_g <- which(norms_g > 0.0 & is.finite(norms_g))
      if (length(valid_g) > 0L) {
        u_g <- centered_g[valid_g, , drop = FALSE] / norms_g[valid_g]
        sum_u <- colSums(u_g)
        total_corr_sum <- total_corr_sum + 0.5 * (sum(sum_u * sum_u) - as.double(length(valid_g)))
      }
    }

    # Cross-cohort pairs (g < h)
    if (g < n_cohorts) {
      for (h in (g + 1L):n_cohorts) {
        h_first <- cohort_first[h]
        h_last <- cohort_last[h]
        h_contig <- cohort_contig[h]
        h_days <- cohort_days[[h]]
        h_members <- cohort_members[[h]]
        h_len <- if (h_contig) (if (length(h_days) == 0L) 0L else h_last - h_first + 1L) else length(h_days)
        if (h_len < 2L || g_last < h_first || h_last < g_first) next

        if (g_contig && h_contig) {
          ov_start <- max(g_first, h_first)
          ov_end <- min(g_last, h_last)
          if ((ov_end - ov_start + 1L) < 2L) next
          overlapping_pairs <- overlapping_pairs + as.double(k_g) * as.double(length(h_members))
          mg <- cohort_mats[[g]][, (ov_start - g_first + 1L):(ov_end - g_first + 1L), drop = FALSE]
          mh <- cohort_mats[[h]][, (ov_start - h_first + 1L):(ov_end - h_first + 1L), drop = FALSE]
        } else {
          pos_g <- match(h_days, g_days)
          ok_h <- which(!is.na(pos_g))
          if (length(ok_h) < 2L) next
          ok_g <- pos_g[ok_h]
          overlapping_pairs <- overlapping_pairs + as.double(k_g) * as.double(length(h_members))
          mg <- matrix(0.0, nrow = k_g, ncol = length(ok_g))
          for (pos in seq_len(k_g)) mg[pos, ] <- residuals_list[[g_members[pos]]][ok_g]
          mh <- matrix(0.0, nrow = length(h_members), ncol = length(ok_h))
          for (pos in seq_along(h_members)) mh[pos, ] <- residuals_list[[h_members[pos]]][ok_h]
        }

        cg <- mg - rowMeans(mg)
        ng <- sqrt(rowSums(cg * cg))
        vg <- which(ng > 0.0 & is.finite(ng))
        if (length(vg) == 0L) next

        ch <- mh - rowMeans(mh)
        nh <- sqrt(rowSums(ch * ch))
        vh <- which(nh > 0.0 & is.finite(nh))
        if (length(vh) == 0L) next

        sum_u <- colSums(cg[vg, , drop = FALSE] / ng[vg])
        sum_v <- colSums(ch[vh, , drop = FALSE] / nh[vh])
        total_corr_sum <- total_corr_sum + sum(sum_u * sum_v)
      }
    }
  }

  total_pairs <- as.double(n) * as.double(n - 1L) * 0.5
  list(
    mean_corr         = total_corr_sum / total_pairs,
    n_cohorts         = n_cohorts,
    overlapping_pairs = overlapping_pairs
  )
}

kp_mean_corr_dense <- function(residuals_list, est_days_list) {
  # Explicit N x N pairwise Pearson residual correlation matrix (parity cross-check)
  n <- length(residuals_list)
  di_first <- vapply(est_days_list, function(d) d[1L], integer(1L))
  di_last  <- vapply(est_days_list, function(d) d[length(d)], integer(1L))
  di_len   <- vapply(est_days_list, length, integer(1L))
  all_contig <- all((di_last - di_first + 1L) == di_len)

  total_sum <- 0.0
  total_pairs <- as.double(n) * as.double(n - 1L) * 0.5
  for (i in seq_len(n - 1L)) {
    fi <- di_first[i]
    li <- di_last[i]
    di <- est_days_list[[i]]
    ri <- residuals_list[[i]]
    for (j in (i + 1L):n) {
      fj <- di_first[j]
      lj <- di_last[j]
      if (li < fj || lj < fi) next
      rj <- residuals_list[[j]]
      if (all_contig) {
        ov_s <- max(fi, fj)
        ov_e <- min(li, lj)
        if ((ov_e - ov_s + 1L) < 2L) next
        xi <- ri[(ov_s - fi + 1L):(ov_e - fi + 1L)]
        xj <- rj[(ov_s - fj + 1L):(ov_e - fj + 1L)]
      } else {
        dj <- est_days_list[[j]]
        pos_i <- match(dj, di)
        ok_j <- which(!is.na(pos_i))
        if (length(ok_j) < 2L) next
        xi <- ri[pos_i[ok_j]]
        xj <- rj[ok_j]
      }
      ci <- xi - mean(xi)
      cj <- xj - mean(xj)
      ni <- sqrt(sum(ci * ci))
      nj <- sqrt(sum(cj * cj))
      if (ni > 0.0 && nj > 0.0) {
        total_sum <- total_sum + sum(ci * cj) / (ni * nj)
      }
    }
  }
  total_sum / total_pairs
}

run_calendar_time_alpha_r <- function(panel, x_full, rf, ev_start = EV_START, ev_end = EV_END) {
  n_days <- panel$n_days
  returns <- panel$returns
  ev_sec <- panel$ev_sec_idx
  ev_day <- panel$ev_day_idx
  k <- ncol(x_full)

  num <- numeric(n_days)
  cnt <- integer(n_days)
  for (i in seq_along(ev_sec)) {
    s_i <- ev_sec[i]
    d_i <- ev_day[i]
    t0 <- max(1L, d_i + ev_start)
    t1 <- min(n_days, d_i + ev_end)
    if (t0 > t1) next
    idx_rng <- t0:t1
    r_slice <- returns[s_i, idx_rng]
    fin <- is.finite(r_slice)
    if (any(fin)) {
      fin_days <- idx_rng[fin]
      num[fin_days] <- num[fin_days] + r_slice[fin]
      cnt[fin_days] <- cnt[fin_days] + 1L
    }
  }

  day_fac_ok <- (rowSums(!is.finite(x_full)) == 0L) & is.finite(rf)
  valid_days <- which((cnt >= 1L) & day_fac_ok)
  t_p <- length(valid_days)
  if (t_p <= k) return(NULL)

  y_p <- (num[valid_days] / as.double(cnt[valid_days])) - rf[valid_days]
  z_p <- x_full[valid_days, , drop = FALSE]
  nw_lag <- min(as.integer(floor(4.0 * ((as.double(t_p) / 100.0)^(2.0 / 9.0)))), max(0L, t_p - 1L))

  # Named intercept-bearing lm formula ensures centered R^2 and adj R^2 match statsmodels
  ct_df <- data.frame(
    y_p    = y_p,
    mkt_rf = z_p[, 2L],
    smb    = z_p[, 3L],
    hml    = z_p[, 4L],
    rmw    = z_p[, 5L],
    cma    = z_p[, 6L]
  )
  fit_ct <- stats::lm(y_p ~ mkt_rf + smb + hml + rmw + cma, data = ct_df)
  coefs <- unname(stats::coef(fit_ct))
  vcov_nw <- sandwich::NeweyWest(fit_ct, lag = nw_lag, prewhite = FALSE, adjust = TRUE)
  ses <- unname(sqrt(pmax(diag(vcov_nw), 0.0)))
  t_stats <- coefs / ses

  dof <- t_p - k
  sse <- sum(stats::residuals(fit_ct)^2)
  sst <- sum((y_p - mean(y_p))^2)
  r2 <- if (sst > 0.0) 1.0 - sse / sst else 0.0
  adj_r2 <- if (sst > 0.0) 1.0 - (1.0 - r2) * as.double(t_p - 1L) / as.double(dof) else 0.0

  alpha_t <- t_stats[1L]
  alpha_p <- 2.0 * stats::pt(abs(alpha_t), df = dof, lower.tail = FALSE)

  list(
    alpha          = coefs[1L],
    alpha_se       = ses[1L],
    alpha_t        = alpha_t,
    p_value        = alpha_p,
    r_squared      = r2,
    adj_r_squared  = adj_r2,
    n_periods      = t_p,
    dof            = dof,
    newey_west_lag = nw_lag,
    coefficients   = coefs,
    std_errors     = ses,
    t_stats        = t_stats
  )
}

run_event_study_r <- function(
    panel,
    est_start           = EST_START,
    est_end             = EST_END,
    ev_start            = EV_START,
    ev_end              = EV_END,
    include_events      = FALSE,
    verify_dense_kp     = FALSE,
    with_calendar_time  = FALSE,
    bhar_bootstrap_reps = 0L,
    bhar_seed           = 42L
) {
  t_start <- proc.time()[["elapsed"]]

  n_days <- panel$n_days
  returns <- panel$returns
  fac <- panel$factors
  rf <- fac$rf
  x_full <- cbind(
    rep(1.0, n_days),
    fac$mkt_rf,
    fac$smb,
    fac$hml,
    fac$rmw,
    fac$cma
  )
  k <- ncol(x_full)
  n_events <- length(panel$event_ids)
  ev_sec <- panel$ev_sec_idx
  ev_day <- panel$ev_day_idx

  l1_nom <- est_end - est_start + 1L
  l2_nom <- ev_end - ev_start + 1L
  day_valid <- (rowSums(!is.finite(x_full)) == 0L) & is.finite(rf)
  rank_tol_scale <- .Machine$double.eps * 100.0

  betas        <- matrix(NA_real_, nrow = n_events, ncol = k)
  beta_ses     <- matrix(NA_real_, nrow = n_events, ncol = k)
  n_ests       <- integer(n_events)
  dofs         <- integer(n_events)
  sse_arr      <- numeric(n_events)
  sigma_sq_arr <- numeric(n_events)
  sigma_arr    <- numeric(n_events)
  r2_arr       <- numeric(n_events)
  adj_r2_arr   <- numeric(n_events)

  ar_mat       <- matrix(NA_real_, nrow = n_events, ncol = l2_nom)
  sar_mat      <- matrix(NA_real_, nrow = n_events, ncol = l2_nom)
  realized_mat <- matrix(NA_real_, nrow = n_events, ncol = l2_nom)
  expected_mat <- matrix(NA_real_, nrow = n_events, ncol = l2_nom)
  car_arr      <- numeric(n_events)
  car_vf_arr   <- numeric(n_events)
  car_se_arr   <- numeric(n_events)
  scar_arr     <- numeric(n_events)

  all_balanced   <- TRUE
  est_resid_mat  <- matrix(NA_real_, nrow = n_events, ncol = l1_nom)
  residuals_list <- vector("list", n_events)
  est_days_list  <- vector("list", n_events)

  # Group events by calendar event day to batch identical estimation-window QR solves
  day_groups <- split(seq_len(n_events), ev_day)
  eye_k <- diag(k)

  for (d_key in names(day_groups)) {
    d_idx <- as.integer(d_key)
    g_arr <- day_groups[[d_key]]
    g_len <- length(g_arr)
    s_arr <- ev_sec[g_arr]

    es0 <- d_idx + est_start
    es1 <- d_idx + est_end
    ev0 <- d_idx + ev_start
    ev1 <- d_idx + ev_end

    in_bounds <- (es0 >= 1L) && (es1 <= n_days) && (ev0 >= 1L) && (ev1 <= n_days)
    group_complete <- FALSE
    if (in_bounds) {
      est_rng <- es0:es1
      ev_rng  <- ev0:ev1
      est_fac_ok <- all(day_valid[est_rng])
      ev_fac_ok  <- all(day_valid[ev_rng])
      if (est_fac_ok && ev_fac_ok) {
        r_est_g <- returns[s_arr, est_rng, drop = FALSE]
        r_ev_g  <- returns[s_arr, ev_rng, drop = FALSE]
        y_est_g <- r_est_g - rep(rf[est_rng], each = g_len)
        group_complete <- (sum(!is.finite(y_est_g)) == 0L) && (sum(!is.finite(r_ev_g)) == 0L)
      }
    }

    if (group_complete) {
      x_est <- x_full[est_rng, , drop = FALSE]
      x_ev  <- x_full[ev_rng, , drop = FALSE]
      rf_ev <- rf[ev_rng]

      # Householder QR with column pivoting (LAPACK dgeqp3)
      qr_est <- qr(x_est, LAPACK = TRUE)
      piv    <- qr_est$pivot
      ipiv   <- order(piv)
      q_mat  <- qr.Q(qr_est)
      r_mat  <- qr.R(qr_est)

      r_diag <- abs(diag(r_mat))
      tol <- max(l1_nom, k) * rank_tol_scale
      if (r_diag[1L] == 0.0 || r_diag[k] <= tol * r_diag[1L]) {
        stop(sprintf("Rank-deficient estimation design matrix for event day index %d", d_idx))
      }

      b_piv <- backsolve(r_mat, crossprod(q_mat, t(y_est_g))) # (K x G)
      b_g   <- t(b_piv[ipiv, , drop = FALSE])                 # (G x K)

      fit_est_g <- tcrossprod(b_g, x_est)
      resid_g   <- y_est_g - fit_est_g
      sse_g     <- rowSums(resid_g * resid_g)
      dof_val   <- l1_nom - k
      sig2_g    <- sse_g / as.double(dof_val)
      sig_g     <- sqrt(sig2_g)

      y_mean_g <- rowMeans(y_est_g)
      y_cent_g <- y_est_g - y_mean_g
      sst_g    <- rowSums(y_cent_g * y_cent_g)
      r2_g     <- ifelse(sst_g > 0.0, 1.0 - sse_g / sst_g, 0.0)
      adj_r2_g <- ifelse(
        sst_g > 0.0,
        1.0 - (1.0 - r2_g) * as.double(l1_nom - 1L) / as.double(dof_val),
        0.0
      )

      # (X'X)^-1 = P R^-1 R^-T P^T (avoids squaring condition number)
      r_inv <- backsolve(r_mat, eye_k)
      xtx_inv_piv <- tcrossprod(r_inv)
      xtx_inv <- xtx_inv_piv[ipiv, ipiv, drop = FALSE]
      diag_xtx_inv <- pmax(diag(xtx_inv), 0.0)

      # Event-window AR, exact forecast-error scaling C_tau & C_CAR, SAR, CAR, SCAR
      fit_ex_ev <- tcrossprod(b_g, x_ev)
      rf_ev_rep <- rep(rf_ev, each = g_len)
      exp_ev    <- rf_ev_rep + fit_ex_ev
      ar_g      <- (r_ev_g - rf_ev_rep) - fit_ex_ev

      z_tau <- forwardsolve(t(r_mat), t(x_ev)[piv, , drop = FALSE]) # (K x L2)
      c_tau <- 1.0 + colSums(z_tau * z_tau)
      sar_g <- ar_g / (sig_g %o% sqrt(c_tau))

      car_g    <- rowSums(ar_g)
      x_sum    <- colSums(x_ev)
      u_car    <- forwardsolve(t(r_mat), x_sum[piv])
      c_car    <- as.double(l2_nom) + sum(u_car * u_car)
      car_se_g <- sig_g * sqrt(c_car)
      scar_g   <- car_g / car_se_g

      betas[g_arr, ]        <- b_g
      beta_ses[g_arr, ]     <- sig_g %o% sqrt(diag_xtx_inv)
      n_ests[g_arr]         <- l1_nom
      dofs[g_arr]           <- dof_val
      sse_arr[g_arr]        <- sse_g
      sigma_sq_arr[g_arr]   <- sig2_g
      sigma_arr[g_arr]      <- sig_g
      r2_arr[g_arr]         <- r2_g
      adj_r2_arr[g_arr]     <- adj_r2_g
      est_resid_mat[g_arr, ] <- resid_g

      ar_mat[g_arr, ]       <- ar_g
      sar_mat[g_arr, ]      <- sar_g
      realized_mat[g_arr, ] <- r_ev_g
      expected_mat[g_arr, ] <- exp_ev
      car_arr[g_arr]        <- car_g
      car_vf_arr[g_arr]     <- c_car
      car_se_arr[g_arr]     <- car_se_g
      scar_arr[g_arr]       <- scar_g

      days_vec <- est_rng
      for (pos in seq_len(g_len)) {
        ev_i <- g_arr[pos]
        residuals_list[[ev_i]] <- resid_g[pos, ]
        est_days_list[[ev_i]]  <- days_vec
      }
    } else {
      all_balanced <- FALSE
      for (ev_i in g_arr) {
        s_i <- ev_sec[ev_i]
        c0 <- max(1L, es0)
        c1 <- min(n_days, es1)
        e_cand <- if (c0 <= c1) c0:c1 else integer(0L)
        r_e <- returns[s_i, e_cand]
        ok_e <- day_valid[e_cand] & is.finite(r_e)
        e_days <- e_cand[ok_e]
        m_i <- length(e_days)
        dof_i <- m_i - k
        if (dof_i <= 2L) {
          stop(sprintf("Insufficient estimation DOF (%d) for event index %d", dof_i, ev_i))
        }

        y_e <- r_e[ok_e] - rf[e_days]
        x_e <- x_full[e_days, , drop = FALSE]
        qr_i <- qr(x_e, LAPACK = TRUE)
        piv_i <- qr_i$pivot
        ipiv_i <- order(piv_i)
        q_i <- qr.Q(qr_i)
        rm_i <- qr.R(qr_i)
        rd_i <- abs(diag(rm_i))
        if (rd_i[1L] == 0.0 || rd_i[k] <= max(m_i, k) * rank_tol_scale * rd_i[1L]) {
          stop(sprintf("Rank-deficient design matrix for event index %d", ev_i))
        }
        b_piv_i <- backsolve(rm_i, crossprod(q_i, y_e))
        b_i <- as.numeric(b_piv_i[ipiv_i])
        res_i <- as.numeric(y_e - x_e %*% b_i)
        sse_i <- sum(res_i * res_i)
        sig2_i <- sse_i / as.double(dof_i)
        sig_i <- sqrt(sig2_i)
        sst_i <- sum((y_e - mean(y_e))^2)
        r2_i <- if (sst_i > 0.0) 1.0 - sse_i / sst_i else 0.0
        adj_r2_i <- if (sst_i > 0.0) 1.0 - (1.0 - r2_i) * as.double(m_i - 1L) / as.double(dof_i) else 0.0

        r_inv_i <- backsolve(rm_i, eye_k)
        xtx_inv_i <- tcrossprod(r_inv_i)[ipiv_i, ipiv_i, drop = FALSE]

        w0 <- max(1L, ev0)
        w1 <- min(n_days, ev1)
        w_cand <- if (w0 <= w1) w0:w1 else integer(0L)
        r_w_all <- returns[s_i, w_cand]
        ok_w <- day_valid[w_cand] & is.finite(r_w_all)
        w_days <- w_cand[ok_w]
        if (length(w_days) == 0L) {
          stop(sprintf("Empty event window for event index %d", ev_i))
        }
        r_w <- r_w_all[ok_w]
        x_w <- x_full[w_days, , drop = FALSE]
        rf_w <- rf[w_days]
        fit_w <- as.numeric(x_w %*% b_i)
        ar_w <- (r_w - rf_w) - fit_w
        z_w <- forwardsolve(t(rm_i), t(x_w)[piv_i, , drop = FALSE])
        c_w <- 1.0 + colSums(z_w * z_w)
        sar_w <- ar_w / (sig_i * sqrt(c_w))

        x_sum_w <- colSums(x_w)
        u_w <- forwardsolve(t(rm_i), x_sum_w[piv_i])
        c_car_i <- as.double(length(w_days)) + sum(u_w * u_w)
        car_i <- sum(ar_w)
        car_se_i <- sig_i * sqrt(c_car_i)

        betas[ev_i, ]      <- b_i
        beta_ses[ev_i, ]   <- sig_i * sqrt(pmax(diag(xtx_inv_i), 0.0))
        n_ests[ev_i]       <- m_i
        dofs[ev_i]         <- dof_i
        sse_arr[ev_i]      <- sse_i
        sigma_sq_arr[ev_i] <- sig2_i
        sigma_arr[ev_i]    <- sig_i
        r2_arr[ev_i]       <- r2_i
        adj_r2_arr[ev_i]   <- adj_r2_i

        taus <- (w_days - d_idx) - ev_start + 1L
        ar_mat[ev_i, taus]       <- ar_w
        sar_mat[ev_i, taus]      <- sar_w
        realized_mat[ev_i, taus] <- r_w
        expected_mat[ev_i, taus] <- rf_w + fit_w
        car_arr[ev_i]            <- car_i
        car_vf_arr[ev_i]         <- c_car_i
        car_se_arr[ev_i]         <- car_se_i
        scar_arr[ev_i]           <- car_i / car_se_i
        residuals_list[[ev_i]]   <- res_i
        est_days_list[[ev_i]]    <- e_days
      }
    }
  }

  # Cross-sectional aggregates (AAR, CAAR)
  aar <- colMeans(ar_mat, na.rm = TRUE)
  cum_aar <- cumsum(aar)
  cs_std_daily <- apply(ar_mat, 2L, stats::sd, na.rm = TRUE)
  mean_sar_daily <- colMeans(sar_mat, na.rm = TRUE)

  caar <- mean(car_arr)
  sum_of_aar <- sum(aar)
  car_std_dev <- stats::sd(car_arr)

  # 1. Cross-Sectional t
  cs_t <- caar / (car_std_dev / sqrt(as.double(n_events)))
  cs_p <- 2.0 * stats::pt(abs(cs_t), df = n_events - 1L, lower.tail = FALSE)

  # 2. Brown-Warner (1980, 1985) CDA t
  if (all_balanced) {
    aar_est_ts <- colMeans(est_resid_mat)
    l1_star <- l1_nom
  } else {
    est_sum <- numeric(l1_nom)
    est_cnt <- integer(l1_nom)
    for (ev_i in seq_len(n_events)) {
      rel <- (est_days_list[[ev_i]] - ev_day[ev_i]) - est_start + 1L
      est_sum[rel] <- est_sum[rel] + residuals_list[[ev_i]]
      est_cnt[rel] <- est_cnt[rel] + 1L
    }
    nz <- est_cnt > 0L
    aar_est_ts <- est_sum[nz] / as.double(est_cnt[nz])
    l1_star <- sum(nz)
  }
  s_cda <- stats::sd(aar_est_ts)
  cda_t <- caar / (sqrt(as.double(l2_nom)) * s_cda)
  cda_p <- 2.0 * stats::pt(abs(cda_t), df = l1_star - 1L, lower.tail = FALSE)

  # 3. Patell (1976) Z (SumVariance convention)
  patell_var_terms <- as.double(dofs) / as.double(dofs - 2L)
  patell_z <- sum(scar_arr) / sqrt(sum(patell_var_terms))
  patell_p <- 2.0 * stats::pnorm(abs(patell_z), lower.tail = FALSE)

  # 4. Boehmer-Musumeci-Poulsen (1991, BMP) t
  scar_std <- stats::sd(scar_arr)
  bmp_t <- sqrt(as.double(n_events)) * mean(scar_arr) / scar_std
  bmp_p <- 2.0 * stats::pt(abs(bmp_t), df = n_events - 1L, lower.tail = FALSE)

  # 5. Kolari-Pynnonen (2010, RFS) exact residual correlation adjustment
  kp_info <- kp_mean_corr_cohort_sum(residuals_list, est_days_list)
  r_bar <- kp_info$mean_corr
  n_cohorts <- kp_info$n_cohorts
  overlapping_pairs <- kp_info$overlapping_pairs

  dense_diff <- NULL
  if (verify_dense_kp) {
    r_bar_dense <- kp_mean_corr_dense(residuals_list, est_days_list)
    dense_diff <- abs(r_bar - r_bar_dense)
  }

  patell_vif <- 1.0 + as.double(n_events - 1L) * r_bar
  if (!is.finite(patell_vif) || patell_vif <= 0.0 || (1.0 - r_bar) <= 0.0) {
    stop("Invalid Kolari-Pynnonen variance inflation factor")
  }
  bmp_adj <- sqrt((1.0 - r_bar) / patell_vif)
  kp_patell_z <- patell_z / sqrt(patell_vif)
  kp_patell_p <- 2.0 * stats::pnorm(abs(kp_patell_z), lower.tail = FALSE)
  kp_bmp_t <- bmp_t * bmp_adj
  kp_bmp_p <- 2.0 * stats::pt(abs(kp_bmp_t), df = n_events - 1L, lower.tail = FALSE)

  # 6. Corrado (1989) / Corrado-Zivney (1992) non-parametric rank test
  if (all_balanced) {
    t_tot <- l1_nom + l2_nom
    # Store transposed (t_tot x n_events) so each column is contiguous in memory
    combined_t <- rbind(t(est_resid_mat), t(ar_mat))
    ranks_t <- matrix(0.0, nrow = t_tot, ncol = n_events)
    for (ev_i in seq_len(n_events)) {
      ranks_t[, ev_i] <- rank(combined_t[, ev_i], ties.method = "average")
    }
    u_cent_t <- ranks_t / as.double(t_tot + 1L) - 0.5
    u_tilde <- rowSums(u_cent_t) / sqrt(as.double(n_events))
    t_rel <- t_tot
    s_u <- sqrt(mean(u_tilde * u_tilde))
    u_ev <- u_tilde[(l1_nom + 1L):t_tot]
    corrado_daily <- u_ev / s_u
    corrado_z <- sum(u_ev) / (sqrt(as.double(l2_nom)) * s_u)
  } else {
    min_rel <- min(est_start, ev_start)
    max_rel <- max(est_end, ev_end)
    span <- max_rel - min_rel + 1L
    u_sums <- numeric(span)
    u_cnts <- integer(span)
    for (ev_i in seq_len(n_events)) {
      res_i <- residuals_list[[ev_i]]
      e_rel <- (est_days_list[[ev_i]] - ev_day[ev_i]) - min_rel + 1L
      fin_w <- which(is.finite(ar_mat[ev_i, ]))
      w_rel <- (fin_w - 1L + ev_start) - min_rel + 1L
      pool <- c(res_i, ar_mat[ev_i, fin_w])
      slots <- c(e_rel, w_rel)
      rk <- rank(pool, ties.method = "average")
      u_c <- rk / as.double(length(pool) + 1L) - 0.5
      u_sums[slots] <- u_sums[slots] + u_c
      u_cnts[slots] <- u_cnts[slots] + 1L
    }
    nz <- u_cnts > 0L
    u_tilde_full <- numeric(span)
    u_tilde_full[nz] <- u_sums[nz] / sqrt(as.double(u_cnts[nz]))
    t_rel <- sum(nz)
    s_u <- sqrt(sum(u_tilde_full[nz]^2) / as.double(t_rel))
    ev_slots <- (ev_start:ev_end) - min_rel + 1L
    corrado_daily <- u_tilde_full[ev_slots] / s_u
    l2_star <- sum(u_cnts[ev_slots] > 0L)
    corrado_z <- sum(u_tilde_full[ev_slots]) / (sqrt(as.double(l2_star)) * s_u)
  }
  corrado_p <- 2.0 * stats::pnorm(abs(corrado_z), lower.tail = FALSE)

  # 7. Cowan (1992) Generalized Sign Test
  p_hat_i <- if (all_balanced) {
    rowMeans(est_resid_mat > 0.0)
  } else {
    vapply(residuals_list, function(r) mean(r > 0.0), numeric(1L))
  }
  p_hat <- mean(p_hat_i)
  w_pos <- as.integer(sum(car_arr > 0.0))
  cowan_z <- (as.double(w_pos) - as.double(n_events) * p_hat) /
    sqrt(as.double(n_events) * p_hat * (1.0 - p_hat))
  cowan_p <- 2.0 * stats::pnorm(abs(cowan_z), lower.tail = FALSE)
  cowan_binom_p <- stats::binom.test(w_pos, n_events, p = p_hat)$p.value

  # Daily parametric + non-parametric stats
  daily_out <- vector("list", l2_nom)
  for (d_off in seq_len(l2_nom)) {
    tau <- ev_start + d_off - 1L
    fin_idx <- which(is.finite(ar_mat[, d_off]))
    nt <- length(fin_idx)
    sar_d <- sar_mat[fin_idx, d_off]
    d_pat_var <- as.double(dofs[fin_idx]) / as.double(dofs[fin_idx] - 2L)
    d_pat_z <- sum(sar_d) / sqrt(sum(d_pat_var))
    d_bmp_t <- sqrt(as.double(nt)) * mean(sar_d) / stats::sd(sar_d)
    if (nt == n_events) {
      d_kp_pat_z <- d_pat_z / sqrt(patell_vif)
      d_kp_bmp_t <- d_bmp_t * bmp_adj
    } else {
      sub_kp <- kp_mean_corr_cohort_sum(residuals_list[fin_idx], est_days_list[fin_idx])
      sub_vif <- 1.0 + as.double(nt - 1L) * sub_kp$mean_corr
      sub_adj <- sqrt((1.0 - sub_kp$mean_corr) / sub_vif)
      d_kp_pat_z <- d_pat_z / sqrt(sub_vif)
      d_kp_bmp_t <- d_bmp_t * sub_adj
    }
    wt <- sum(ar_mat[fin_idx, d_off] > 0.0)
    pt <- mean(p_hat_i[fin_idx])
    d_gsign_z <- (as.double(wt) - as.double(nt) * pt) /
      sqrt(as.double(nt) * pt * (1.0 - pt))
    daily_out[[d_off]] <- list(
      tau                 = tau,
      n_events            = nt,
      aar                 = aar[d_off],
      cumulative_aar      = cum_aar[d_off],
      cross_sectional_std = cs_std_daily[d_off],
      mean_sar            = mean_sar_daily[d_off],
      patell_z            = d_pat_z,
      bmp_t               = d_bmp_t,
      kp_patell_z         = d_kp_pat_z,
      kp_bmp_t            = d_kp_bmp_t,
      corrado_rank_z      = corrado_daily[d_off],
      cowan_gsign_z       = d_gsign_z
    )
  }

  # 8. BHAR & Lyon-Barber-Tsai (1999) skewness-adjusted t-statistic
  if (all_balanced) {
    firm_gross  <- compound_gross_returns(realized_mat)
    bench_gross <- compound_gross_returns(expected_mat)
    bhar_arr    <- firm_gross - bench_gross
  } else {
    bhar_arr <- numeric(n_events)
    for (ev_i in seq_len(n_events)) {
      fin <- which(is.finite(realized_mat[ev_i, ]))
      fg <- compound_gross_returns(realized_mat[ev_i, fin, drop = FALSE])[1L]
      bg <- compound_gross_returns(expected_mat[ev_i, fin, drop = FALSE])[1L]
      bhar_arr[ev_i] <- fg - bg
    }
  }

  mean_bhar   <- mean(bhar_arr)
  median_bhar <- stats::median(bhar_arr)
  std_bhar    <- stats::sd(bhar_arr)
  m3_bhar     <- sum((bhar_arr - mean_bhar)^3)
  skew_lbt    <- m3_bhar / (as.double(n_events) * (std_bhar^3))
  s_bhar      <- mean_bhar / std_bhar
  bhar_t_unadj <- sqrt(as.double(n_events)) * s_bhar
  bhar_t_sa <- sqrt(as.double(n_events)) * (
    s_bhar + (1.0 / 3.0) * skew_lbt * s_bhar * s_bhar + skew_lbt / (6.0 * as.double(n_events))
  )
  bhar_p_param <- 2.0 * stats::pt(abs(bhar_t_sa), df = n_events - 1L, lower.tail = FALSE)

  bhar_p_boot <- NULL
  if (bhar_bootstrap_reps > 0L) {
    set.seed(bhar_seed)
    centered <- bhar_arr - mean_bhar
    n_b <- max(2L, min(n_events, as.integer(floor(n_events * 0.25))))
    abs_t_obs <- abs(bhar_t_sa)
    exceed <- 0L
    chunk <- 100L
    done <- 0L
    sqrt_nb <- sqrt(as.double(n_b))
    while (done < bhar_bootstrap_reps) {
      reps <- min(chunk, bhar_bootstrap_reps - done)
      idx <- sample.int(n_events, size = reps * n_b, replace = TRUE)
      samp <- matrix(centered[idx], nrow = reps, ncol = n_b)
      bm <- rowMeans(samp)
      diff_m <- samp - bm
      bs <- sqrt(rowSums(diff_m * diff_m) / as.double(n_b - 1L))
      pos <- which(bs > 0.0 & is.finite(bs))
      tb <- numeric(reps)
      if (length(pos) > 0L) {
        bs_p <- bs[pos]
        bm_p <- bm[pos]
        diff_p <- diff_m[pos, , drop = FALSE]
        bg <- rowSums(diff_p * diff_p * diff_p) / (as.double(n_b) * bs_p * bs_p * bs_p)
        bs_ratio <- bm_p / bs_p
        tb[pos] <- sqrt_nb * (
          bs_ratio + (1.0 / 3.0) * bg * bs_ratio * bs_ratio + bg / (6.0 * as.double(n_b))
        )
      }
      exceed <- exceed + sum(abs(tb) >= abs_t_obs)
      done <- done + reps
    }
    bhar_p_boot <- as.double(1L + exceed) / as.double(bhar_bootstrap_reps + 1L)
  }

  # 9. Optional Calendar-Time Portfolio Alpha (EW, OLS, Newey-West HAC)
  ct_res <- if (with_calendar_time) {
    run_calendar_time_alpha_r(panel, x_full, rf, ev_start, ev_end)
  } else {
    NULL
  }

  compute_ms <- (proc.time()[["elapsed"]] - t_start) * 1000.0

  events_out <- NULL
  if (include_events) {
    events_out <- vector("list", n_events)
    for (ev_i in seq_len(n_events)) {
      events_out[[ev_i]] <- list(
        event_id            = panel$event_ids[ev_i],
        n_est               = n_ests[ev_i],
        dof                 = dofs[ev_i],
        betas               = unname(betas[ev_i, ]),
        beta_std_errors     = unname(beta_ses[ev_i, ]),
        sigma               = sigma_arr[ev_i],
        sigma_sq            = sigma_sq_arr[ev_i],
        sse                 = sse_arr[ev_i],
        r_squared           = r2_arr[ev_i],
        adj_r_squared       = adj_r2_arr[ev_i],
        car                 = car_arr[ev_i],
        car_variance_factor = car_vf_arr[ev_i],
        car_std_error       = car_se_arr[ev_i],
        scar                = scar_arr[ev_i],
        bhar                = bhar_arr[ev_i]
      )
    }
  }

  list(
    model                              = "ff5",
    n_included                         = n_events,
    n_days                             = n_days,
    n_securities                       = panel$n_sec,
    compute_ms                         = compute_ms,
    caar                               = caar,
    sum_of_aar                         = sum_of_aar,
    car_std_dev                        = car_std_dev,
    cross_sectional_t                  = cs_t,
    cross_sectional_p                  = cs_p,
    cda_t                              = cda_t,
    cda_p                              = cda_p,
    patell_z                           = patell_z,
    patell_p                           = patell_p,
    bmp_t                              = bmp_t,
    bmp_p                              = bmp_p,
    kp_patell_z                        = kp_patell_z,
    kp_patell_p                        = kp_patell_p,
    kp_bmp_t                           = kp_bmp_t,
    kp_bmp_p                           = kp_bmp_p,
    kp_mean_correlation                = r_bar,
    kp_patell_vif                      = patell_vif,
    kp_bmp_adjustment_factor           = bmp_adj,
    kp_n_cohorts                       = n_cohorts,
    kp_overlapping_pairs               = overlapping_pairs,
    kp_dense_vs_cohort_diff            = dense_diff,
    corrado_rank_z                     = corrado_z,
    corrado_rank_p                     = corrado_p,
    corrado_rank_std_dev               = s_u,
    corrado_combined_days              = t_rel,
    cowan_gsign_z                      = cowan_z,
    cowan_gsign_p                      = cowan_p,
    cowan_positive_count               = w_pos,
    cowan_estimation_positive_fraction = p_hat,
    cowan_exact_binomial_p             = cowan_binom_p,
    bhar = list(
      n_events            = n_events,
      mean_bhar           = mean_bhar,
      median_bhar         = median_bhar,
      std_bhar            = std_bhar,
      skewness            = skew_lbt,
      t_unadjusted        = bhar_t_unadj,
      t_skewness_adjusted = bhar_t_sa,
      p_value_parametric  = bhar_p_param,
      p_value_bootstrap   = bhar_p_boot
    ),
    mean_bhar     = mean_bhar,
    bhar_t_sa     = bhar_t_sa,
    daily         = daily_out,
    calendar_time = ct_res,
    events        = events_out
  )
}

# --- Pure base R JSON serializer (zero external dependencies) ---

json_escape <- function(s) {
  s <- as.character(s)[1L]
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_num <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x) || !is.finite(x)) return("null")
  val <- as.double(x)
  if (val == 0.0) return("0")
  sprintf("%.17g", val)
}

json_int <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x) || !is.finite(x)) return("null")
  sprintf("%.0f", round(as.double(x)))
}

json_num_vec <- function(x) {
  if (is.null(x)) return("null")
  paste0("[", paste(vapply(x, json_num, character(1L), USE.NAMES = FALSE), collapse = ", "), "]")
}

json_bhar <- function(b) {
  paste0(
    "{",
    "\"n_events\": ", json_int(b$n_events), ", ",
    "\"mean_bhar\": ", json_num(b$mean_bhar), ", ",
    "\"median_bhar\": ", json_num(b$median_bhar), ", ",
    "\"std_bhar\": ", json_num(b$std_bhar), ", ",
    "\"skewness\": ", json_num(b$skewness), ", ",
    "\"t_unadjusted\": ", json_num(b$t_unadjusted), ", ",
    "\"t_skewness_adjusted\": ", json_num(b$t_skewness_adjusted), ", ",
    "\"p_value_parametric\": ", json_num(b$p_value_parametric), ", ",
    "\"p_value_bootstrap\": ", json_num(b$p_value_bootstrap),
    "}"
  )
}

json_daily_item <- function(d) {
  paste0(
    "{",
    "\"tau\": ", json_int(d$tau), ", ",
    "\"n_events\": ", json_int(d$n_events), ", ",
    "\"aar\": ", json_num(d$aar), ", ",
    "\"cumulative_aar\": ", json_num(d$cumulative_aar), ", ",
    "\"cross_sectional_std\": ", json_num(d$cross_sectional_std), ", ",
    "\"mean_sar\": ", json_num(d$mean_sar), ", ",
    "\"patell_z\": ", json_num(d$patell_z), ", ",
    "\"bmp_t\": ", json_num(d$bmp_t), ", ",
    "\"kp_patell_z\": ", json_num(d$kp_patell_z), ", ",
    "\"kp_bmp_t\": ", json_num(d$kp_bmp_t), ", ",
    "\"corrado_rank_z\": ", json_num(d$corrado_rank_z), ", ",
    "\"cowan_gsign_z\": ", json_num(d$cowan_gsign_z),
    "}"
  )
}

json_calendar_time <- function(ct) {
  if (is.null(ct)) return("null")
  paste0(
    "{",
    "\"alpha\": ", json_num(ct$alpha), ", ",
    "\"alpha_se\": ", json_num(ct$alpha_se), ", ",
    "\"alpha_t\": ", json_num(ct$alpha_t), ", ",
    "\"p_value\": ", json_num(ct$p_value), ", ",
    "\"r_squared\": ", json_num(ct$r_squared), ", ",
    "\"adj_r_squared\": ", json_num(ct$adj_r_squared), ", ",
    "\"n_periods\": ", json_int(ct$n_periods), ", ",
    "\"dof\": ", json_int(ct$dof), ", ",
    "\"newey_west_lag\": ", json_int(ct$newey_west_lag), ", ",
    "\"coefficients\": ", json_num_vec(ct$coefficients), ", ",
    "\"std_errors\": ", json_num_vec(ct$std_errors), ", ",
    "\"t_stats\": ", json_num_vec(ct$t_stats),
    "}"
  )
}

json_event_item <- function(e) {
  paste0(
    "{",
    "\"event_id\": ", json_escape(e$event_id), ", ",
    "\"n_est\": ", json_int(e$n_est), ", ",
    "\"dof\": ", json_int(e$dof), ", ",
    "\"betas\": ", json_num_vec(e$betas), ", ",
    "\"beta_std_errors\": ", json_num_vec(e$beta_std_errors), ", ",
    "\"sigma\": ", json_num(e$sigma), ", ",
    "\"sigma_sq\": ", json_num(e$sigma_sq), ", ",
    "\"sse\": ", json_num(e$sse), ", ",
    "\"r_squared\": ", json_num(e$r_squared), ", ",
    "\"adj_r_squared\": ", json_num(e$adj_r_squared), ", ",
    "\"car\": ", json_num(e$car), ", ",
    "\"car_variance_factor\": ", json_num(e$car_variance_factor), ", ",
    "\"car_std_error\": ", json_num(e$car_std_error), ", ",
    "\"scar\": ", json_num(e$scar), ", ",
    "\"bhar\": ", json_num(e$bhar),
    "}"
  )
}

json_study_metrics <- function(res, include_events = TRUE) {
  daily_json <- paste0(
    "[",
    paste(vapply(res$daily, json_daily_item, character(1L), USE.NAMES = FALSE), collapse = ", "),
    "]"
  )
  parts <- c(
    paste0("\"model\": ", json_escape(res$model)),
    paste0("\"n_included\": ", json_int(res$n_included)),
    paste0("\"n_days\": ", json_int(res$n_days)),
    paste0("\"n_securities\": ", json_int(res$n_securities)),
    paste0("\"compute_ms\": ", json_num(res$compute_ms)),
    paste0("\"load_ms\": ", json_num(res$load_ms)),
    paste0("\"elapsed_ms\": ", json_num(res$elapsed_ms)),
    paste0("\"caar\": ", json_num(res$caar)),
    paste0("\"sum_of_aar\": ", json_num(res$sum_of_aar)),
    paste0("\"car_std_dev\": ", json_num(res$car_std_dev)),
    paste0("\"cross_sectional_t\": ", json_num(res$cross_sectional_t)),
    paste0("\"cross_sectional_p\": ", json_num(res$cross_sectional_p)),
    paste0("\"cda_t\": ", json_num(res$cda_t)),
    paste0("\"cda_p\": ", json_num(res$cda_p)),
    paste0("\"patell_z\": ", json_num(res$patell_z)),
    paste0("\"patell_p\": ", json_num(res$patell_p)),
    paste0("\"bmp_t\": ", json_num(res$bmp_t)),
    paste0("\"bmp_p\": ", json_num(res$bmp_p)),
    paste0("\"kp_patell_z\": ", json_num(res$kp_patell_z)),
    paste0("\"kp_patell_p\": ", json_num(res$kp_patell_p)),
    paste0("\"kp_bmp_t\": ", json_num(res$kp_bmp_t)),
    paste0("\"kp_bmp_p\": ", json_num(res$kp_bmp_p)),
    paste0("\"kp_mean_correlation\": ", json_num(res$kp_mean_correlation)),
    paste0("\"kp_patell_vif\": ", json_num(res$kp_patell_vif)),
    paste0("\"kp_bmp_adjustment_factor\": ", json_num(res$kp_bmp_adjustment_factor)),
    paste0("\"kp_n_cohorts\": ", json_int(res$kp_n_cohorts)),
    paste0("\"kp_overlapping_pairs\": ", json_int(res$kp_overlapping_pairs)),
    paste0("\"kp_dense_vs_cohort_diff\": ", json_num(res$kp_dense_vs_cohort_diff)),
    paste0("\"corrado_rank_z\": ", json_num(res$corrado_rank_z)),
    paste0("\"corrado_rank_p\": ", json_num(res$corrado_rank_p)),
    paste0("\"corrado_rank_std_dev\": ", json_num(res$corrado_rank_std_dev)),
    paste0("\"corrado_combined_days\": ", json_int(res$corrado_combined_days)),
    paste0("\"cowan_gsign_z\": ", json_num(res$cowan_gsign_z)),
    paste0("\"cowan_gsign_p\": ", json_num(res$cowan_gsign_p)),
    paste0("\"cowan_positive_count\": ", json_int(res$cowan_positive_count)),
    paste0("\"cowan_estimation_positive_fraction\": ", json_num(res$cowan_estimation_positive_fraction)),
    paste0("\"cowan_exact_binomial_p\": ", json_num(res$cowan_exact_binomial_p)),
    paste0("\"bhar\": ", json_bhar(res$bhar)),
    paste0("\"mean_bhar\": ", json_num(res$mean_bhar)),
    paste0("\"bhar_t_sa\": ", json_num(res$bhar_t_sa)),
    paste0("\"daily\": ", daily_json),
    paste0("\"calendar_time\": ", json_calendar_time(res$calendar_time))
  )
  if (include_events && !is.null(res$events)) {
    ev_json <- paste0(
      "[",
      paste(vapply(res$events, json_event_item, character(1L), USE.NAMES = FALSE), collapse = ", "),
      "]"
    )
    parts <- c(parts, paste0("\"events\": ", ev_json))
  }
  paste0("{", paste(parts, collapse = ", "), "}")
}

main <- function() {
  args <- parse_args(commandArgs(trailingOnly = TRUE))

  # 1. Parity run (200 events, dense N x N KP check, per-event output, calendar-time alpha)
  p_panel <- load_unified_panel_r(args$parity_csv)
  parity_res <- run_event_study_r(
    p_panel,
    include_events      = TRUE,
    verify_dense_kp     = TRUE,
    with_calendar_time  = TRUE,
    bhar_bootstrap_reps = 500L,
    bhar_seed           = 42L
  )
  parity_res$load_ms <- p_panel$load_ms
  parity_res$elapsed_ms <- p_panel$load_ms + parity_res$compute_ms

  # 2. Scale benchmark (up to 3 timed runs; cap safely under 60s total R runtime)
  s_panel <- load_unified_panel_r(args$scale_csv)
  scale_runs_ms <- numeric(0L)
  scale_res <- NULL
  total_scale_compute_ms <- 0.0
  for (run_idx in seq_len(args$runs)) {
    scale_res <- run_event_study_r(
      s_panel,
      include_events      = FALSE,
      verify_dense_kp     = FALSE,
      with_calendar_time  = FALSE,
      bhar_bootstrap_reps = args$bhar_reps,
      bhar_seed           = 42L
    )
    run_ms <- scale_res$compute_ms
    scale_runs_ms <- c(scale_runs_ms, run_ms)
    total_scale_compute_ms <- total_scale_compute_ms + run_ms
    # If a single run exceeds 15s, keep only 1 run; stop if approaching 60s budget
    if (run_ms > SINGLE_RUN_CAP_MS || total_scale_compute_ms > MAX_TOTAL_SCALE_MS) {
      break
    }
  }
  scale_ms_median <- stats::median(scale_runs_ms)
  scale_res$load_ms <- s_panel$load_ms
  scale_res$elapsed_ms <- s_panel$load_ms + scale_ms_median

  dt_ver <- as.character(utils::packageVersion("data.table"))
  sw_ver <- as.character(utils::packageVersion("sandwich"))

  payload <- paste0(
    "{\n",
    "  \"engine\": \"R\",\n",
    "  \"r_version\": ", json_escape(R.version.string), ",\n",
    "  \"data_table_version\": ", json_escape(dt_ver), ",\n",
    "  \"sandwich_version\": ", json_escape(sw_ver), ",\n",
    "  \"parity_metrics\": ", json_study_metrics(parity_res, include_events = TRUE), ",\n",
    "  \"parity_ms\": ", json_num(parity_res$compute_ms), ",\n",
    "  \"scale_ms_median\": ", json_num(scale_ms_median), ",\n",
    "  \"scale_runs_ms\": ", json_num_vec(scale_runs_ms), ",\n",
    "  \"scale_n\": ", json_int(scale_res$n_included), ",\n",
    "  \"scale_load_ms\": ", json_num(s_panel$load_ms), ",\n",
    "  \"scale_total_ms\": ", json_num(s_panel$load_ms + scale_ms_median), ",\n",
    "  \"scale_metrics\": ", json_study_metrics(scale_res, include_events = FALSE), "\n",
    "}\n"
  )

  out_dir <- dirname(args$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  writeLines(payload, con = args$output, useBytes = TRUE)

  # Compact stdout summary
  cat(paste0(
    "{\n",
    "  \"output\": ", json_escape(args$output), ",\n",
    "  \"r_version\": ", json_escape(R.version.string), ",\n",
    "  \"parity_ms\": ", json_num(parity_res$compute_ms), ",\n",
    "  \"parity_load_ms\": ", json_num(p_panel$load_ms), ",\n",
    "  \"kp_dense_vs_cohort_diff\": ", json_num(parity_res$kp_dense_vs_cohort_diff), ",\n",
    "  \"caar\": ", json_num(parity_res$caar), ",\n",
    "  \"patell_z\": ", json_num(parity_res$patell_z), ",\n",
    "  \"bmp_t\": ", json_num(parity_res$bmp_t), ",\n",
    "  \"kp_patell_z\": ", json_num(parity_res$kp_patell_z), ",\n",
    "  \"kp_bmp_t\": ", json_num(parity_res$kp_bmp_t), ",\n",
    "  \"corrado_rank_z\": ", json_num(parity_res$corrado_rank_z), ",\n",
    "  \"cowan_gsign_z\": ", json_num(parity_res$cowan_gsign_z), ",\n",
    "  \"scale_n\": ", json_int(scale_res$n_included), ",\n",
    "  \"scale_load_ms\": ", json_num(s_panel$load_ms), ",\n",
    "  \"scale_ms_median\": ", json_num(scale_ms_median), ",\n",
    "  \"scale_runs_ms\": ", json_num_vec(scale_runs_ms), "\n",
    "}\n"
  ))
}

main()
