# Zero-dependency R wrapper for the compiled `eventstudy` Rust CLI (`eventstudy-cli`).
#
# Marshals R `data.frame` / `data.table` objects via `data.table::fwrite()` (with
# base `utils::write.csv()` fallback) to the compiled `eventstudy` binary and parses
# JSON output with zero required external JSON packages (uses `jsonlite::fromJSON`
# when available, otherwise an embedded RFC-8259 base-R JSON parser).
#
# Usage:
#   source("wrappers/r/eventstudy.R")
#   res <- eventstudy("benchmarks/data/parity.csv", model = "ff5", calendar_time = TRUE)
#   print(res)
#   head(res$daily)
#   head(res$events)

.es_wrapper_dir <- local({
  d <- NULL
  nframes <- sys.nframe()
  if (nframes > 0L) {
    for (i in rev(seq_len(nframes))) {
      ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
      if (!is.null(ofile) && nzchar(ofile)) {
        d <- dirname(normalizePath(ofile, mustWork = FALSE))
        break
      }
    }
  }
  if (is.null(d)) {
    args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", args, value = TRUE)
    if (length(file_arg) > 0L) {
      d <- dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
    }
  }
  d
})

#' Locate the compiled `eventstudy` Rust CLI binary.
#'
#' Search order:
#'   1. Explicit `bin_path` argument
#'   2. `EVENTSTUDY_BIN` environment variable
#'   3. `CARGO_TARGET_DIR/{release,debug}/{eventstudy,eventstudy-cli}`
#'   4. Repository-relative and working-directory `target/{release,debug}/...`
#'   5. System `PATH`
#'
#' @param bin_path Optional explicit path to the compiled binary.
#' @return Normalized path to the executable binary.
eventstudy_find_bin <- function(bin_path = NULL) {
  is_exec <- function(p) {
    !is.null(p) && nzchar(p) && file.exists(p) && !dir.exists(p) &&
      (.Platform$OS.type == "windows" || file.access(p, mode = 1L) == 0L)
  }

  if (!is.null(bin_path) && nzchar(bin_path)) {
    p <- path.expand(bin_path)
    if (is_exec(p)) return(normalizePath(p, mustWork = TRUE))
    stop(sprintf("Specified eventstudy binary is not executable: %s", bin_path), call. = FALSE)
  }

  env_bin <- Sys.getenv("EVENTSTUDY_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (is_exec(p)) return(normalizePath(p, mustWork = TRUE))
    stop(sprintf("EVENTSTUDY_BIN does not point to an executable binary: %s", env_bin), call. = FALSE)
  }

  suffix <- if (.Platform$OS.type == "windows") ".exe" else ""
  names_vec <- paste0(c("eventstudy", "eventstudy-cli"), suffix)
  profiles <- c("release", "debug")
  candidates <- character(0)

  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    for (prof in profiles) {
      for (nm in names_vec) {
        candidates <- c(candidates, file.path(path.expand(cargo_target), prof, nm))
      }
    }
  }

  roots <- character(0)
  if (!is.null(.es_wrapper_dir) && nzchar(.es_wrapper_dir)) {
    roots <- c(roots, normalizePath(file.path(.es_wrapper_dir, "..", ".."), mustWork = FALSE))
  }
  roots <- unique(c(roots, getwd()))
  for (root in roots) {
    for (prof in profiles) {
      for (nm in names_vec) {
        candidates <- c(candidates, file.path(root, "target", prof, nm))
      }
    }
  }

  for (cand in candidates) {
    if (is_exec(cand)) return(normalizePath(cand, mustWork = TRUE))
  }

  for (nm in c("eventstudy", "eventstudy-cli")) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && is_exec(found)) return(normalizePath(found, mustWork = TRUE))
  }

  stop(
    paste0(
      "Could not locate compiled `eventstudy` binary. Build it with ",
      "`cargo build --release` or set EVENTSTUDY_BIN=/path/to/eventstudy."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure Base-R RFC-8259 JSON Parser (Fallback when jsonlite is absent)
# ---------------------------------------------------------------------------

.es_unescape_json_string <- function(tok) {
  s <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", s, fixed = TRUE)) return(s)

  chars <- strsplit(s, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      nxt <- chars[i + 1L]
      k <- k + 1L
      if (nxt == '"') {
        out[k] <- '"'
        i <- i + 2L
      } else if (nxt == "\\") {
        out[k] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[k] <- "/"
        i <- i + 2L
      } else if (nxt == "b") {
        out[k] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[k] <- "\f"
        i <- i + 2L
      } else if (nxt == "n") {
        out[k] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[k] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[k] <- "\t"
        i <- i + 2L
      } else if (nxt == "u" && (i + 5L) <= n) {
        hex <- paste(chars[(i + 2L):(i + 5L)], collapse = "")
        code <- strtoi(hex, base = 16L)
        out[k] <- if (!is.na(code)) intToUtf8(code) else ""
        i <- i + 6L
      } else {
        out[k] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[k] <- ch
      i <- i + 1L
    }
  }
  paste(out[seq_len(k)], collapse = "")
}

.es_parse_json_base <- function(text) {
  pattern <- paste0(
    '"(?:\\\\.|[^"\\\\])*"|',
    '-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|',
    'true|false|null|[\\{\\}\\[\\]:,]'
  )
  m <- gregexpr(pattern, text, perl = TRUE)
  tokens <- regmatches(text, m)[[1L]]
  if (length(tokens) == 0L) {
    stop("Empty JSON response from eventstudy CLI.", call. = FALSE)
  }

  st <- new.env(parent = emptyenv())
  st$tokens <- tokens
  st$pos <- 1L
  st$n <- length(tokens)

  parse_value <- NULL

  parse_object <- function() {
    st$pos <- st$pos + 1L
    if (st$pos <= st$n && st$tokens[st$pos] == "}") {
      st$pos <- st$pos + 1L
      return(stats::setNames(list(), character(0)))
    }
    keys <- character(0)
    vals <- list()
    idx <- 0L
    repeat {
      if (st$pos > st$n) stop("Unexpected end of JSON object.", call. = FALSE)
      ktok <- st$tokens[st$pos]
      if (substr(ktok, 1L, 1L) != '"') {
        stop(sprintf("Expected JSON object key, got '%s'.", ktok), call. = FALSE)
      }
      key <- .es_unescape_json_string(ktok)
      st$pos <- st$pos + 1L
      if (st$pos > st$n || st$tokens[st$pos] != ":") {
        stop("Expected ':' after JSON object key.", call. = FALSE)
      }
      st$pos <- st$pos + 1L
      idx <- idx + 1L
      keys[idx] <- key
      val <- parse_value()
      vals[idx] <- list(val)

      if (st$pos > st$n) stop("Unterminated JSON object.", call. = FALSE)
      sep <- st$tokens[st$pos]
      if (sep == ",") {
        st$pos <- st$pos + 1L
      } else if (sep == "}") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("Expected ',' or '}' in JSON object, got '%s'.", sep), call. = FALSE)
      }
    }
    names(vals) <- keys
    vals
  }

  parse_array <- function() {
    st$pos <- st$pos + 1L
    if (st$pos <= st$n && st$tokens[st$pos] == "]") {
      st$pos <- st$pos + 1L
      return(list())
    }
    items <- list()
    idx <- 0L
    repeat {
      idx <- idx + 1L
      items[idx] <- list(parse_value())
      if (st$pos > st$n) stop("Unterminated JSON array.", call. = FALSE)
      sep <- st$tokens[st$pos]
      if (sep == ",") {
        st$pos <- st$pos + 1L
      } else if (sep == "]") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("Expected ',' or ']' in JSON array, got '%s'.", sep), call. = FALSE)
      }
    }
    items
  }

  parse_value <- function() {
    if (st$pos > st$n) stop("Unexpected end of JSON input.", call. = FALSE)
    tok <- st$tokens[st$pos]
    ch <- substr(tok, 1L, 1L)
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    st$pos <- st$pos + 1L
    if (ch == '"') return(.es_unescape_json_string(tok))
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    as.numeric(tok)
  }

  parse_value()
}

.es_read_json <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(path, simplifyVector = FALSE))
  }
  raw_txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .es_parse_json_base(raw_txt)
}

# ---------------------------------------------------------------------------
# CSV Marshaling & Tidy Result Builders
# ---------------------------------------------------------------------------

.es_num <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.es_int <- function(x) {
  if (is.null(x)) NA_integer_ else as.integer(x)
}

.es_write_table <- function(x, dest) {
  if (is.character(x) && length(x) == 1L) {
    if (!file.exists(x)) {
      stop(sprintf("Input path does not exist: %s", x), call. = FALSE)
    }
    return(normalizePath(x, mustWork = TRUE))
  }
  if (!is.data.frame(x)) {
    stop("Expected a data.frame, data.table, or single file/directory path.", call. = FALSE)
  }
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(
      x,
      file = dest,
      na = "",
      logical01 = TRUE,
      quote = "auto",
      showProgress = FALSE
    )
  } else {
    utils::write.csv(x, file = dest, row.names = FALSE, na = "")
  }
  dest
}

.es_build_tests_df <- function(tests_obj) {
  keys <- c(
    "cross_sectional_t",
    "cda_t",
    "patell_z",
    "bmp_t",
    "kp_patell_z",
    "kp_bmp_t",
    "corrado_rank_z",
    "cowan_gsign_z"
  )
  n <- length(keys)
  name_v <- character(n)
  stat_v <- numeric(n)
  pval_v <- numeric(n)
  pnorm_v <- numeric(n)
  df_v <- numeric(n)
  nev_v <- integer(n)

  for (i in seq_len(n)) {
    tr <- tests_obj[[keys[i]]]
    name_v[i] <- as.character(tr$name)
    stat_v[i] <- .es_num(tr$statistic)
    pval_v[i] <- .es_num(tr$p_value)
    pnorm_v[i] <- .es_num(tr$p_value_normal)
    df_v[i] <- .es_num(tr$df)
    nev_v[i] <- .es_int(tr$n_events)
  }

  data.frame(
    test = keys,
    name = name_v,
    statistic = stat_v,
    p_value = pval_v,
    p_value_normal = pnorm_v,
    df = df_v,
    n_events = nev_v,
    stringsAsFactors = FALSE
  )
}

.es_build_daily_df <- function(daily_list) {
  n <- length(daily_list)
  if (n == 0L) {
    return(data.frame(
      tau = integer(0),
      n_events = integer(0),
      aar = numeric(0),
      cumulative_aar = numeric(0),
      cross_sectional_std = numeric(0),
      mean_sar = numeric(0),
      patell_z = numeric(0),
      bmp_t = numeric(0),
      kp_patell_z = numeric(0),
      kp_bmp_t = numeric(0),
      corrado_rank_z = numeric(0),
      cowan_gsign_z = numeric(0),
      stringsAsFactors = FALSE
    ))
  }

  pull_num <- function(field) vapply(daily_list, function(r) .es_num(r[[field]]), numeric(1L))
  pull_int <- function(field) vapply(daily_list, function(r) .es_int(r[[field]]), integer(1L))

  data.frame(
    tau = pull_int("tau"),
    n_events = pull_int("n_events"),
    aar = pull_num("aar"),
    cumulative_aar = pull_num("cumulative_aar"),
    cross_sectional_std = pull_num("cross_sectional_std"),
    mean_sar = pull_num("mean_sar"),
    patell_z = pull_num("patell_z"),
    bmp_t = pull_num("bmp_t"),
    kp_patell_z = pull_num("kp_patell_z"),
    kp_bmp_t = pull_num("kp_bmp_t"),
    corrado_rank_z = pull_num("corrado_rank_z"),
    cowan_gsign_z = pull_num("cowan_gsign_z"),
    stringsAsFactors = FALSE
  )
}

.es_build_events_df <- function(events_list) {
  if (is.null(events_list)) return(NULL)
  n <- length(events_list)
  if (n == 0L) return(data.frame(event_id = character(0), stringsAsFactors = FALSE))

  pull_num <- function(field) vapply(events_list, function(r) .es_num(r[[field]]), numeric(1L))
  pull_int <- function(field) vapply(events_list, function(r) .es_int(r[[field]]), integer(1L))
  pull_chr <- function(field) vapply(events_list, function(r) as.character(r[[field]]), character(1L))

  df <- data.frame(
    event_id = pull_chr("event_id"),
    n_est = pull_int("n_est"),
    dof = pull_int("dof"),
    sigma = pull_num("sigma"),
    sigma_sq = pull_num("sigma_sq"),
    sse = pull_num("sse"),
    r_squared = pull_num("r_squared"),
    adj_r_squared = pull_num("adj_r_squared"),
    car = pull_num("car"),
    car_variance_factor = pull_num("car_variance_factor"),
    car_std_error = pull_num("car_std_error"),
    scar = pull_num("scar"),
    bhar = pull_num("bhar"),
    stringsAsFactors = FALSE
  )

  k <- max(vapply(events_list, function(r) length(r$betas), integer(1L)))
  if (k > 0L) {
    for (j in seq_len(k)) {
      df[[paste0("beta_", j - 1L)]] <- vapply(
        events_list,
        function(r) if (length(r$betas) >= j) .es_num(r$betas[[j]]) else NA_real_,
        numeric(1L)
      )
      df[[paste0("se_", j - 1L)]] <- vapply(
        events_list,
        function(r) if (length(r$beta_std_errors) >= j) .es_num(r$beta_std_errors[[j]]) else NA_real_,
        numeric(1L)
      )
    }
  }
  df
}

.es_build_ct_list <- function(ct_obj) {
  if (is.null(ct_obj)) return(NULL)
  coefs <- vapply(ct_obj$coefficients, .es_num, numeric(1L))
  ses <- vapply(ct_obj$std_errors, .es_num, numeric(1L))
  ts <- vapply(ct_obj$t_stats, .es_num, numeric(1L))
  k <- length(coefs)
  term_names <- if (k > 0L) paste0("beta_", seq_len(k) - 1L) else character(0)
  if (k > 0L) term_names[1L] <- "alpha"

  list(
    alpha = .es_num(ct_obj$alpha),
    alpha_se = .es_num(ct_obj$alpha_se),
    alpha_t = .es_num(ct_obj$alpha_t),
    p_value = .es_num(ct_obj$p_value),
    r_squared = .es_num(ct_obj$r_squared),
    adj_r_squared = .es_num(ct_obj$adj_r_squared),
    n_periods = .es_int(ct_obj$n_periods),
    dof = .es_int(ct_obj$dof),
    newey_west_lag = .es_int(ct_obj$newey_west_lag),
    coefficients = data.frame(
      term = term_names,
      estimate = coefs,
      std_error = ses,
      t_stat = ts,
      stringsAsFactors = FALSE
    )
  )
}

.es_assemble_result <- function(payload, keep_calendar_time = TRUE) {
  summary_df <- data.frame(
    model = as.character(payload$model),
    n_requested = .es_int(payload$n_requested),
    n_included = .es_int(payload$n_included),
    n_days = .es_int(payload$n_days),
    n_securities = .es_int(payload$n_securities),
    caar = .es_num(payload$caar),
    sum_of_aar = .es_num(payload$sum_of_aar),
    car_std_dev = .es_num(payload$car_std_dev),
    mean_bhar = .es_num(payload$mean_bhar),
    bhar_t_sa = .es_num(payload$bhar_t_sa),
    kp_mean_correlation = .es_num(payload$kp_mean_correlation),
    kp_patell_vif = .es_num(payload$kp_patell_vif),
    kp_bmp_adjustment_factor = .es_num(payload$kp_bmp_adjustment_factor),
    elapsed_ms = .es_num(payload$elapsed_ms),
    load_ms = .es_num(payload$load_ms),
    compute_ms = .es_num(payload$compute_ms),
    stringsAsFactors = FALSE
  )

  bhar_list <- list(
    n_events = .es_int(payload$bhar$n_events),
    mean_bhar = .es_num(payload$bhar$mean_bhar),
    median_bhar = .es_num(payload$bhar$median_bhar),
    std_bhar = .es_num(payload$bhar$std_bhar),
    skewness = .es_num(payload$bhar$skewness),
    t_unadjusted = .es_num(payload$bhar$t_unadjusted),
    t_skewness_adjusted = .es_num(payload$bhar$t_skewness_adjusted),
    p_value_parametric = .es_num(payload$bhar$p_value_parametric),
    p_value_bootstrap = .es_num(payload$bhar$p_value_bootstrap)
  )

  corr_list <- list(
    n_events = .es_int(payload$correlation_summary$n_events),
    total_pairs = .es_num(payload$correlation_summary$total_pairs),
    overlapping_pairs = .es_num(payload$correlation_summary$overlapping_pairs),
    n_cohorts = .es_int(payload$correlation_summary$n_cohorts),
    mean_correlation = .es_num(payload$correlation_summary$mean_correlation),
    patell_vif = .es_num(payload$correlation_summary$patell_vif),
    bmp_adjustment_factor = .es_num(payload$correlation_summary$bmp_adjustment_factor)
  )

  ct_obj <- if (isTRUE(keep_calendar_time)) payload$calendar_time else NULL

  res <- list(
    summary = summary_df,
    tests = .es_build_tests_df(payload$tests),
    daily = .es_build_daily_df(payload$daily),
    events = .es_build_events_df(payload$events),
    bhar = bhar_list,
    correlation = corr_list,
    calendar_time = .es_build_ct_list(ct_obj),
    diagnostics = list(
      corrado_rank_std_dev = .es_num(payload$tests$corrado_rank_std_dev),
      corrado_combined_days = .es_int(payload$tests$corrado_combined_days),
      cowan_positive_count = .es_int(payload$tests$cowan_positive_count),
      cowan_estimation_positive_fraction = .es_num(
        payload$tests$cowan_estimation_positive_fraction
      ),
      cowan_exact_binomial_p = .es_num(payload$tests$cowan_exact_binomial_p)
    ),
    meta = list(
      model = as.character(payload$model),
      estimation_window = c(
        start = .es_int(payload$estimation_window$start),
        end = .es_int(payload$estimation_window$end),
        min_observations = .es_int(payload$estimation_window$min_observations)
      ),
      event_window = c(
        start = .es_int(payload$event_window$start),
        end = .es_int(payload$event_window$end),
        min_observations = .es_int(payload$event_window$min_observations)
      ),
      threads = .es_int(payload$threads),
      elapsed_ms = .es_num(payload$elapsed_ms),
      load_ms = .es_num(payload$load_ms),
      compute_ms = .es_num(payload$compute_ms)
    ),
    raw = payload
  )
  class(res) <- "eventstudy_result"
  res
}

.es_run_cli <- function(bin, args, out_json = NULL) {
  err_file <- tempfile(pattern = "eventstudy_err_", fileext = ".log")
  on.exit(unlink(err_file), add = TRUE)

  cmd_bin <- if (.Platform$OS.type == "windows") bin else shQuote(bin)
  quoted_args <- vapply(args, shQuote, character(1L), USE.NAMES = FALSE)

  if (!is.null(out_json)) {
    status <- system2(cmd_bin, args = quoted_args, stdout = FALSE, stderr = err_file)
    if (!identical(status, 0L)) {
      err_txt <- if (file.exists(err_file)) {
        paste(readLines(err_file, warn = FALSE), collapse = "\n")
      } else {
        ""
      }
      stop(sprintf("eventstudy CLI failed (exit %s): %s", status, err_txt), call. = FALSE)
    }
    if (!file.exists(out_json)) {
      stop("eventstudy CLI succeeded but did not produce expected JSON output.", call. = FALSE)
    }
    return(.es_read_json(out_json))
  }

  out_lines <- system2(cmd_bin, args = quoted_args, stdout = TRUE, stderr = err_file)
  status <- attr(out_lines, "status")
  if (!is.null(status) && !identical(as.integer(status), 0L)) {
    err_txt <- if (file.exists(err_file)) {
      paste(readLines(err_file, warn = FALSE), collapse = "\n")
    } else {
      paste(out_lines, collapse = "\n")
    }
    stop(sprintf("eventstudy CLI failed (exit %s): %s", status, err_txt), call. = FALSE)
  }
  tmp_json <- tempfile(pattern = "eventstudy_out_", fileext = ".json")
  on.exit(unlink(tmp_json), add = TRUE)
  writeLines(out_lines, tmp_json, useBytes = TRUE)
  .es_read_json(tmp_json)
}

#' Run the compiled Rust event-study engine from R.
#'
#' Provide either a unified panel via `data` (`data.frame`, `data.table`, CSV path,
#' or directory path) OR separate `factors`, `returns`, and `events` tables.
#'
#' @param data Unified panel (`data.frame`/`data.table`) or path to CSV / dataset dir.
#' @param factors,returns,events Separate factor, return, and event tables (or CSV paths).
#' @param model Factor model: `"mm"`, `"mm_excess"`, `"ff3"`, `"carhart4"`, `"ff5"`,
#'   `"ff6"`, `"cmr"`, `"mam"`, or `NULL` (auto-detect).
#' @param est_start,est_end,est_min Estimation window offsets and minimum valid observations.
#' @param ev_start,ev_end Inclusive event window offsets.
#' @param scar `"exact"` (default) or `"sum_of_sar"`.
#' @param patell `"sum_variance"` (default) or `"unit_rescaled"`.
#' @param bmp_dof_rescale Logical; apply Kolari-Pynnonen finite-sample DOF rescaling to BMP.
#' @param kp_overlap `"estimation"` (default) or `"event_window"`.
#' @param bhar_reps Number of BHAR bootstrap replications (`0L` disables).
#' @param bhar_seed Deterministic seed for BHAR subsample bootstrap.
#' @param threads Worker thread count (`NULL` uses hardware parallelism).
#' @param calendar_time Logical; include Calendar-Time Portfolio Alpha (Newey-West HAC).
#' @param include_events Logical; include per-event tidy `data.frame` (`events`).
#' @param bin_path Optional explicit path to the compiled `eventstudy` binary.
#' @return An S3 list of class `"eventstudy_result"` containing tidy data frames
#'   (`summary`, `tests`, `daily`, `events`) and structured summaries (`bhar`,
#'   `correlation`, `calendar_time`, `meta`).
eventstudy <- function(
    data = NULL,
    factors = NULL,
    returns = NULL,
    events = NULL,
    model = NULL,
    est_start = NULL,
    est_end = NULL,
    est_min = NULL,
    ev_start = NULL,
    ev_end = NULL,
    scar = c("exact", "sum_of_sar"),
    patell = c("sum_variance", "unit_rescaled"),
    bmp_dof_rescale = FALSE,
    kp_overlap = c("estimation", "event_window"),
    bhar_reps = 2000L,
    bhar_seed = 20260101,
    threads = NULL,
    calendar_time = FALSE,
    include_events = TRUE,
    bin_path = NULL
) {
  scar <- match.arg(scar)
  patell <- match.arg(patell)
  kp_overlap <- match.arg(kp_overlap)

  has_unified <- !is.null(data)
  has_separate <- !is.null(factors) || !is.null(returns) || !is.null(events)
  if (has_unified == has_separate) {
    stop("Provide either `data` OR all three of `factors`, `returns`, and `events`.", call. = FALSE)
  }
  if (has_separate && (is.null(factors) || is.null(returns) || is.null(events))) {
    stop("Separate-panel mode requires `factors`, `returns`, and `events`.", call. = FALSE)
  }

  bin <- eventstudy_find_bin(bin_path)
  tmp_dir <- tempfile(pattern = "eventstudy_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  if (has_unified) {
    input_path <- .es_write_table(data, file.path(tmp_dir, "panel.csv"))
  } else {
    panel_dir <- file.path(tmp_dir, "panel_dir")
    dir.create(panel_dir, recursive = TRUE, showWarnings = FALSE)
    inputs <- list(factors = factors, returns = returns, events = events)
    for (nm in names(inputs)) {
      target <- file.path(panel_dir, paste0(nm, ".csv"))
      written <- .es_write_table(inputs[[nm]], target)
      if (!identical(normalizePath(written, mustWork = FALSE), normalizePath(target, mustWork = FALSE))) {
        file.copy(written, target, overwrite = TRUE)
      }
    }
    input_path <- panel_dir
  }

  out_json <- file.path(tmp_dir, "result.json")
  subcmd <- if (isTRUE(include_events)) "parity" else "estimate"

  cli_args <- c(
    subcmd,
    "--input", input_path,
    "--output", out_json,
    "--scar", scar,
    "--patell", patell,
    "--kp-overlap", kp_overlap,
    "--bhar-reps", as.character(as.integer(bhar_reps)),
    "--bhar-seed", format(bhar_seed, scientific = FALSE, trim = TRUE)
  )
  if (!is.null(model)) cli_args <- c(cli_args, "--model", as.character(model))
  if (!is.null(est_start)) cli_args <- c(cli_args, "--est-start", as.character(as.integer(est_start)))
  if (!is.null(est_end)) cli_args <- c(cli_args, "--est-end", as.character(as.integer(est_end)))
  if (!is.null(est_min)) cli_args <- c(cli_args, "--est-min", as.character(as.integer(est_min)))
  if (!is.null(ev_start)) cli_args <- c(cli_args, "--ev-start", as.character(as.integer(ev_start)))
  if (!is.null(ev_end)) cli_args <- c(cli_args, "--ev-end", as.character(as.integer(ev_end)))
  if (isTRUE(bmp_dof_rescale)) cli_args <- c(cli_args, "--bmp-dof-rescale")
  if (!is.null(threads)) cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  if (isTRUE(calendar_time) && identical(subcmd, "estimate")) {
    cli_args <- c(cli_args, "--calendar-time")
  }

  payload <- .es_run_cli(bin, cli_args, out_json = out_json)
  .es_assemble_result(payload, keep_calendar_time = isTRUE(calendar_time))
}

#' Run standalone Calendar-Time Portfolio Alpha (Newey-West HAC) from R.
#'
#' @param factors,returns,events Separate factor, return, and event tables (or CSV paths).
#' @param model Factor model name (default `"ff5"`).
#' @param ev_start,ev_end Inclusive holding-window offsets (defaults `-5L`, `5L`).
#' @param bin_path Optional explicit path to the compiled `eventstudy` binary.
#' @return A list with `alpha`, `alpha_se`, `alpha_t`, `p_value`, `r_squared`,
#'   `adj_r_squared`, `n_periods`, `dof`, `newey_west_lag`, and tidy `coefficients` data.frame.
eventstudy_calendar_time <- function(
    factors,
    returns,
    events,
    model = "ff5",
    ev_start = -5L,
    ev_end = 5L,
    bin_path = NULL
) {
  bin <- eventstudy_find_bin(bin_path)
  tmp_dir <- tempfile(pattern = "eventstudy_ct_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  f_path <- .es_write_table(factors, file.path(tmp_dir, "factors.csv"))
  r_path <- .es_write_table(returns, file.path(tmp_dir, "returns.csv"))
  e_path <- .es_write_table(events, file.path(tmp_dir, "events.csv"))
  out_json <- file.path(tmp_dir, "ct.json")

  cli_args <- c(
    "calendar-time",
    "--factors", f_path,
    "--returns", r_path,
    "--events", e_path,
    "--model", as.character(model),
    "--ev-start", as.character(as.integer(ev_start)),
    "--ev-end", as.character(as.integer(ev_end)),
    "--output", out_json,
    "--json"
  )
  payload <- .es_run_cli(bin, cli_args, out_json = out_json)
  .es_build_ct_list(payload)
}

#' Run the built-in deterministic FF5 corporate finance event study demo.
eventstudy_demo <- function(events = 200L, days = 500L, threads = NULL, bin_path = NULL) {
  bin <- eventstudy_find_bin(bin_path)
  cli_args <- c(
    "demo",
    "--events", as.character(as.integer(events)),
    "--days", as.character(as.integer(days)),
    "--json"
  )
  if (!is.null(threads)) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }
  payload <- .es_run_cli(bin, cli_args, out_json = NULL)
  .es_assemble_result(payload, keep_calendar_time = TRUE)
}

print.eventstudy_result <- function(x, ...) {
  s <- x$summary
  m <- x$meta
  cat(sprintf(
    "eventstudy-rs | model=%s | N=%d/%d | est=[%d, %d] | ev=[%d, %d] | elapsed=%.2f ms\n",
    s$model, s$n_included, s$n_requested,
    m$estimation_window[["start"]], m$estimation_window[["end"]],
    m$event_window[["start"]], m$event_window[["end"]],
    s$elapsed_ms
  ))
  cat(strrep("-", 74L), "\n")
  cat(sprintf(
    "CAAR: %+.6f (SD=%.6f) | Mean BHAR: %+.6f (t_sa=%+.4f)\n",
    s$caar, s$car_std_dev, s$mean_bhar, s$bhar_t_sa
  ))
  cat(sprintf(
    "KP r_bar: %+.6f (VIF=%.2f, cohorts=%d)\n",
    s$kp_mean_correlation, s$kp_patell_vif, x$correlation$n_cohorts
  ))
  cat(strrep("-", 74L), "\n")
  print(
    x$tests[, c("test", "statistic", "p_value", "df")],
    row.names = FALSE,
    digits = 5L
  )
  if (!is.null(x$calendar_time)) {
    ct <- x$calendar_time
    cat(strrep("-", 74L), "\n")
    cat(sprintf(
      "Calendar-Time Alpha: %+.6f (NW SE=%.6f, t=%+.4f, p=%.6g, L=%d, T=%d)\n",
      ct$alpha, ct$alpha_se, ct$alpha_t, ct$p_value, ct$newey_west_lag, ct$n_periods
    ))
  }
  invisible(x)
}

# Runnable CLI self-test when invoked directly via `Rscript wrappers/r/eventstudy.R`.
if (sys.nframe() == 0L) {
  root <- if (!is.null(.es_wrapper_dir)) {
    normalizePath(file.path(.es_wrapper_dir, "..", ".."), mustWork = FALSE)
  } else {
    getwd()
  }
  parity_csv <- file.path(root, "benchmarks", "data", "parity.csv")
  if (file.exists(parity_csv)) {
    res <- eventstudy(parity_csv, model = "ff5", bhar_reps = 200L, calendar_time = TRUE)
  } else {
    res <- eventstudy_demo(events = 100L, days = 400L)
  }
  print(res)
}
