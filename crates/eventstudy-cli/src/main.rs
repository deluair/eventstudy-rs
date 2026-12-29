//! Zero-dependency production CLI frontend for `eventstudy-core`.
//!
//! Subcommands:
//! - `estimate --input <csv> [--output <json>] [--threads N]`
//! - `parity --input <csv> [--output <json>] [--threads N]`
//! - `bench --input <csv> [--runs 3] [--threads N] [--output <json>]`
//! - `demo [--threads N] [--events N] [--days T] [--json]`
//! - `run --factors <csv> --returns <csv> --events <csv> [...]`
//! - `calendar-time --factors <csv> --returns <csv> --events <csv> [...]`

#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use eventstudy_core::io::{
    json_escape_string, json_format_f64, load_events_csv, load_factor_panel_csv,
    load_return_panel_csv, load_study_input, LoadedStudyData,
};
use eventstudy_core::{
    run_calendar_time_alpha, CalendarTimeConfig, CalendarTimeResult, EstimationWindow, EventSpec,
    EventStudyEngine, EventStudyReport, EventWindow, EventstudyError, FactorModel, FactorPanel,
    KpOverlapWeighting, PatellScaling, ReturnPanel, ScarMethod, StudyConfig, TestStatistic,
    Xoshiro256PlusPlus,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

enum Command {
    Help,
    Version,
    Estimate(EstimateArgs),
    Parity(ParityArgs),
    Bench(BenchArgs),
    Demo(DemoArgs),
    Run(RunArgs),
    CalendarTime(CalendarTimeArgs),
}

struct CommonStudyFlags {
    model: Option<FactorModel>,
    est_start: Option<isize>,
    est_end: Option<isize>,
    est_min: Option<usize>,
    ev_start: Option<isize>,
    ev_end: Option<isize>,
    scar_method: ScarMethod,
    patell_scaling: PatellScaling,
    bmp_dof_rescale: bool,
    kp_overlap: KpOverlapWeighting,
    bhar_bootstrap_reps: usize,
    bhar_seed: u64,
    num_threads: Option<usize>,
    with_calendar_time: bool,
}

impl Default for CommonStudyFlags {
    fn default() -> Self {
        let d = StudyConfig::default();
        Self {
            model: None,
            est_start: None,
            est_end: None,
            est_min: None,
            ev_start: None,
            ev_end: None,
            scar_method: d.scar_method,
            patell_scaling: d.patell_scaling,
            bmp_dof_rescale: d.bmp_dof_rescale,
            kp_overlap: d.kp_overlap_weighting,
            bhar_bootstrap_reps: d.bhar_bootstrap_reps,
            bhar_seed: d.bhar_seed,
            num_threads: None,
            with_calendar_time: false,
        }
    }
}

struct EstimateArgs {
    input_path: PathBuf,
    output_path: Option<PathBuf>,
    flags: CommonStudyFlags,
}

struct ParityArgs {
    input_path: PathBuf,
    output_path: Option<PathBuf>,
    flags: CommonStudyFlags,
}

struct BenchArgs {
    input_path: PathBuf,
    output_path: Option<PathBuf>,
    runs: usize,
    flags: CommonStudyFlags,
}

struct DemoArgs {
    n_events: usize,
    n_days: usize,
    num_threads: Option<usize>,
    json_output: bool,
}

struct RunArgs {
    factors_path: PathBuf,
    returns_path: PathBuf,
    events_path: PathBuf,
    output_path: Option<PathBuf>,
    config: StudyConfig,
    json_output: bool,
    with_calendar_time: bool,
}

struct CalendarTimeArgs {
    factors_path: PathBuf,
    returns_path: PathBuf,
    events_path: PathBuf,
    output_path: Option<PathBuf>,
    config: CalendarTimeConfig,
    json_output: bool,
}

fn print_usage() {
    println!(
        "\
eventstudy {VERSION} — High-Throughput Corporate Finance Event Study Engine (Pure Rust)

USAGE:
    eventstudy <COMMAND> [OPTIONS]

COMMANDS:
    estimate        Run event-study estimator on unified CSV or dataset dir; emit JSON + elapsed_ms
    parity          Run exact parity suite on parity CSV; emit full JSON (coefficients/SEs/tests/events)
    bench           Run cold + warm end-to-end timing benchmark; emit median ms + key estimates
    demo            Run self-contained synthetic corporate finance event study and print summary
    run             Run event-time study from separate --factors/--returns/--events CSVs
    calendar-time   Run Calendar-Time Portfolio Alpha (EW/VW, OLS/WLS, Newey-West HAC)
    version         Print version information
    help            Print this usage message

ESTIMATE / PARITY / BENCH OPTIONS:
    --input <PATH>           Unified panel CSV, events CSV (with sibling factors/returns), or dataset dir
    --output <PATH>          Optional output JSON file path (also prints JSON to stdout)
    --threads <USIZE>        Worker thread count (default: hardware parallelism)
    --runs <USIZE>           Number of warm benchmark runs for `bench` (default: 3)
    --model <NAME>           mm | mm_excess | ff3 | carhart4 | ff5 | ff6 | cmr | mam (default: auto)
    --est-start <INT>        Estimation window start offset (default: -250 or inferred)
    --est-end <INT>          Estimation window end offset (default: -11 or inferred)
    --est-min <USIZE>        Minimum valid estimation observations (default: 60)
    --ev-start <INT>         Event window start offset (default: -5 or inferred)
    --ev-end <INT>           Event window end offset (default: 5 or inferred)
    --scar <MODE>            exact | sum_of_sar (default: exact)
    --patell <MODE>          sum_variance | unit_rescaled (default: sum_variance)
    --bmp-dof-rescale        Apply Kolari-Pynnonen finite-sample DOF rescaling to BMP SCARs
    --kp-overlap <MODE>      estimation | event_window (default: estimation)
    --bhar-reps <USIZE>      BHAR bootstrap replications (default: 2000; 0 disables)
    --bhar-seed <U64>        Deterministic seed for BHAR bootstrap (default: 20260101)
    --calendar-time          Also compute Calendar-Time Portfolio Alpha (Newey-West HAC)

DEMO OPTIONS:
    --events <USIZE>         Number of synthetic corporate events (default: 200)
    --days <USIZE>           Number of trading days (default: 500)
    --threads <USIZE>        Worker thread count (default: auto)
    --json                   Emit machine-readable JSON output"
    );
}

fn parse_model(name: &str) -> Result<FactorModel, String> {
    match name.to_ascii_lowercase().as_str() {
        "mam" | "market_adjusted" => Ok(FactorModel::MarketAdjusted),
        "cmr" | "constant_mean" => Ok(FactorModel::ConstantMean),
        "mm" | "market_model" => Ok(FactorModel::MarketModel),
        "mm_excess" | "market_model_excess" => Ok(FactorModel::MarketModelExcess),
        "ff3" | "fama_french_3" => Ok(FactorModel::FamaFrench3),
        "carhart4" | "ff4" => Ok(FactorModel::Carhart4),
        "ff5" | "fama_french_5" => Ok(FactorModel::FamaFrench5),
        "ff6" | "fama_french_6" => Ok(FactorModel::FamaFrench6),
        other => Err(format!("unknown factor model '{other}'")),
    }
}

fn auto_detect_model(factors: &FactorPanel) -> FactorModel {
    let has_rf = factors.rf.is_some();
    let has_mkt_ex = factors.mkt_excess.is_some() || (factors.mkt_raw.is_some() && has_rf);
    if has_rf && has_mkt_ex {
        if factors.smb.is_some() && factors.hml.is_some() {
            if factors.rmw.is_some() && factors.cma.is_some() {
                return FactorModel::FamaFrench5;
            }
            if factors.umd.is_some() {
                return FactorModel::Carhart4;
            }
            return FactorModel::FamaFrench3;
        }
        return FactorModel::MarketModelExcess;
    }
    if factors.mkt_raw.is_some() || (factors.mkt_excess.is_some() && has_rf) {
        return FactorModel::MarketModel;
    }
    FactorModel::ConstantMean
}

fn build_study_config(flags: &CommonStudyFlags, data: &LoadedStudyData) -> StudyConfig {
    let mut cfg = StudyConfig {
        model: flags
            .model
            .unwrap_or_else(|| auto_detect_model(&data.factors)),
        scar_method: flags.scar_method,
        patell_scaling: flags.patell_scaling,
        bmp_dof_rescale: flags.bmp_dof_rescale,
        kp_overlap_weighting: flags.kp_overlap,
        bhar_bootstrap_reps: flags.bhar_bootstrap_reps,
        bhar_seed: flags.bhar_seed,
        num_threads: flags.num_threads,
        ..StudyConfig::default()
    };

    if let Some(est_inf) = data.inferred_est_window {
        cfg.estimation_window = est_inf;
    }
    if let Some(ev_inf) = data.inferred_ev_window {
        cfg.event_window = ev_inf;
    }
    if let Some(v) = flags.est_start {
        cfg.estimation_window.start = v;
    }
    if let Some(v) = flags.est_end {
        cfg.estimation_window.end = v;
    }
    if let Some(v) = flags.est_min {
        cfg.estimation_window.min_observations = v;
    }
    if let Some(v) = flags.ev_start {
        cfg.event_window.start = v;
    }
    if let Some(v) = flags.ev_end {
        cfg.event_window.end = v;
    }

    // Clamp min_observations gracefully when nominal window is shorter than default 60.
    let nominal_est = cfg.estimation_window.nominal_len();
    if flags.est_min.is_none() && cfg.estimation_window.min_observations > nominal_est {
        cfg.estimation_window.min_observations = nominal_est.max(cfg.model.param_count() + 1);
    }

    cfg
}

fn next_arg_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for option '{flag}'"))
}

fn parse_common_flag(
    flag: &str,
    args: &[String],
    idx: &mut usize,
    flags: &mut CommonStudyFlags,
) -> Result<bool, String> {
    match flag {
        "--model" => {
            flags.model = Some(parse_model(&next_arg_value(args, idx, flag)?)?);
            Ok(true)
        }
        "--est-start" => {
            let v = next_arg_value(args, idx, flag)?;
            flags.est_start = Some(
                v.parse::<isize>()
                    .map_err(|_| format!("invalid integer '{v}' for --est-start"))?,
            );
            Ok(true)
        }
        "--est-end" => {
            let v = next_arg_value(args, idx, flag)?;
            flags.est_end = Some(
                v.parse::<isize>()
                    .map_err(|_| format!("invalid integer '{v}' for --est-end"))?,
            );
            Ok(true)
        }
        "--est-min" => {
            let v = next_arg_value(args, idx, flag)?;
            flags.est_min = Some(
                v.parse::<usize>()
                    .map_err(|_| format!("invalid usize '{v}' for --est-min"))?,
            );
            Ok(true)
        }
        "--ev-start" => {
            let v = next_arg_value(args, idx, flag)?;
            flags.ev_start = Some(
                v.parse::<isize>()
                    .map_err(|_| format!("invalid integer '{v}' for --ev-start"))?,
            );
            Ok(true)
        }
        "--ev-end" => {
            let v = next_arg_value(args, idx, flag)?;
            flags.ev_end = Some(
                v.parse::<isize>()
                    .map_err(|_| format!("invalid integer '{v}' for --ev-end"))?,
            );
            Ok(true)
        }
        "--scar" => {
            match next_arg_value(args, idx, flag)?.as_str() {
                "exact" => flags.scar_method = ScarMethod::ExactCovariance,
                "sum_of_sar" => flags.scar_method = ScarMethod::SumOfSar,
                other => return Err(format!("unknown --scar mode '{other}'")),
            }
            Ok(true)
        }
        "--patell" => {
            match next_arg_value(args, idx, flag)?.as_str() {
                "sum_variance" => flags.patell_scaling = PatellScaling::SumVariance,
                "unit_rescaled" => flags.patell_scaling = PatellScaling::UnitRescaled,
                other => return Err(format!("unknown --patell mode '{other}'")),
            }
            Ok(true)
        }
        "--bmp-dof-rescale" => {
            flags.bmp_dof_rescale = true;
            Ok(true)
        }
        "--kp-overlap" => {
            match next_arg_value(args, idx, flag)?.as_str() {
                "estimation" => flags.kp_overlap = KpOverlapWeighting::EstimationOnly,
                "event_window" => flags.kp_overlap = KpOverlapWeighting::EventWindowOverlap,
                other => return Err(format!("unknown --kp-overlap mode '{other}'")),
            }
            Ok(true)
        }
        "--bhar-reps" => {
            let v = next_arg_value(args, idx, flag)?;
            flags.bhar_bootstrap_reps = v
                .parse::<usize>()
                .map_err(|_| format!("invalid usize '{v}' for --bhar-reps"))?;
            Ok(true)
        }
        "--bhar-seed" => {
            let v = next_arg_value(args, idx, flag)?;
            flags.bhar_seed = v
                .parse::<u64>()
                .map_err(|_| format!("invalid u64 '{v}' for --bhar-seed"))?;
            Ok(true)
        }
        "--threads" => {
            let v = next_arg_value(args, idx, flag)?;
            let t = v
                .parse::<usize>()
                .map_err(|_| format!("invalid usize '{v}' for --threads"))?;
            if t == 0 {
                return Err("--threads must be >= 1".to_string());
            }
            flags.num_threads = Some(t);
            Ok(true)
        }
        "--calendar-time" => {
            flags.with_calendar_time = true;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_cli(args: &[String]) -> Result<Command, String> {
    let sub = match args.get(1) {
        None => return Ok(Command::Help),
        Some(s) => s.as_str(),
    };
    match sub {
        "help" | "-h" | "--help" => Ok(Command::Help),
        "version" | "-V" | "--version" => Ok(Command::Version),
        "estimate" => parse_estimate_args(&args[2..]),
        "parity" => parse_parity_args(&args[2..]),
        "bench" => parse_bench_args(&args[2..]),
        "demo" => parse_demo_args(&args[2..]),
        "run" => parse_run_args(&args[2..]),
        "calendar-time" => parse_calendar_time_args(&args[2..]),
        other => Err(format!(
            "unknown command '{other}' (run `eventstudy --help` for usage)"
        )),
    }
}

fn parse_estimate_args(args: &[String]) -> Result<Command, String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut flags = CommonStudyFlags::default();

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--input" | "-i" => {
                input_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "--output" | "-o" => {
                output_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "-h" | "--help" => return Ok(Command::Help),
            _ => {
                if !parse_common_flag(flag, args, &mut i, &mut flags)? {
                    return Err(format!("unknown option '{flag}' for `estimate`"));
                }
            }
        }
        i += 1;
    }

    let input_path = input_path.ok_or_else(|| "missing required --input <PATH>".to_string())?;
    Ok(Command::Estimate(EstimateArgs {
        input_path,
        output_path,
        flags,
    }))
}

fn parse_parity_args(args: &[String]) -> Result<Command, String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    // Parity runs default to 500 deterministic BHAR bootstrap reps (overridable via --bhar-reps).
    let mut flags = CommonStudyFlags {
        with_calendar_time: true,
        bhar_bootstrap_reps: 500,
        ..CommonStudyFlags::default()
    };

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--input" | "-i" => {
                input_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "--output" | "-o" => {
                output_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "-h" | "--help" => return Ok(Command::Help),
            _ => {
                if !parse_common_flag(flag, args, &mut i, &mut flags)? {
                    return Err(format!("unknown option '{flag}' for `parity`"));
                }
            }
        }
        i += 1;
    }

    let input_path = input_path.ok_or_else(|| "missing required --input <PATH>".to_string())?;
    Ok(Command::Parity(ParityArgs {
        input_path,
        output_path,
        flags,
    }))
}

fn parse_bench_args(args: &[String]) -> Result<Command, String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut runs = 3usize;
    let mut flags = CommonStudyFlags::default();

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--input" | "-i" => {
                input_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "--output" | "-o" => {
                output_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "--runs" => {
                let v = next_arg_value(args, &mut i, flag)?;
                runs = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize '{v}' for --runs"))?;
                if runs == 0 {
                    return Err("--runs must be >= 1".to_string());
                }
            }
            "-h" | "--help" => return Ok(Command::Help),
            _ => {
                if !parse_common_flag(flag, args, &mut i, &mut flags)? {
                    return Err(format!("unknown option '{flag}' for `bench`"));
                }
            }
        }
        i += 1;
    }

    let input_path = input_path.ok_or_else(|| "missing required --input <PATH>".to_string())?;
    Ok(Command::Bench(BenchArgs {
        input_path,
        output_path,
        runs,
        flags,
    }))
}

fn parse_demo_args(args: &[String]) -> Result<Command, String> {
    let mut n_events = 200usize;
    let mut n_days = 500usize;
    let mut num_threads = None;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--events" => {
                let v = next_arg_value(args, &mut i, flag)?;
                n_events = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize '{v}' for --events"))?;
                if n_events < 2 {
                    return Err("--events must be >= 2".to_string());
                }
            }
            "--days" => {
                let v = next_arg_value(args, &mut i, flag)?;
                n_days = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize '{v}' for --days"))?;
                if n_days < 300 {
                    return Err("--days must be >= 300".to_string());
                }
            }
            "--threads" => {
                let v = next_arg_value(args, &mut i, flag)?;
                let t = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize '{v}' for --threads"))?;
                if t == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                num_threads = Some(t);
            }
            "--json" => json_output = true,
            "-h" | "--help" => return Ok(Command::Help),
            other => return Err(format!("unknown option '{other}' for `demo`")),
        }
        i += 1;
    }

    Ok(Command::Demo(DemoArgs {
        n_events,
        n_days,
        num_threads,
        json_output,
    }))
}

fn parse_run_args(args: &[String]) -> Result<Command, String> {
    let mut factors_path: Option<PathBuf> = None;
    let mut returns_path: Option<PathBuf> = None;
    let mut events_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut flags = CommonStudyFlags::default();
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--factors" => factors_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?)),
            "--returns" => returns_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?)),
            "--events" => events_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?)),
            "--output" | "-o" => {
                output_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "--json" => json_output = true,
            "-h" | "--help" => return Ok(Command::Help),
            _ => {
                if !parse_common_flag(flag, args, &mut i, &mut flags)? {
                    return Err(format!("unknown option '{flag}' for `run`"));
                }
            }
        }
        i += 1;
    }

    let factors_path =
        factors_path.ok_or_else(|| "missing required --factors <PATH>".to_string())?;
    let returns_path =
        returns_path.ok_or_else(|| "missing required --returns <PATH>".to_string())?;
    let events_path = events_path.ok_or_else(|| "missing required --events <PATH>".to_string())?;

    let mut config = StudyConfig::default();
    if let Some(m) = flags.model {
        config.model = m;
    }
    config.estimation_window = EstimationWindow::new(
        flags.est_start.unwrap_or(config.estimation_window.start),
        flags.est_end.unwrap_or(config.estimation_window.end),
        flags
            .est_min
            .unwrap_or(config.estimation_window.min_observations),
    );
    config.event_window = EventWindow::new(
        flags.ev_start.unwrap_or(config.event_window.start),
        flags.ev_end.unwrap_or(config.event_window.end),
        config.event_window.min_observations,
    );
    config.scar_method = flags.scar_method;
    config.patell_scaling = flags.patell_scaling;
    config.bmp_dof_rescale = flags.bmp_dof_rescale;
    config.kp_overlap_weighting = flags.kp_overlap;
    config.bhar_bootstrap_reps = flags.bhar_bootstrap_reps;
    config.bhar_seed = flags.bhar_seed;
    config.num_threads = flags.num_threads;

    Ok(Command::Run(RunArgs {
        factors_path,
        returns_path,
        events_path,
        output_path,
        config,
        json_output,
        with_calendar_time: flags.with_calendar_time,
    }))
}

fn parse_calendar_time_args(args: &[String]) -> Result<Command, String> {
    let mut factors_path: Option<PathBuf> = None;
    let mut returns_path: Option<PathBuf> = None;
    let mut events_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut config = CalendarTimeConfig::default();
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--factors" => factors_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?)),
            "--returns" => returns_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?)),
            "--events" => events_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?)),
            "--output" | "-o" => {
                output_path = Some(PathBuf::from(next_arg_value(args, &mut i, flag)?))
            }
            "--model" => config.model = parse_model(&next_arg_value(args, &mut i, flag)?)?,
            "--ev-start" => {
                let v = next_arg_value(args, &mut i, flag)?;
                config.holding_window.start = v
                    .parse::<isize>()
                    .map_err(|_| format!("invalid integer '{v}' for --ev-start"))?;
            }
            "--ev-end" => {
                let v = next_arg_value(args, &mut i, flag)?;
                config.holding_window.end = v
                    .parse::<isize>()
                    .map_err(|_| format!("invalid integer '{v}' for --ev-end"))?;
            }
            "--json" => json_output = true,
            "-h" | "--help" => return Ok(Command::Help),
            other => return Err(format!("unknown option '{other}' for `calendar-time`")),
        }
        i += 1;
    }

    let factors_path =
        factors_path.ok_or_else(|| "missing required --factors <PATH>".to_string())?;
    let returns_path =
        returns_path.ok_or_else(|| "missing required --returns <PATH>".to_string())?;
    let events_path = events_path.ok_or_else(|| "missing required --events <PATH>".to_string())?;

    Ok(Command::CalendarTime(CalendarTimeArgs {
        factors_path,
        returns_path,
        events_path,
        output_path,
        config,
        json_output,
    }))
}

// ---------------------------------------------------------------------------
// Zero-Dependency JSON Serialization Helpers
// ---------------------------------------------------------------------------

fn push_f64_array(buf: &mut String, values: &[f64]) {
    buf.push('[');
    for (idx, &v) in values.iter().enumerate() {
        if idx > 0 {
            buf.push(',');
        }
        buf.push_str(&json_format_f64(v));
    }
    buf.push(']');
}

fn push_test_stat_json(buf: &mut String, ts: &TestStatistic) {
    let df_str = match ts.degrees_of_freedom {
        Some(df) => json_format_f64(df),
        None => "null".to_string(),
    };
    let _ = write!(
        buf,
        "{{\"name\":{},\"statistic\":{},\"p_value\":{},\"p_value_normal\":{},\"df\":{},\"n_events\":{}}}",
        json_escape_string(ts.name),
        json_format_f64(ts.statistic),
        json_format_f64(ts.p_value),
        json_format_f64(ts.p_value_normal),
        df_str,
        ts.n_events,
    );
}

fn push_calendar_time_json(buf: &mut String, ct: &CalendarTimeResult) {
    let lag_str = match ct.newey_west_lag {
        Some(l) => l.to_string(),
        None => "null".to_string(),
    };
    let _ = write!(
        buf,
        "{{\"alpha\":{},\"alpha_se\":{},\"alpha_t\":{},\"p_value\":{},\"r_squared\":{},\"adj_r_squared\":{},\"n_periods\":{},\"dof\":{},\"newey_west_lag\":{},\"coefficients\":",
        json_format_f64(ct.alpha),
        json_format_f64(ct.alpha_std_error),
        json_format_f64(ct.alpha_test.statistic),
        json_format_f64(ct.alpha_test.p_value),
        json_format_f64(ct.r_squared),
        json_format_f64(ct.adj_r_squared),
        ct.n_periods,
        ct.dof,
        lag_str,
    );
    push_f64_array(buf, &ct.coefficients);
    buf.push_str(",\"std_errors\":");
    push_f64_array(buf, &ct.std_errors);
    buf.push_str(",\"t_stats\":");
    push_f64_array(buf, &ct.t_stats);
    buf.push('}');
}

struct TimingMeta {
    elapsed_ms: f64,
    load_ms: Option<f64>,
    compute_ms: Option<f64>,
}

fn format_full_report_json(
    report: &EventStudyReport,
    n_days: usize,
    n_securities: usize,
    threads: usize,
    timing: Option<&TimingMeta>,
    include_events: bool,
) -> String {
    let mut s = String::with_capacity(if include_events { 65_536 } else { 8_192 });
    let p = &report.parametric;
    let np = &report.nonparametric;
    let b = &report.bhar;
    let corr = &p.correlation_summary;

    s.push('{');
    let _ = write!(
        s,
        "\"model\":{},\"n_requested\":{},\"n_included\":{},\"n_days\":{},\"n_securities\":{},\"threads\":{},",
        json_escape_string(report.config.model.name()),
        report.n_requested,
        report.n_included,
        n_days,
        n_securities,
        threads,
    );
    let _ = write!(
        s,
        "\"estimation_window\":{{\"start\":{},\"end\":{},\"min_observations\":{}}},",
        report.config.estimation_window.start,
        report.config.estimation_window.end,
        report.config.estimation_window.min_observations,
    );
    let _ = write!(
        s,
        "\"event_window\":{{\"start\":{},\"end\":{},\"min_observations\":{}}},",
        report.config.event_window.start,
        report.config.event_window.end,
        report.config.event_window.min_observations,
    );

    if let Some(tm) = timing {
        let _ = write!(s, "\"elapsed_ms\":{},", json_format_f64(tm.elapsed_ms));
        if let Some(l) = tm.load_ms {
            let _ = write!(s, "\"load_ms\":{},", json_format_f64(l));
        }
        if let Some(c) = tm.compute_ms {
            let _ = write!(s, "\"compute_ms\":{},", json_format_f64(c));
        }
    }

    // Top-level headline estimates for direct key access.
    let _ = write!(
        s,
        "\"caar\":{},\"sum_of_aar\":{},\"car_std_dev\":{},",
        json_format_f64(report.caar),
        json_format_f64(report.sum_of_aar),
        json_format_f64(report.car_std_dev),
    );
    let _ = write!(
        s,
        "\"cross_sectional_t\":{},\"cda_t\":{},\"patell_z\":{},\"bmp_t\":{},\"kp_patell_z\":{},\"kp_bmp_t\":{},\"corrado_rank_z\":{},\"cowan_gsign_z\":{},\"mean_bhar\":{},\"bhar_t_sa\":{},",
        json_format_f64(p.cross_sectional_t.statistic),
        json_format_f64(p.cda_t.statistic),
        json_format_f64(p.patell_z.statistic),
        json_format_f64(p.bmp_t.statistic),
        json_format_f64(p.kp_patell_z.statistic),
        json_format_f64(p.kp_bmp_t.statistic),
        json_format_f64(np.corrado_rank.cumulative.statistic),
        json_format_f64(np.cowan_gsign.cumulative.statistic),
        json_format_f64(b.mean_bhar),
        json_format_f64(b.t_skewness_adjusted),
    );
    let _ = write!(
        s,
        "\"kp_mean_correlation\":{},\"kp_patell_vif\":{},\"kp_bmp_adjustment_factor\":{},",
        json_format_f64(corr.mean_correlation),
        json_format_f64(corr.patell_vif),
        json_format_f64(corr.bmp_adjustment_factor),
    );

    // Structured test battery.
    s.push_str("\"tests\":{\"cross_sectional_t\":");
    push_test_stat_json(&mut s, &p.cross_sectional_t);
    s.push_str(",\"cda_t\":");
    push_test_stat_json(&mut s, &p.cda_t);
    s.push_str(",\"patell_z\":");
    push_test_stat_json(&mut s, &p.patell_z);
    s.push_str(",\"bmp_t\":");
    push_test_stat_json(&mut s, &p.bmp_t);
    s.push_str(",\"kp_patell_z\":");
    push_test_stat_json(&mut s, &p.kp_patell_z);
    s.push_str(",\"kp_bmp_t\":");
    push_test_stat_json(&mut s, &p.kp_bmp_t);
    s.push_str(",\"corrado_rank_z\":");
    push_test_stat_json(&mut s, &np.corrado_rank.cumulative);
    s.push_str(",\"cowan_gsign_z\":");
    push_test_stat_json(&mut s, &np.cowan_gsign.cumulative);
    let _ = write!(
        s,
        ",\"corrado_rank_std_dev\":{},\"corrado_combined_days\":{},\"cowan_positive_count\":{},\"cowan_estimation_positive_fraction\":{},\"cowan_exact_binomial_p\":{}}},",
        json_format_f64(np.corrado_rank.rank_std_dev),
        np.corrado_rank.combined_days,
        np.cowan_gsign.positive_count,
        json_format_f64(np.cowan_gsign.estimation_positive_fraction),
        json_format_f64(np.cowan_gsign.cumulative_exact_binomial_p),
    );

    // Correlation summary.
    let _ = write!(
        s,
        "\"correlation_summary\":{{\"n_events\":{},\"total_pairs\":{},\"overlapping_pairs\":{},\"n_cohorts\":{},\"mean_correlation\":{},\"patell_vif\":{},\"bmp_adjustment_factor\":{}}},",
        corr.n_events,
        corr.total_pairs,
        corr.overlapping_pairs,
        corr.n_cohorts,
        json_format_f64(corr.mean_correlation),
        json_format_f64(corr.patell_vif),
        json_format_f64(corr.bmp_adjustment_factor),
    );

    // BHAR summary.
    let boot_p_str = match b.p_value_bootstrap {
        Some(pv) => json_format_f64(pv),
        None => "null".to_string(),
    };
    let _ = write!(
        s,
        "\"bhar\":{{\"n_events\":{},\"mean_bhar\":{},\"median_bhar\":{},\"std_bhar\":{},\"skewness\":{},\"t_unadjusted\":{},\"t_skewness_adjusted\":{},\"p_value_parametric\":{},\"p_value_bootstrap\":{}}},",
        b.n_events,
        json_format_f64(b.mean_bhar),
        json_format_f64(b.median_bhar),
        json_format_f64(b.std_bhar),
        json_format_f64(b.skewness),
        json_format_f64(b.t_unadjusted),
        json_format_f64(b.t_skewness_adjusted),
        json_format_f64(b.p_value_parametric),
        boot_p_str,
    );

    // Daily event-window aggregates.
    s.push_str("\"daily\":[");
    for (idx, d) in report.daily_aggregates.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        let p_day = p.daily.iter().find(|x| x.relative_day == d.relative_day);
        let c_day = np
            .corrado_rank
            .daily
            .iter()
            .find(|&&(tau, _)| tau == d.relative_day);
        let g_day = np
            .cowan_gsign
            .daily
            .iter()
            .find(|&&(tau, _, _)| tau == d.relative_day);

        let _ = write!(
            s,
            "{{\"tau\":{},\"n_events\":{},\"aar\":{},\"cumulative_aar\":{},\"cross_sectional_std\":{},\"mean_sar\":{},\"patell_z\":{},\"bmp_t\":{},\"kp_patell_z\":{},\"kp_bmp_t\":{},\"corrado_rank_z\":{},\"cowan_gsign_z\":{}}}",
            d.relative_day,
            d.n_events,
            json_format_f64(d.aar),
            json_format_f64(d.cumulative_aar),
            json_format_f64(d.cross_sectional_std),
            json_format_f64(d.mean_sar),
            p_day.map_or_else(|| "null".to_string(), |x| json_format_f64(x.patell_z.statistic)),
            p_day.map_or_else(|| "null".to_string(), |x| json_format_f64(x.bmp_t.statistic)),
            p_day.map_or_else(|| "null".to_string(), |x| json_format_f64(x.kp_patell_z.statistic)),
            p_day.map_or_else(|| "null".to_string(), |x| json_format_f64(x.kp_bmp_t.statistic)),
            c_day.map_or_else(|| "null".to_string(), |(_, x)| json_format_f64(x.statistic)),
            g_day.map_or_else(|| "null".to_string(), |(_, _, x)| json_format_f64(x.statistic)),
        );
    }
    s.push(']');

    if let Some(ref ct) = report.calendar_time {
        s.push_str(",\"calendar_time\":");
        push_calendar_time_json(&mut s, ct);
    } else {
        s.push_str(",\"calendar_time\":null");
    }

    if include_events {
        s.push_str(",\"events\":[");
        for (idx, ((est, ev), bh)) in report
            .estimations
            .iter()
            .zip(report.event_returns.iter())
            .zip(report.bhar.events.iter())
            .enumerate()
        {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"event_id\":{},\"n_est\":{},\"dof\":{},\"betas\":",
                json_escape_string(&est.event_id),
                est.n_est,
                est.dof,
            );
            push_f64_array(&mut s, &est.betas);
            let beta_se: Vec<f64> = (0..est.betas.len())
                .map(|j| {
                    let v = est.xtx_inv.get(j, j).unwrap_or(0.0);
                    if v.is_finite() && v >= 0.0 {
                        est.sigma * v.sqrt()
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            s.push_str(",\"beta_std_errors\":");
            push_f64_array(&mut s, &beta_se);
            let _ = write!(
                s,
                ",\"sigma\":{},\"sigma_sq\":{},\"sse\":{},\"r_squared\":{},\"adj_r_squared\":{},\"car\":{},\"car_variance_factor\":{},\"car_std_error\":{},\"scar\":{},\"bhar\":{}}}",
                json_format_f64(est.sigma),
                json_format_f64(est.sigma_sq),
                json_format_f64(est.sse),
                json_format_f64(est.r_squared),
                json_format_f64(est.adj_r_squared),
                json_format_f64(ev.car),
                json_format_f64(ev.car_variance_factor),
                json_format_f64(ev.car_std_error),
                json_format_f64(ev.scar),
                json_format_f64(bh.bhar),
            );
        }
        s.push(']');
    }

    s.push('}');
    s
}

fn write_output_file(path: &Path, content: &str) -> Result<(), EventstudyError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, content)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Command Executors
// ---------------------------------------------------------------------------

fn attach_optional_ct(
    engine: EventStudyEngine,
    with_ct: bool,
    config: &StudyConfig,
) -> EventStudyEngine {
    if with_ct && config.model != FactorModel::MarketAdjusted {
        let ct_cfg = CalendarTimeConfig {
            model: config.model,
            holding_window: config.event_window,
            min_active_firms: 1,
            ..CalendarTimeConfig::default()
        };
        engine.with_calendar_time(ct_cfg)
    } else {
        engine
    }
}

fn execute_estimate(args: EstimateArgs) -> Result<(), EventstudyError> {
    let t_total = Instant::now();
    let t_load = Instant::now();
    let data = load_study_input(&args.input_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let config = build_study_config(&args.flags, &data);
    let engine = attach_optional_ct(
        EventStudyEngine::new(config.clone())?,
        args.flags.with_calendar_time,
        &config,
    );
    let threads = engine.resolved_threads();

    let t_compute = Instant::now();
    let report = engine.run(&data.events, &data.returns, &data.factors)?;
    let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let timing = TimingMeta {
        elapsed_ms,
        load_ms: Some(load_ms),
        compute_ms: Some(compute_ms),
    };
    let json = format_full_report_json(
        &report,
        data.factors.n_days(),
        data.returns.n_securities(),
        threads,
        Some(&timing),
        false,
    );

    if let Some(ref out_path) = args.output_path {
        write_output_file(out_path, &json)?;
    }
    println!("{json}");
    Ok(())
}

fn execute_parity(args: ParityArgs) -> Result<(), EventstudyError> {
    let t_total = Instant::now();
    let t_load = Instant::now();
    let data = load_study_input(&args.input_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let config = build_study_config(&args.flags, &data);

    let engine = EventStudyEngine::new(config.clone())?;
    let threads = engine.resolved_threads();

    let t_compute = Instant::now();
    let mut report = engine.run(&data.events, &data.returns, &data.factors)?;
    // Attempt Calendar-Time Portfolio Alpha when sufficient active calendar periods exist.
    if args.flags.with_calendar_time && config.model != FactorModel::MarketAdjusted {
        let ct_cfg = CalendarTimeConfig {
            model: config.model,
            holding_window: config.event_window,
            min_active_firms: 1,
            ..CalendarTimeConfig::default()
        };
        if let Ok(ct_res) =
            run_calendar_time_alpha(&data.events, &data.returns, &data.factors, &ct_cfg)
        {
            report.calendar_time = Some(ct_res);
        }
    }
    let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let timing = TimingMeta {
        elapsed_ms,
        load_ms: Some(load_ms),
        compute_ms: Some(compute_ms),
    };
    let json = format_full_report_json(
        &report,
        data.factors.n_days(),
        data.returns.n_securities(),
        threads,
        Some(&timing),
        true,
    );

    if let Some(ref out_path) = args.output_path {
        write_output_file(out_path, &json)?;
    }
    println!("{json}");
    Ok(())
}

fn execute_bench(args: BenchArgs) -> Result<(), EventstudyError> {
    let t_cold_start = Instant::now();
    let t_load = Instant::now();
    let data = load_study_input(&args.input_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let config = build_study_config(&args.flags, &data);
    let engine = attach_optional_ct(
        EventStudyEngine::new(config.clone())?,
        args.flags.with_calendar_time,
        &config,
    );
    let threads = engine.resolved_threads();

    // Cold compute pass.
    let t_cold_compute = Instant::now();
    let mut last_report = engine.run(&data.events, &data.returns, &data.factors)?;
    let cold_compute_ms = t_cold_compute.elapsed().as_secs_f64() * 1000.0;
    let cold_total_ms = t_cold_start.elapsed().as_secs_f64() * 1000.0;

    // Warm compute runs.
    let mut warm_runs_ms = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let t_run = Instant::now();
        last_report = engine.run(&data.events, &data.returns, &data.factors)?;
        warm_runs_ms.push(t_run.elapsed().as_secs_f64() * 1000.0);
    }

    let mut sorted = warm_runs_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median_ms = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
    };
    let min_ms = sorted[0];
    let max_ms = *sorted.last().unwrap_or(&median_ms);
    let mean_ms = warm_runs_ms.iter().sum::<f64>() / (warm_runs_ms.len() as f64);
    let events_per_sec = if median_ms > 0.0 {
        (last_report.n_included as f64) / (median_ms / 1000.0)
    } else {
        f64::INFINITY
    };

    // Measure 1-thread vs N-thread scaling on the exact same dataset and run count.
    let threads_1_ms = if threads == 1 {
        median_ms
    } else {
        let mut cfg_1 = config.clone();
        cfg_1.num_threads = Some(1);
        let engine_1 = attach_optional_ct(
            EventStudyEngine::new(cfg_1.clone())?,
            args.flags.with_calendar_time,
            &cfg_1,
        );
        // One cold warm-up run before timing.
        let _ = engine_1.run(&data.events, &data.returns, &data.factors)?;
        let mut t1_runs = Vec::with_capacity(args.runs);
        for _ in 0..args.runs {
            let t_run = Instant::now();
            let _ = engine_1.run(&data.events, &data.returns, &data.factors)?;
            t1_runs.push(t_run.elapsed().as_secs_f64() * 1000.0);
        }
        t1_runs.sort_by(|a, b| a.total_cmp(b));
        if t1_runs.len() % 2 == 1 {
            t1_runs[t1_runs.len() / 2]
        } else {
            0.5 * (t1_runs[t1_runs.len() / 2 - 1] + t1_runs[t1_runs.len() / 2])
        }
    };
    let scaling_speedup = if median_ms > 0.0 {
        threads_1_ms / median_ms
    } else {
        1.0
    };

    let p = &last_report.parametric;
    let np = &last_report.nonparametric;
    let b = &last_report.bhar;
    let corr = &p.correlation_summary;

    let mut s = String::with_capacity(2048);
    let _ = write!(
        s,
        "{{\"model\":{},\"n_included\":{},\"n_days\":{},\"n_securities\":{},\"threads\":{},\"runs\":{},\"load_ms\":{},\"cold_compute_ms\":{},\"cold_total_ms\":{},\"median_ms\":{},\"scale_ms_median\":{},\"mean_ms\":{},\"min_ms\":{},\"max_ms\":{},\"events_per_sec\":{},\"threads_scaling\":{{\"threads_1_ms\":{},\"threads_n_ms\":{},\"threads_n\":{},\"speedup_x\":{}}},\"warm_runs_ms\":",
        json_escape_string(last_report.config.model.name()),
        last_report.n_included,
        data.factors.n_days(),
        data.returns.n_securities(),
        threads,
        args.runs,
        json_format_f64(load_ms),
        json_format_f64(cold_compute_ms),
        json_format_f64(cold_total_ms),
        json_format_f64(median_ms),
        json_format_f64(median_ms),
        json_format_f64(mean_ms),
        json_format_f64(min_ms),
        json_format_f64(max_ms),
        json_format_f64(events_per_sec),
        json_format_f64(threads_1_ms),
        json_format_f64(median_ms),
        threads,
        json_format_f64(scaling_speedup),
    );
    push_f64_array(&mut s, &warm_runs_ms);
    let _ = write!(
        s,
        ",\"caar\":{},\"cross_sectional_t\":{},\"cda_t\":{},\"patell_z\":{},\"bmp_t\":{},\"kp_patell_z\":{},\"kp_bmp_t\":{},\"kp_mean_correlation\":{},\"corrado_rank_z\":{},\"cowan_gsign_z\":{},\"mean_bhar\":{},\"bhar_t_sa\":{}}}",
        json_format_f64(last_report.caar),
        json_format_f64(p.cross_sectional_t.statistic),
        json_format_f64(p.cda_t.statistic),
        json_format_f64(p.patell_z.statistic),
        json_format_f64(p.bmp_t.statistic),
        json_format_f64(p.kp_patell_z.statistic),
        json_format_f64(p.kp_bmp_t.statistic),
        json_format_f64(corr.mean_correlation),
        json_format_f64(np.corrado_rank.cumulative.statistic),
        json_format_f64(np.cowan_gsign.cumulative.statistic),
        json_format_f64(b.mean_bhar),
        json_format_f64(b.t_skewness_adjusted),
    );

    if let Some(ref out_path) = args.output_path {
        write_output_file(out_path, &s)?;
    }
    println!("{s}");
    Ok(())
}

/// Generates a deterministic synthetic FF5 corporate finance panel for `demo`.
fn generate_demo_panel(
    n_days: usize,
    n_events: usize,
    seed: u64,
) -> (FactorPanel, ReturnPanel, Vec<EventSpec>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut dates = Vec::with_capacity(n_days);
    for d in 0..n_days {
        let year = 2016 + (d / 252);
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
        let c = 0.45 * h + 0.003 * rng.next_normal();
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

    let rho = 0.25_f64;
    let rho_sqrt = rho.sqrt();
    let idio_sqrt = (1.0 - rho).sqrt();
    let min_ev_day = 260usize;
    let max_ev_day = n_days.saturating_sub(15).max(min_ev_day + 1);
    let ev_span = (max_ev_day - min_ev_day).max(1);
    let n_clusters = 10usize.min(ev_span);

    let mut security_ids = Vec::with_capacity(n_events);
    let mut returns = vec![0.0_f64; n_events * n_days];
    let mut events = Vec::with_capacity(n_events);

    for i in 0..n_events {
        security_ids.push(format!("BANK_{i:04}"));
        let ev_day = min_ev_day + ((i % n_clusters) * (ev_span / n_clusters.max(1)));
        let alpha = 0.0001 * rng.next_normal();
        let b_mkt = 0.8 + 0.5 * rng.next_f64();
        let b_smb = -0.4 + 0.8 * rng.next_f64();
        let b_hml = -0.3 + 0.9 * rng.next_f64();
        let b_rmw = -0.3 + 0.6 * rng.next_f64();
        let b_cma = -0.3 + 0.6 * rng.next_f64();
        let sigma = 0.012 + 0.006 * rng.next_f64();
        let weight = 500.0 + 4500.0 * rng.next_f64();

        for t in 0..n_days {
            let expected_excess = alpha
                + b_mkt * mkt_excess[t]
                + b_smb * smb[t]
                + b_hml * hml[t]
                + b_rmw * rmw[t]
                + b_cma * cma[t];
            let eps = sigma * (rho_sqrt * common_shock[t] + idio_sqrt * rng.next_normal());
            // Event-day announcement shock (-2.2% crisis distress + event-induced variance).
            let shock = if t == ev_day {
                -0.022 + 0.010 * rng.next_normal()
            } else if t + 1 == ev_day || t == ev_day + 1 {
                -0.005 + 0.005 * rng.next_normal()
            } else {
                0.0
            };
            returns[i * n_days + t] = rf[t] + expected_excess + eps + shock;
        }

        events.push(EventSpec {
            event_id: format!("CRISIS_EVT_{i:04}"),
            security_idx: i,
            event_day_idx: ev_day,
            estimation_window: None,
            event_window: None,
            weight: Some(weight),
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
        matched_benchmarks: None,
        market_caps: None,
    };
    (factors, ret_panel, events)
}

fn execute_demo(args: DemoArgs) -> Result<(), EventstudyError> {
    let (factors, returns, events) = generate_demo_panel(args.n_days, args.n_events, 20_261_228);

    let config = StudyConfig {
        model: FactorModel::FamaFrench5,
        estimation_window: EstimationWindow::new(-240, -11, 60),
        event_window: EventWindow::new(-5, 5, 1),
        bhar_bootstrap_reps: 1_000,
        num_threads: args.num_threads,
        ..StudyConfig::default()
    };
    let ct_cfg = CalendarTimeConfig {
        model: FactorModel::FamaFrench5,
        holding_window: EventWindow::new(-5, 5, 1),
        min_active_firms: 2,
        ..CalendarTimeConfig::default()
    };

    let engine = EventStudyEngine::new(config)?.with_calendar_time(ct_cfg);
    let threads = engine.resolved_threads();

    let t0 = Instant::now();
    let report = engine.run(&events, &returns, &factors)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if args.json_output {
        let timing = TimingMeta {
            elapsed_ms,
            load_ms: None,
            compute_ms: Some(elapsed_ms),
        };
        println!(
            "{}",
            format_full_report_json(
                &report,
                factors.n_days(),
                returns.n_securities(),
                threads,
                Some(&timing),
                false,
            )
        );
        return Ok(());
    }

    let p = &report.parametric;
    let np = &report.nonparametric;
    let b = &report.bhar;
    let corr = &p.correlation_summary;

    println!("eventstudy-rs v{VERSION} — Corporate Finance Event Study Demo");
    println!("=========================================================================");
    println!(
        "Model: FF5 (K=6) | Events: {} | Trading Days: {} | Threads: {} | Elapsed: {:.2} ms",
        report.n_included,
        factors.n_days(),
        threads,
        elapsed_ms
    );
    println!(
        "Estimation Window: [{}, {}] | Event Window: [{}, {}] | KP Cohorts: {}",
        report.config.estimation_window.start,
        report.config.estimation_window.end,
        report.config.event_window.start,
        report.config.event_window.end,
        corr.n_cohorts
    );
    println!("-------------------------------------------------------------------------");
    println!(
        "CAAR (mean CAR):          {:+.6}  (SD: {:.6}, sum AAR: {:+.6})",
        report.caar, report.car_std_dev, report.sum_of_aar
    );
    println!(
        "Mean BHAR:                {:+.6}  (Median: {:+.6}, Skewness: {:+.4})",
        b.mean_bhar, b.median_bhar, b.skewness
    );
    println!(
        "Residual Cross-Corr rbar: {:+.6}  (Patell VIF: {:.4}, BMP Adj: {:.4})",
        corr.mean_correlation, corr.patell_vif, corr.bmp_adjustment_factor
    );
    println!("-------------------------------------------------------------------------");
    println!(
        "{:<32} {:>12} {:>14}",
        "Test Statistic", "Stat", "Two-Sided p"
    );
    println!("-------------------------------------------------------------------------");
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Cross-Sectional t", p.cross_sectional_t.statistic, p.cross_sectional_t.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Brown-Warner CDA t", p.cda_t.statistic, p.cda_t.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Patell (1976) Z", p.patell_z.statistic, p.patell_z.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "BMP (1991) t", p.bmp_t.statistic, p.bmp_t.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Kolari-Pynnonen (2010) Patell Z", p.kp_patell_z.statistic, p.kp_patell_z.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Kolari-Pynnonen (2010) BMP t", p.kp_bmp_t.statistic, p.kp_bmp_t.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Corrado (1989) Rank Z",
        np.corrado_rank.cumulative.statistic,
        np.corrado_rank.cumulative.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Cowan (1992) Generalized Sign Z",
        np.cowan_gsign.cumulative.statistic,
        np.cowan_gsign.cumulative.p_value
    );
    println!(
        "{:<32} {:>+12.4} {:>14.6e}",
        "Lyon-Barber-Tsai BHAR t_sa", b.t_skewness_adjusted, b.p_value_parametric
    );
    if let Some(p_boot) = b.p_value_bootstrap {
        println!(
            "{:<32} {:>12} {:>14.6e}",
            "BHAR Bootstrap p (1000 reps)", "-", p_boot
        );
    }
    if let Some(ref ct) = report.calendar_time {
        println!("-------------------------------------------------------------------------");
        println!(
            "Calendar-Time Portfolio Alpha: {:+.6} (NW SE: {:.6}, t = {:+.4}, p = {:.6e}, T = {})",
            ct.alpha,
            ct.alpha_std_error,
            ct.alpha_test.statistic,
            ct.alpha_test.p_value,
            ct.n_periods
        );
    }
    println!("=========================================================================");
    Ok(())
}

fn execute_run(args: RunArgs) -> Result<(), EventstudyError> {
    let t_total = Instant::now();
    let t_load = Instant::now();
    let factors = load_factor_panel_csv(&args.factors_path)?;
    let returns = load_return_panel_csv(&args.returns_path, &factors.dates)?;
    let events = load_events_csv(&args.events_path, &factors.dates, &returns.security_ids)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let engine = attach_optional_ct(
        EventStudyEngine::new(args.config.clone())?,
        args.with_calendar_time,
        &args.config,
    );
    let threads = engine.resolved_threads();

    let t_compute = Instant::now();
    let report = engine.run(&events, &returns, &factors)?;
    let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    if args.json_output || args.output_path.is_some() {
        let timing = TimingMeta {
            elapsed_ms,
            load_ms: Some(load_ms),
            compute_ms: Some(compute_ms),
        };
        let json = format_full_report_json(
            &report,
            factors.n_days(),
            returns.n_securities(),
            threads,
            Some(&timing),
            false,
        );
        if let Some(ref out_path) = args.output_path {
            write_output_file(out_path, &json)?;
        }
        if args.json_output {
            println!("{json}");
            return Ok(());
        }
    }

    println!(
        "model={} n={} caar={:.6} patell_z={:.4} bmp_t={:.4} kp_bmp_t={:.4} corrado_z={:.4} cowan_z={:.4} elapsed_ms={:.2}",
        report.config.model.name(),
        report.n_included,
        report.caar,
        report.parametric.patell_z.statistic,
        report.parametric.bmp_t.statistic,
        report.parametric.kp_bmp_t.statistic,
        report.nonparametric.corrado_rank.cumulative.statistic,
        report.nonparametric.cowan_gsign.cumulative.statistic,
        elapsed_ms,
    );
    Ok(())
}

fn execute_calendar_time(args: CalendarTimeArgs) -> Result<(), EventstudyError> {
    let factors = load_factor_panel_csv(&args.factors_path)?;
    let returns = load_return_panel_csv(&args.returns_path, &factors.dates)?;
    let events = load_events_csv(&args.events_path, &factors.dates, &returns.security_ids)?;
    let res = run_calendar_time_alpha(&events, &returns, &factors, &args.config)?;

    if args.json_output || args.output_path.is_some() {
        let mut s = String::new();
        push_calendar_time_json(&mut s, &res);
        if let Some(ref out_path) = args.output_path {
            write_output_file(out_path, &s)?;
        }
        if args.json_output {
            println!("{s}");
            return Ok(());
        }
    }

    println!(
        "alpha={:.6} se={:.6} t={:.4} p={:.6} periods={}",
        res.alpha,
        res.alpha_std_error,
        res.alpha_test.statistic,
        res.alpha_test.p_value,
        res.n_periods,
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let res = match parse_cli(&args) {
        Ok(Command::Help) => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        Ok(Command::Version) => {
            println!("eventstudy {VERSION}");
            return ExitCode::SUCCESS;
        }
        Ok(Command::Estimate(a)) => execute_estimate(a),
        Ok(Command::Parity(a)) => execute_parity(a),
        Ok(Command::Bench(a)) => execute_bench(a),
        Ok(Command::Demo(a)) => execute_demo(a),
        Ok(Command::Run(a)) => execute_run(a),
        Ok(Command::CalendarTime(a)) => execute_calendar_time(a),
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
