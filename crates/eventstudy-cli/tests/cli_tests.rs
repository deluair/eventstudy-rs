//! End-to-end CLI integration tests for `eventstudy` binary (`demo`, `estimate`,
//! `parity`, `bench`, `run`, `calendar-time`, and invalid-argument exit codes).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_eventstudy")
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("failed to spawn eventstudy binary")
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "eventstudy_cli_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Writes a deterministic unified CSV panel (`N = 8` securities, `T = 140` days, FF5)
/// into `csv_path` so CLI subcommands run in milliseconds without external fixtures.
fn write_synthetic_unified_csv(csv_path: &Path) {
    use std::fmt::Write as _;
    let n_sec = 8usize;
    let n_days = 140usize;
    let ev_day = 130usize;

    let mut out = String::with_capacity(128 * 1024);
    out.push_str(
        "date,security_id,return,rf,mkt_rf,smb,hml,rmw,cma,umd,event_id,is_event,weight\n",
    );

    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next_norm = || -> f64 {
        // Simple deterministic LCG sum-of-uniforms (central limit) for synthetic test fixture.
        let mut s = 0.0_f64;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            s += u;
        }
        s - 6.0
    };

    let mut dates = Vec::with_capacity(n_days);
    let mut mkt = Vec::with_capacity(n_days);
    let mut smb = Vec::with_capacity(n_days);
    let mut hml = Vec::with_capacity(n_days);
    let mut rmw = Vec::with_capacity(n_days);
    let mut cma = Vec::with_capacity(n_days);
    let mut umd = Vec::with_capacity(n_days);

    for d in 0..n_days {
        let year = 2020 + (d / 252);
        let doy = d % 252;
        let month = 1 + (doy / 21);
        let day = 1 + (doy % 21);
        dates.push(format!("{year:04}-{month:02}-{day:02}"));
        mkt.push(0.0003 + 0.01 * next_norm());
        smb.push(0.0001 + 0.005 * next_norm());
        hml.push(0.0001 + 0.005 * next_norm());
        rmw.push(0.0001 + 0.004 * next_norm());
        cma.push(0.0001 + 0.004 * next_norm());
        umd.push(0.0002 + 0.006 * next_norm());
    }

    for s in 0..n_sec {
        let sec_id = format!("BANK_{s:03}");
        let weight = 500.0 + (s as f64) * 150.0;
        let b_mkt = 0.8 + 0.05 * (s as f64);
        let b_smb = 0.1 * ((s as f64) - 3.5);
        let b_hml = 0.2;
        let b_rmw = 0.1;
        let b_cma = -0.1;

        for t in 0..n_days {
            let shock = if t == ev_day { -0.02 } else { 0.0 };
            let ret = 0.0001
                + b_mkt * mkt[t]
                + b_smb * smb[t]
                + b_hml * hml[t]
                + b_rmw * rmw[t]
                + b_cma * cma[t]
                + 0.012 * next_norm()
                + shock;
            let (ev_id, is_ev) = if t == ev_day {
                (format!("EVT_{s:03}"), 1)
            } else {
                (String::new(), 0)
            };
            let _ = writeln!(
                out,
                "{},{},{:.10},0.0001,{:.10},{:.10},{:.10},{:.10},{:.10},{:.10},{},{},{:.2}",
                dates[t],
                sec_id,
                ret,
                mkt[t],
                smb[t],
                hml[t],
                rmw[t],
                cma[t],
                umd[t],
                ev_id,
                is_ev,
                weight
            );
        }
    }

    fs::write(csv_path, out).expect("write unified csv");
}

/// Writes separate `factors.csv`, `returns.csv`, and `events.csv` into `dir`.
fn write_separate_csv_dir(dir: &Path) {
    use std::fmt::Write as _;
    let n_days = 100usize;
    let n_sec = 4usize;

    let mut f_out = String::from("date,rf,mkt_rf,smb,hml,rmw,cma\n");
    let mut r_out = String::from("date,security_id,return\n");
    let mut e_out = String::from("event_id,security_id,event_date,weight\n");

    let mut state = 987_654_321_u64;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((state >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
    };

    let mut dates = Vec::with_capacity(n_days);
    for d in 0..n_days {
        let month = 1 + (d / 21);
        let day = 1 + (d % 21);
        let ds = format!("2022-{month:02}-{day:02}");
        let m = 0.02 * next_u();
        let s = 0.01 * next_u();
        let h = 0.01 * next_u();
        let r = 0.01 * next_u();
        let c = 0.01 * next_u();
        let _ = writeln!(f_out, "{ds},0.0001,{m:.10},{s:.10},{h:.10},{r:.10},{c:.10}");
        dates.push((ds, m, s, h, r, c));
    }

    for sec in 0..n_sec {
        let sid = format!("FIRM_{sec}");
        let ev_idx = 90 + (sec % 3);
        for (t, (ds, m, s, h, r, c)) in dates.iter().enumerate() {
            let shock = if t == ev_idx { 0.025 } else { 0.0 };
            let ret =
                0.0001 + 1.0 * m + 0.2 * s - 0.1 * h + 0.1 * r + 0.05 * c + 0.02 * next_u() + shock;
            let _ = writeln!(r_out, "{ds},{sid},{ret:.10}");
        }
        let _ = writeln!(e_out, "E_{sec},{sid},{},1000.0", dates[ev_idx].0);
    }

    fs::write(dir.join("factors.csv"), f_out).expect("factors.csv");
    fs::write(dir.join("returns.csv"), r_out).expect("returns.csv");
    fs::write(dir.join("events.csv"), e_out).expect("events.csv");
}

#[test]
fn cli_help_and_version_succeed() {
    let h = run_cli(&["--help"]);
    assert!(
        h.status.success(),
        "help failed: {:?}",
        String::from_utf8_lossy(&h.stderr)
    );
    let h_out = String::from_utf8_lossy(&h.stdout);
    assert!(h_out.contains("USAGE:"));
    assert!(h_out.contains("estimate"));
    assert!(h_out.contains("parity"));
    assert!(h_out.contains("bench"));
    assert!(h_out.contains("demo"));

    let v = run_cli(&["--version"]);
    assert!(v.status.success());
    assert!(String::from_utf8_lossy(&v.stdout).contains("eventstudy"));
}

#[test]
fn cli_demo_text_and_json_modes() {
    let txt = run_cli(&["demo", "--events", "15", "--days", "320", "--threads", "2"]);
    assert!(
        txt.status.success(),
        "demo text failed: {}",
        String::from_utf8_lossy(&txt.stderr)
    );
    let stdout = String::from_utf8_lossy(&txt.stdout);
    assert!(stdout.contains("Model: FF5 (K=6)"));
    assert!(stdout.contains("CAAR (mean CAR):"));
    assert!(stdout.contains("Patell (1976) Z"));
    assert!(stdout.contains("BMP (1991) t"));
    assert!(stdout.contains("Kolari-Pynnonen (2010) BMP t"));
    assert!(stdout.contains("Corrado (1989) Rank Z"));
    assert!(stdout.contains("Cowan (1992) Generalized Sign Z"));
    assert!(stdout.contains("Calendar-Time Portfolio Alpha:"));

    let js = run_cli(&[
        "demo",
        "--events",
        "15",
        "--days",
        "320",
        "--threads",
        "1",
        "--json",
    ]);
    assert!(
        js.status.success(),
        "demo json failed: {}",
        String::from_utf8_lossy(&js.stderr)
    );
    let j_out = String::from_utf8_lossy(&js.stdout);
    let trimmed = j_out.trim();
    assert!(trimmed.starts_with('{') && trimmed.ends_with('}'));
    for key in [
        "\"model\":\"ff5\"",
        "\"caar\":",
        "\"patell_z\":",
        "\"bmp_t\":",
        "\"kp_patell_z\":",
        "\"kp_bmp_t\":",
        "\"corrado_rank_z\":",
        "\"cowan_gsign_z\":",
        "\"mean_bhar\":",
        "\"bhar_t_sa\":",
        "\"calendar_time\":",
    ] {
        assert!(trimmed.contains(key), "demo json missing key {key}");
    }
}

#[test]
fn cli_estimate_parity_and_bench_on_unified_csv() {
    let dir = make_temp_dir("unified");
    let csv_path = dir.join("panel.csv");
    write_synthetic_unified_csv(&csv_path);

    let est_json = dir.join("est.json");
    let parity_json = dir.join("parity.json");
    let bench_json = dir.join("bench.json");

    let csv_str = csv_path.to_str().expect("utf8 path");
    let est_str = est_json.to_str().expect("utf8");
    let par_str = parity_json.to_str().expect("utf8");
    let bnc_str = bench_json.to_str().expect("utf8");

    // 1. `estimate`
    let est_out = run_cli(&[
        "estimate",
        "--input",
        csv_str,
        "--output",
        est_str,
        "--est-start",
        "-110",
        "--est-end",
        "-11",
        "--ev-start",
        "-3",
        "--ev-end",
        "3",
        "--bhar-reps",
        "50",
        "--threads",
        "2",
        "--calendar-time",
    ]);
    assert!(
        est_out.status.success(),
        "estimate failed: {}",
        String::from_utf8_lossy(&est_out.stderr)
    );
    let est_stdout = String::from_utf8_lossy(&est_out.stdout);
    let est_file = fs::read_to_string(&est_json).expect("read est.json");
    assert_eq!(est_stdout.trim(), est_file.trim());
    assert!(est_file.contains("\"n_included\":8"));
    assert!(est_file.contains("\"elapsed_ms\":"));
    assert!(est_file.contains("\"calendar_time\":{\"alpha\":"));
    assert!(!est_file.contains("\"events\":["));

    // 2. `parity` (emits full per-event array + betas + daily + tests)
    let par_out = run_cli(&[
        "parity",
        "--input",
        csv_str,
        "--output",
        par_str,
        "--est-start",
        "-110",
        "--est-end",
        "-11",
        "--ev-start",
        "-3",
        "--ev-end",
        "3",
        "--bhar-reps",
        "50",
        "--threads",
        "2",
    ]);
    assert!(
        par_out.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&par_out.stderr)
    );
    let par_file = fs::read_to_string(&parity_json).expect("read parity.json");
    assert!(par_file.contains("\"events\":["));
    assert!(par_file.contains("\"betas\":["));
    assert!(par_file.contains("\"beta_std_errors\":["));
    assert!(par_file.contains("\"car_variance_factor\":"));
    assert!(par_file.contains("\"daily\":["));

    // 3. `bench`
    let bnc_out = run_cli(&[
        "bench",
        "--input",
        csv_str,
        "--output",
        bnc_str,
        "--est-start",
        "-110",
        "--est-end",
        "-11",
        "--ev-start",
        "-3",
        "--ev-end",
        "3",
        "--bhar-reps",
        "20",
        "--runs",
        "2",
        "--threads",
        "2",
    ]);
    assert!(
        bnc_out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bnc_out.stderr)
    );
    let bnc_file = fs::read_to_string(&bench_json).expect("read bench.json");
    for key in [
        "\"runs\":2",
        "\"cold_compute_ms\":",
        "\"median_ms\":",
        "\"scale_ms_median\":",
        "\"threads_scaling\":{",
        "\"threads_1_ms\":",
        "\"threads_n_ms\":",
        "\"events_per_sec\":",
        "\"warm_runs_ms\":[",
        "\"kp_bmp_t\":",
    ] {
        assert!(bnc_file.contains(key), "bench json missing {key}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_run_and_calendar_time_on_separate_csv_directory() {
    let dir = make_temp_dir("sep");
    write_separate_csv_dir(&dir);

    let f_path = dir.join("factors.csv");
    let r_path = dir.join("returns.csv");
    let e_path = dir.join("events.csv");

    let run_out = run_cli(&[
        "run",
        "--factors",
        f_path.to_str().expect("f"),
        "--returns",
        r_path.to_str().expect("r"),
        "--events",
        e_path.to_str().expect("e"),
        "--model",
        "ff5",
        "--est-start",
        "-80",
        "--est-end",
        "-11",
        "--est-min",
        "40",
        "--ev-start",
        "-2",
        "--ev-end",
        "2",
        "--bhar-reps",
        "20",
        "--json",
    ]);
    assert!(
        run_out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(String::from_utf8_lossy(&run_out.stdout).contains("\"n_included\":4"));

    // Directory auto-detection via `estimate --input <dir>`.
    let dir_est = run_cli(&[
        "estimate",
        "--input",
        dir.to_str().expect("dir"),
        "--est-start",
        "-80",
        "--est-end",
        "-11",
        "--est-min",
        "40",
        "--ev-start",
        "-2",
        "--ev-end",
        "2",
        "--bhar-reps",
        "0",
    ]);
    assert!(
        dir_est.status.success(),
        "dir estimate failed: {}",
        String::from_utf8_lossy(&dir_est.stderr)
    );

    // `calendar-time` subcommand.
    let ct_out = run_cli(&[
        "calendar-time",
        "--factors",
        f_path.to_str().expect("f"),
        "--returns",
        r_path.to_str().expect("r"),
        "--events",
        e_path.to_str().expect("e"),
        "--model",
        "ff3",
        "--ev-start",
        "-10",
        "--ev-end",
        "2",
        "--json",
    ]);
    assert!(
        ct_out.status.success(),
        "calendar-time failed: {}",
        String::from_utf8_lossy(&ct_out.stderr)
    );
    let ct_str = String::from_utf8_lossy(&ct_out.stdout);
    assert!(ct_str.contains("\"alpha\":") && ct_str.contains("\"newey_west_lag\":"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_invalid_arguments_and_missing_files_return_nonzero_exit() {
    let dir = make_temp_dir("errs");
    let csv_path = dir.join("panel.csv");
    write_synthetic_unified_csv(&csv_path);
    let csv_str = csv_path.to_str().expect("csv");

    let cases: Vec<Vec<&str>> = vec![
        vec!["unknown-cmd"],
        vec!["estimate"],
        vec!["parity"],
        vec!["bench"],
        vec!["estimate", "--input", csv_str, "--unknown-flag"],
        vec![
            "estimate",
            "--input",
            csv_str,
            "--model",
            "nonexistent_model",
        ],
        vec!["estimate", "--input", csv_str, "--threads", "0"],
        vec![
            "estimate",
            "--input",
            "/tmp/definitely_missing_eventstudy_file_999.csv",
        ],
        vec![
            "estimate",
            "--input",
            csv_str,
            "--est-start",
            "-10",
            "--est-end",
            "-50",
        ],
        vec!["bench", "--input", csv_str, "--runs", "0"],
        vec!["demo", "--events", "1"],
        vec!["demo", "--days", "100"],
        vec!["demo", "--threads", "0"],
        vec!["demo", "--bad-flag"],
        vec!["run", "--factors", "f.csv"],
        vec!["calendar-time", "--factors", "f.csv"],
    ];

    for args in cases {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected failure for args {:?}, but exited with {:?}",
            args,
            out.status.code()
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected error message on stderr for {:?}, got {:?}",
            args,
            stderr
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
