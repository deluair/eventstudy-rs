//! Zero-dependency CSV, ISO-8601 date, streaming panel loaders, and JSON formatting helpers.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::error::{EventstudyError, Result};
use crate::types::{EstimationWindow, EventSpec, EventWindow, FactorPanel, ReturnPanel};

/// Parsed in-memory CSV table produced by the zero-dependency RFC-4180 reader.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column names from the header row.
    pub headers: Vec<String>,
    /// Map from column header name to 0-based column index.
    pub header_index: HashMap<String, usize>,
    /// Data rows (each row has `headers.len()` fields).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Looks up the 0-based column index for `name`.
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.header_index
            .get(name)
            .copied()
            .ok_or_else(|| EventstudyError::ParseError {
                line: Some(1),
                message: format!("missing required CSV column '{name}'"),
            })
    }

    /// Looks up the first matching column index among case-insensitive candidate aliases.
    pub fn find_column_alias(&self, aliases: &[&str]) -> Option<usize> {
        for &alias in aliases {
            for (idx, h) in self.headers.iter().enumerate() {
                if h.eq_ignore_ascii_case(alias) {
                    return Some(idx);
                }
            }
        }
        None
    }
}

/// Calendar date parsed from `YYYY-MM-DD` for chronological sorting and alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IsoDate {
    /// Four-digit calendar year.
    pub year: i32,
    /// Month in `1..=12`.
    pub month: u8,
    /// Day of month in `1..=31`.
    pub day: u8,
}

impl IsoDate {
    /// Parses a strict `YYYY-MM-DD` string into an [`IsoDate`].
    pub fn parse(input: &str) -> Result<Self> {
        let s = input.trim();
        let bytes = s.as_bytes();
        if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
            return Err(EventstudyError::ParseError {
                line: None,
                message: format!("invalid ISO-8601 date '{s}' (expected YYYY-MM-DD)"),
            });
        }
        let year = s[0..4]
            .parse::<i32>()
            .map_err(|_| EventstudyError::ParseError {
                line: None,
                message: format!("invalid year in date '{s}'"),
            })?;
        let month = s[5..7]
            .parse::<u8>()
            .map_err(|_| EventstudyError::ParseError {
                line: None,
                message: format!("invalid month in date '{s}'"),
            })?;
        let day = s[8..10]
            .parse::<u8>()
            .map_err(|_| EventstudyError::ParseError {
                line: None,
                message: format!("invalid day in date '{s}'"),
            })?;
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            return Err(EventstudyError::ParseError {
                line: None,
                message: format!("out-of-range month/day in date '{s}'"),
            });
        }
        Ok(Self { year, month, day })
    }
}

/// Escapes a Rust string as a valid JSON string literal (including surrounding quotes).
pub fn json_escape_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats an `f64` as an exact round-trip JSON number or `null` if non-finite (`NaN`/`±inf`).
pub fn json_format_f64(value: f64) -> String {
    if !value.is_finite() {
        return "null".to_string();
    }
    if value == 0.0 {
        return "0.0".to_string();
    }
    let abs = value.abs();
    if !(1e-4..1e15).contains(&abs) {
        format!("{value:e}")
    } else {
        format!("{value}")
    }
}

/// Parses an optional numeric CSV cell into `f64`, treating empty/`NA`/`NaN`/`null`/`.` as `f64::NAN`.
pub fn parse_optional_f64(raw: &str, line: usize, col_name: &str) -> Result<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("nan")
        || trimmed.eq_ignore_ascii_case("null")
        || trimmed == "."
    {
        return Ok(f64::NAN);
    }
    trimmed
        .parse::<f64>()
        .map_err(|_| EventstudyError::ParseError {
            line: Some(line),
            message: format!("invalid f64 value '{trimmed}' in column '{col_name}'"),
        })
}

/// Parses an RFC-4180 CSV string with header row into a [`CsvTable`].
pub fn parse_csv(content: &str) -> Result<CsvTable> {
    let input = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut records: Vec<(usize, Vec<String>)> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut field_started = false;
    let mut line_no = 1usize;
    let mut row_start_line = 1usize;

    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                if ch == '\n' {
                    line_no += 1;
                }
                field.push(ch);
            }
        } else {
            match ch {
                '"' if !field_started => {
                    in_quotes = true;
                    field_started = true;
                }
                ',' => {
                    current_row.push(std::mem::take(&mut field));
                    field_started = false;
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                    }
                    if !current_row.is_empty() || !field.is_empty() || field_started {
                        current_row.push(std::mem::take(&mut field));
                        records.push((row_start_line, std::mem::take(&mut current_row)));
                    }
                    field_started = false;
                    line_no += 1;
                    row_start_line = line_no;
                }
                '\n' => {
                    if !current_row.is_empty() || !field.is_empty() || field_started {
                        current_row.push(std::mem::take(&mut field));
                        records.push((row_start_line, std::mem::take(&mut current_row)));
                    }
                    field_started = false;
                    line_no += 1;
                    row_start_line = line_no;
                }
                other => {
                    field.push(other);
                    field_started = true;
                }
            }
        }
    }

    if in_quotes {
        return Err(EventstudyError::ParseError {
            line: Some(row_start_line),
            message: "unterminated quoted CSV field".to_string(),
        });
    }
    if !current_row.is_empty() || !field.is_empty() || field_started {
        current_row.push(field);
        records.push((row_start_line, current_row));
    }

    if records.is_empty() {
        return Err(EventstudyError::ParseError {
            line: Some(1),
            message: "CSV input is empty (missing header row)".to_string(),
        });
    }

    let mut iter = records.into_iter();
    let (_, raw_headers) = iter.next().ok_or_else(|| EventstudyError::ParseError {
        line: Some(1),
        message: "CSV input missing header row".to_string(),
    })?;
    let headers: Vec<String> = raw_headers
        .into_iter()
        .map(|h| h.trim().to_string())
        .collect();
    let ncols = headers.len();
    if ncols == 0 {
        return Err(EventstudyError::ParseError {
            line: Some(1),
            message: "CSV header row has zero columns".to_string(),
        });
    }

    let mut header_index = HashMap::with_capacity(ncols);
    for (idx, h) in headers.iter().enumerate() {
        header_index.insert(h.clone(), idx);
    }

    let mut rows = Vec::new();
    for (ln, row) in iter {
        if row.len() == 1 && row[0].trim().is_empty() {
            continue;
        }
        if row.len() != ncols {
            return Err(EventstudyError::ParseError {
                line: Some(ln),
                message: format!("expected {ncols} CSV columns, found {}", row.len()),
            });
        }
        rows.push(row);
    }

    Ok(CsvTable {
        headers,
        header_index,
        rows,
    })
}

/// Reads and parses a CSV file from disk.
pub fn read_csv_file(path: &Path) -> Result<CsvTable> {
    let content = fs::read_to_string(path)?;
    parse_csv(&content)
}

/// Formats a single CSV cell according to RFC-4180 quoting rules.
fn write_csv_cell<W: Write>(writer: &mut W, cell: &str) -> Result<()> {
    let needs_quote =
        cell.contains(',') || cell.contains('"') || cell.contains('\n') || cell.contains('\r');
    if needs_quote {
        writer.write_all(b"\"")?;
        for b in cell.as_bytes() {
            if *b == b'"' {
                writer.write_all(b"\"\"")?;
            } else {
                writer.write_all(&[*b])?;
            }
        }
        writer.write_all(b"\"")?;
    } else {
        writer.write_all(cell.as_bytes())?;
    }
    Ok(())
}

/// Writes a header row and string rows as an RFC-4180 CSV file.
pub fn write_csv_file(path: &Path, headers: &[&str], rows: &[Vec<String>]) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    for (idx, h) in headers.iter().enumerate() {
        if idx > 0 {
            writer.write_all(b",")?;
        }
        write_csv_cell(&mut writer, h)?;
    }
    writer.write_all(b"\n")?;

    for row in rows {
        if row.len() != headers.len() {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("{} CSV columns", headers.len()),
                actual: format!("{} CSV columns", row.len()),
            });
        }
        for (idx, cell) in row.iter().enumerate() {
            if idx > 0 {
                writer.write_all(b",")?;
            }
            write_csv_cell(&mut writer, cell)?;
        }
        writer.write_all(b"\n")?;
    }

    writer.flush()?;
    Ok(())
}

/// Reusable zero-allocation CSV line splitter storing byte offsets without borrowing the line buffer.
#[derive(Default)]
struct CsvLineBuffer {
    spans: Vec<(usize, usize)>,
    unescaped: String,
    uses_unescaped: bool,
}

impl CsvLineBuffer {
    fn with_capacity(ncols: usize) -> Self {
        Self {
            spans: Vec::with_capacity(ncols),
            unescaped: String::new(),
            uses_unescaped: false,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.spans.len()
    }

    #[inline]
    fn field<'a>(&'a self, line: &'a str, col: usize) -> &'a str {
        let (start, end) = self.spans[col];
        if self.uses_unescaped {
            &self.unescaped[start..end]
        } else {
            &line[start..end]
        }
    }

    fn parse(&mut self, line: &str, line_no: usize) -> Result<()> {
        self.spans.clear();
        let bytes = line.as_bytes();
        let mut end = bytes.len();
        if end > 0 && bytes[end - 1] == b'\n' {
            end -= 1;
        }
        if end > 0 && bytes[end - 1] == b'\r' {
            end -= 1;
        }
        let trimmed = &line[..end];

        if !trimmed.as_bytes().contains(&b'"') {
            self.uses_unescaped = false;
            let mut start = 0usize;
            for (idx, &b) in trimmed.as_bytes().iter().enumerate() {
                if b == b',' {
                    self.spans.push((start, idx));
                    start = idx + 1;
                }
            }
            self.spans.push((start, trimmed.len()));
            return Ok(());
        }

        self.uses_unescaped = true;
        self.unescaped.clear();
        let mut chars = trimmed.chars().peekable();
        let mut field_start = 0usize;
        let mut in_quotes = false;
        let mut field_started = false;
        while let Some(ch) = chars.next() {
            if in_quotes {
                if ch == '"' {
                    if chars.peek() == Some(&'"') {
                        let _ = chars.next();
                        self.unescaped.push('"');
                    } else {
                        in_quotes = false;
                    }
                } else {
                    self.unescaped.push(ch);
                }
            } else {
                match ch {
                    '"' if !field_started => {
                        in_quotes = true;
                        field_started = true;
                    }
                    ',' => {
                        self.spans.push((field_start, self.unescaped.len()));
                        field_start = self.unescaped.len();
                        field_started = false;
                    }
                    other => {
                        self.unescaped.push(other);
                        field_started = true;
                    }
                }
            }
        }
        if in_quotes {
            return Err(EventstudyError::ParseError {
                line: Some(line_no),
                message: "unterminated quoted CSV field".to_string(),
            });
        }
        self.spans.push((field_start, self.unescaped.len()));
        Ok(())
    }
}

/// Finds the first matching column index among case-insensitive aliases in `headers`.
fn find_header_alias(headers: &[String], aliases: &[&str]) -> Option<usize> {
    for &alias in aliases {
        for (idx, h) in headers.iter().enumerate() {
            if h.eq_ignore_ascii_case(alias) {
                return Some(idx);
            }
        }
    }
    None
}

/// Parses the header row from a buffered CSV reader and returns trimmed header names.
fn read_csv_headers<R: BufRead>(reader: &mut R, line_buf: &mut String) -> Result<Vec<String>> {
    line_buf.clear();
    let bytes = reader.read_line(line_buf)?;
    if bytes == 0 {
        return Err(EventstudyError::ParseError {
            line: Some(1),
            message: "CSV input is empty (missing header row)".to_string(),
        });
    }
    let clean = line_buf.strip_prefix('\u{feff}').unwrap_or(line_buf);
    let mut splitter = CsvLineBuffer::default();
    splitter.parse(clean, 1)?;
    let headers: Vec<String> = (0..splitter.len())
        .map(|c| splitter.field(clean, c).trim().to_string())
        .collect();
    if headers.is_empty() || (headers.len() == 1 && headers[0].is_empty()) {
        return Err(EventstudyError::ParseError {
            line: Some(1),
            message: "CSV header row has zero columns".to_string(),
        });
    }
    Ok(headers)
}

/// Parses a truthy boolean/flag CSV cell (`1`, `true`, `yes`, `t`, `y`).
#[inline]
fn parse_event_flag(raw: &str) -> bool {
    let s = raw.trim();
    s == "1"
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("yes")
        || s.eq_ignore_ascii_case("t")
        || s.eq_ignore_ascii_case("y")
}

/// Complete study dataset loaded from a unified CSV file or multi-file dataset directory.
#[derive(Debug, Clone)]
pub struct LoadedStudyData {
    /// Calendar factor panel.
    pub factors: FactorPanel,
    /// Dense security return panel.
    pub returns: ReturnPanel,
    /// Event schedule aligned to `factors.dates` and `returns.security_ids`.
    pub events: Vec<EventSpec>,
    /// Optional inferred estimation window when `rel_day` is present with a clean gap.
    pub inferred_est_window: Option<EstimationWindow>,
    /// Optional inferred event window when `rel_day` is present with a clean gap.
    pub inferred_ev_window: Option<EventWindow>,
}

/// Loads a [`FactorPanel`] from a wide factor CSV (`date,rf,mkt,smb,hml,rmw,cma,umd,...`)
/// using streaming line-by-line zero-copy parsing.
pub fn load_factor_panel_csv(path: &Path) -> Result<FactorPanel> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut line_buf = String::with_capacity(512);
    let headers = read_csv_headers(&mut reader, &mut line_buf)?;
    let ncols = headers.len();

    let date_col =
        find_header_alias(&headers, &["date", "obs_date", "trading_date"]).ok_or_else(|| {
            EventstudyError::ParseError {
                line: Some(1),
                message: "factor CSV missing required 'date' column".to_string(),
            }
        })?;

    let rf_col = find_header_alias(&headers, &["rf", "risk_free", "r_f"]);
    let mut mkt_raw_col = find_header_alias(&headers, &["mkt_raw", "rm", "r_m", "mkt_ret"]);
    let mut mkt_excess_col = find_header_alias(
        &headers,
        &["mkt_excess", "mkt_rf", "mktrf", "mkt-rf", "mkt"],
    );
    if mkt_raw_col.is_none() && rf_col.is_none() {
        if let Some(col) = mkt_excess_col {
            if headers[col].eq_ignore_ascii_case("mkt") {
                mkt_raw_col = Some(col);
                mkt_excess_col = None;
            }
        }
    }
    let smb_col = find_header_alias(&headers, &["smb"]);
    let hml_col = find_header_alias(&headers, &["hml"]);
    let rmw_col = find_header_alias(&headers, &["rmw"]);
    let cma_col = find_header_alias(&headers, &["cma"]);
    let umd_col = find_header_alias(&headers, &["umd", "mom", "wml"]);

    let known_cols: Vec<usize> = [
        Some(date_col),
        rf_col,
        mkt_raw_col,
        mkt_excess_col,
        smb_col,
        hml_col,
        rmw_col,
        cma_col,
        umd_col,
    ]
    .into_iter()
    .flatten()
    .collect();

    let custom_cols: Vec<usize> = (0..ncols).filter(|c| !known_cols.contains(c)).collect();

    let mut dates = Vec::new();
    let mut rf = rf_col.map(|_| Vec::new());
    let mut mkt_raw = mkt_raw_col.map(|_| Vec::new());
    let mut mkt_excess = mkt_excess_col.map(|_| Vec::new());
    let mut smb = smb_col.map(|_| Vec::new());
    let mut hml = hml_col.map(|_| Vec::new());
    let mut rmw = rmw_col.map(|_| Vec::new());
    let mut cma = cma_col.map(|_| Vec::new());
    let mut umd = umd_col.map(|_| Vec::new());
    let mut custom_factors: Vec<Vec<f64>> = custom_cols.iter().map(|_| Vec::new()).collect();

    let mut splitter = CsvLineBuffer::with_capacity(ncols);
    let mut line_no = 1usize;
    loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        splitter.parse(&line_buf, line_no)?;
        if splitter.len() != ncols {
            return Err(EventstudyError::ParseError {
                line: Some(line_no),
                message: format!("expected {ncols} CSV columns, found {}", splitter.len()),
            });
        }
        let date_str = splitter.field(&line_buf, date_col).trim();
        if date_str.is_empty() {
            return Err(EventstudyError::ParseError {
                line: Some(line_no),
                message: "empty date in factor CSV".to_string(),
            });
        }
        dates.push(date_str.to_string());

        if let (Some(col), Some(vec)) = (rf_col, rf.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        if let (Some(col), Some(vec)) = (mkt_raw_col, mkt_raw.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        if let (Some(col), Some(vec)) = (mkt_excess_col, mkt_excess.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        if let (Some(col), Some(vec)) = (smb_col, smb.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        if let (Some(col), Some(vec)) = (hml_col, hml.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        if let (Some(col), Some(vec)) = (rmw_col, rmw.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        if let (Some(col), Some(vec)) = (cma_col, cma.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        if let (Some(col), Some(vec)) = (umd_col, umd.as_mut()) {
            vec.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
        for (slot, &col) in custom_factors.iter_mut().zip(custom_cols.iter()) {
            slot.push(parse_optional_f64(
                splitter.field(&line_buf, col),
                line_no,
                &headers[col],
            )?);
        }
    }

    Ok(FactorPanel {
        dates,
        rf,
        mkt_raw,
        mkt_excess,
        smb,
        hml,
        rmw,
        cma,
        umd,
        custom_factors,
    })
}

/// Loads a [`ReturnPanel`] aligned to `calendar_dates` from a long CSV
/// (`date,security_id,return[,benchmark][,market_cap]`) using two-pass streaming I/O.
pub fn load_return_panel_csv(path: &Path, calendar_dates: &[String]) -> Result<ReturnPanel> {
    let n_days = calendar_dates.len();
    let mut date_map: HashMap<&str, usize> = HashMap::with_capacity(n_days);
    for (idx, d) in calendar_dates.iter().enumerate() {
        date_map.insert(d.as_str(), idx);
    }

    // Pass 1: discover unique security IDs in deterministic first-seen order.
    let file1 = File::open(path)?;
    let mut reader1 = BufReader::with_capacity(256 * 1024, file1);
    let mut line_buf = String::with_capacity(512);
    let headers = read_csv_headers(&mut reader1, &mut line_buf)?;
    let ncols = headers.len();

    let date_col =
        find_header_alias(&headers, &["date", "obs_date", "trading_date"]).ok_or_else(|| {
            EventstudyError::ParseError {
                line: Some(1),
                message: "returns CSV missing required 'date' column".to_string(),
            }
        })?;
    let sec_col = find_header_alias(
        &headers,
        &["security_id", "ticker", "permno", "symbol", "id"],
    )
    .ok_or_else(|| EventstudyError::ParseError {
        line: Some(1),
        message: "returns CSV missing required 'security_id' column".to_string(),
    })?;
    let ret_col = find_header_alias(&headers, &["return", "ret", "r"]).ok_or_else(|| {
        EventstudyError::ParseError {
            line: Some(1),
            message: "returns CSV missing required 'return' column".to_string(),
        }
    })?;
    let bench_col = find_header_alias(
        &headers,
        &["benchmark", "bench_return", "matched_benchmark"],
    );
    let cap_col = find_header_alias(&headers, &["market_cap", "mcap", "me", "weight"]);

    let mut sec_map: HashMap<String, usize> = HashMap::new();
    let mut security_ids: Vec<String> = Vec::new();
    let mut splitter = CsvLineBuffer::with_capacity(ncols);
    let mut line_no = 1usize;

    loop {
        line_buf.clear();
        let bytes = reader1.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        splitter.parse(&line_buf, line_no)?;
        if splitter.len() != ncols {
            return Err(EventstudyError::ParseError {
                line: Some(line_no),
                message: format!("expected {ncols} CSV columns, found {}", splitter.len()),
            });
        }
        let sec = splitter.field(&line_buf, sec_col).trim();
        if !sec.is_empty() && !sec_map.contains_key(sec) {
            let id = security_ids.len();
            sec_map.insert(sec.to_string(), id);
            security_ids.push(sec.to_string());
        }
    }

    let n_sec = security_ids.len();
    let total_len = n_sec
        .checked_mul(n_days)
        .ok_or_else(|| EventstudyError::InvalidParameter {
            name: "ReturnPanel",
            message: "n_securities * n_days overflowed usize".to_string(),
        })?;
    let mut returns = vec![f64::NAN; total_len];
    let mut matched_benchmarks = bench_col.map(|_| vec![f64::NAN; total_len]);
    let mut market_caps = cap_col.map(|_| vec![f64::NAN; total_len]);

    // Pass 2: stream numeric values directly into contiguous row-major buffers.
    let file2 = File::open(path)?;
    let mut reader2 = BufReader::with_capacity(256 * 1024, file2);
    let _ = read_csv_headers(&mut reader2, &mut line_buf)?;
    line_no = 1;
    loop {
        line_buf.clear();
        let bytes = reader2.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        splitter.parse(&line_buf, line_no)?;
        let date_str = splitter.field(&line_buf, date_col).trim();
        let Some(&day_idx) = date_map.get(date_str) else {
            continue;
        };
        let sec_str = splitter.field(&line_buf, sec_col).trim();
        let Some(&sec_idx) = sec_map.get(sec_str) else {
            continue;
        };
        let slot = sec_idx * n_days + day_idx;
        returns[slot] = parse_optional_f64(
            splitter.field(&line_buf, ret_col),
            line_no,
            &headers[ret_col],
        )?;

        if let (Some(col), Some(buf)) = (bench_col, matched_benchmarks.as_mut()) {
            buf[slot] = parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
        }
        if let (Some(col), Some(buf)) = (cap_col, market_caps.as_mut()) {
            buf[slot] = parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
        }
    }

    Ok(ReturnPanel {
        security_ids,
        n_days,
        returns,
        matched_benchmarks,
        market_caps,
    })
}

/// Loads event specifications (`event_id,security_id,event_date[,weight]`) and resolves
/// them against security IDs and calendar dates.
pub fn load_events_csv(
    path: &Path,
    calendar_dates: &[String],
    security_ids: &[String],
) -> Result<Vec<EventSpec>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(128 * 1024, file);
    let mut line_buf = String::with_capacity(256);
    let headers = read_csv_headers(&mut reader, &mut line_buf)?;
    let ncols = headers.len();

    let id_col = find_header_alias(&headers, &["event_id", "id"]);
    let sec_col = find_header_alias(&headers, &["security_id", "ticker", "permno", "symbol"])
        .ok_or_else(|| EventstudyError::ParseError {
            line: Some(1),
            message: "events CSV missing required 'security_id' column".to_string(),
        })?;
    let date_col = find_header_alias(&headers, &["event_date", "date"]).ok_or_else(|| {
        EventstudyError::ParseError {
            line: Some(1),
            message: "events CSV missing required 'event_date' column".to_string(),
        }
    })?;
    let weight_col = find_header_alias(&headers, &["weight", "market_cap", "mcap"]);

    let mut date_map: HashMap<&str, usize> = HashMap::with_capacity(calendar_dates.len());
    for (idx, d) in calendar_dates.iter().enumerate() {
        date_map.insert(d.as_str(), idx);
    }
    let mut sec_map: HashMap<&str, usize> = HashMap::with_capacity(security_ids.len());
    for (idx, s) in security_ids.iter().enumerate() {
        sec_map.insert(s.as_str(), idx);
    }

    let mut events = Vec::new();
    let mut splitter = CsvLineBuffer::with_capacity(ncols);
    let mut line_no = 1usize;
    let mut row_idx = 0usize;
    loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        splitter.parse(&line_buf, line_no)?;
        if splitter.len() != ncols {
            return Err(EventstudyError::ParseError {
                line: Some(line_no),
                message: format!("expected {ncols} CSV columns, found {}", splitter.len()),
            });
        }
        let sec_str = splitter.field(&line_buf, sec_col).trim();
        let date_str = splitter.field(&line_buf, date_col).trim();
        let security_idx = *sec_map
            .get(sec_str)
            .ok_or_else(|| EventstudyError::ParseError {
                line: Some(line_no),
                message: format!("unknown security_id '{sec_str}' in events CSV"),
            })?;
        let event_day_idx = *date_map
            .get(date_str)
            .ok_or_else(|| EventstudyError::ParseError {
                line: Some(line_no),
                message: format!("event_date '{date_str}' not found in factor calendar"),
            })?;

        let event_id = match id_col {
            Some(c) if !splitter.field(&line_buf, c).trim().is_empty() => {
                splitter.field(&line_buf, c).trim().to_string()
            }
            _ => format!("{sec_str}_{date_str}_{row_idx}"),
        };

        let weight = match weight_col {
            Some(c) => {
                let w = parse_optional_f64(splitter.field(&line_buf, c), line_no, &headers[c])?;
                if w.is_nan() {
                    None
                } else {
                    Some(w)
                }
            }
            None => None,
        };

        events.push(EventSpec {
            event_id,
            security_idx,
            event_day_idx,
            estimation_window: None,
            event_window: None,
            weight,
        });
        row_idx += 1;
    }

    Ok(events)
}

/// Loads a complete event-study dataset from a single unified CSV file using two-pass
/// streaming zero-copy I/O.
///
/// Supported schemas include:
/// - Long unified panel: `date,security_id,return,rf,mkt_rf,smb,hml,rmw,cma[,umd][,is_event|event_id|event_date|rel_day][,weight][,benchmark][,market_cap]`
/// - Event-stacked panel: `event_id[,security_id],date[,rel_day],return,rf,mkt_rf,...`
pub fn load_unified_panel_csv(path: &Path) -> Result<LoadedStudyData> {
    let file1 = File::open(path)?;
    let mut reader1 = BufReader::with_capacity(256 * 1024, file1);
    let mut line_buf = String::with_capacity(512);
    let headers = read_csv_headers(&mut reader1, &mut line_buf)?;
    let ncols = headers.len();

    let date_col = find_header_alias(&headers, &["date", "obs_date", "trading_date"]);
    let rel_day_col =
        find_header_alias(&headers, &["rel_day", "tau", "event_time", "relative_day"]);
    let event_id_col = find_header_alias(&headers, &["event_id", "evt_id"]);
    let sec_col = find_header_alias(
        &headers,
        &[
            "security_id",
            "ticker",
            "permno",
            "symbol",
            "firm_id",
            "bank_id",
            "id",
        ],
    )
    .or(event_id_col)
    .ok_or_else(|| EventstudyError::ParseError {
        line: Some(1),
        message: "unified CSV missing required 'security_id' or 'event_id' column".to_string(),
    })?;
    let ret_col =
        find_header_alias(&headers, &["return", "ret", "r", "ret_i"]).ok_or_else(|| {
            EventstudyError::ParseError {
                line: Some(1),
                message: "unified CSV missing required 'return' column".to_string(),
            }
        })?;

    if date_col.is_none() && rel_day_col.is_none() {
        return Err(EventstudyError::ParseError {
            line: Some(1),
            message: "unified CSV requires at least one of 'date' or 'rel_day'".to_string(),
        });
    }

    let is_event_col = find_header_alias(
        &headers,
        &["is_event", "event_flag", "event_indicator", "event"],
    );
    let event_date_col = find_header_alias(&headers, &["event_date", "evt_date"]);
    let rf_col = find_header_alias(&headers, &["rf", "risk_free", "r_f"]);
    let mut mkt_raw_col = find_header_alias(&headers, &["mkt_raw", "rm", "r_m", "mkt_ret"]);
    let mut mkt_excess_col = find_header_alias(
        &headers,
        &["mkt_excess", "mkt_rf", "mktrf", "mkt-rf", "mkt"],
    );
    if mkt_raw_col.is_none() && rf_col.is_none() {
        if let Some(col) = mkt_excess_col {
            if headers[col].eq_ignore_ascii_case("mkt") {
                mkt_raw_col = Some(col);
                mkt_excess_col = None;
            }
        }
    }
    let smb_col = find_header_alias(&headers, &["smb"]);
    let hml_col = find_header_alias(&headers, &["hml"]);
    let rmw_col = find_header_alias(&headers, &["rmw"]);
    let cma_col = find_header_alias(&headers, &["cma"]);
    let umd_col = find_header_alias(&headers, &["umd", "mom", "wml"]);
    let bench_col = find_header_alias(
        &headers,
        &["benchmark", "bench_return", "matched_benchmark"],
    );
    let cap_col = find_header_alias(&headers, &["market_cap", "mcap", "me"]);
    let weight_col = find_header_alias(&headers, &["weight", "event_weight"]);

    // Pass 1: discover unique dates, unique securities, and relative-day span (if present).
    let mut unique_dates: HashSet<String> = HashSet::new();
    let mut sec_map: HashMap<String, usize> = HashMap::new();
    let mut security_ids: Vec<String> = Vec::new();
    let mut rel_days_seen: HashSet<isize> = HashSet::new();
    let mut splitter = CsvLineBuffer::with_capacity(ncols);
    let mut line_no = 1usize;

    loop {
        line_buf.clear();
        let bytes = reader1.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        splitter.parse(&line_buf, line_no)?;
        if splitter.len() != ncols {
            return Err(EventstudyError::ParseError {
                line: Some(line_no),
                message: format!("expected {ncols} CSV columns, found {}", splitter.len()),
            });
        }
        if let Some(dc) = date_col {
            let d = splitter.field(&line_buf, dc).trim();
            if !d.is_empty() && !unique_dates.contains(d) {
                unique_dates.insert(d.to_string());
            }
        }
        if let Some(rc) = rel_day_col {
            let rs = splitter.field(&line_buf, rc).trim();
            if !rs.is_empty() {
                let rv = rs
                    .parse::<isize>()
                    .map_err(|_| EventstudyError::ParseError {
                        line: Some(line_no),
                        message: format!("invalid integer rel_day '{rs}'"),
                    })?;
                rel_days_seen.insert(rv);
            }
        }
        let sec = splitter.field(&line_buf, sec_col).trim();
        if !sec.is_empty() && !sec_map.contains_key(sec) {
            let id = security_ids.len();
            sec_map.insert(sec.to_string(), id);
            security_ids.push(sec.to_string());
        }
    }

    // Build sorted calendar date axis.
    let (dates, synthetic_min_rel) = if date_col.is_some() {
        let mut sorted: Vec<String> = unique_dates.into_iter().collect();
        sorted.sort();
        (sorted, None)
    } else {
        let min_r = rel_days_seen.iter().copied().min().ok_or_else(|| {
            EventstudyError::InsufficientObservations {
                context: "unified CSV rel_day".to_string(),
                found: 0,
                required: 1,
            }
        })?;
        let max_r = rel_days_seen.iter().copied().max().unwrap_or(min_r);
        let span = (max_r - min_r + 1) as usize;
        let synth: Vec<String> = (0..span).map(|i| format!("DAY_{i:05}")).collect();
        (synth, Some(min_r))
    };

    let n_days = dates.len();
    let n_sec = security_ids.len();
    if n_days == 0 || n_sec == 0 {
        return Err(EventstudyError::InsufficientObservations {
            context: "unified CSV panel".to_string(),
            found: n_days.min(n_sec),
            required: 1,
        });
    }

    let mut date_map: HashMap<&str, usize> = HashMap::with_capacity(n_days);
    for (idx, d) in dates.iter().enumerate() {
        date_map.insert(d.as_str(), idx);
    }

    let total_len = n_sec
        .checked_mul(n_days)
        .ok_or_else(|| EventstudyError::InvalidParameter {
            name: "ReturnPanel",
            message: "n_securities * n_days overflowed usize".to_string(),
        })?;

    let mut rf = rf_col.map(|_| vec![f64::NAN; n_days]);
    let mut mkt_raw = mkt_raw_col.map(|_| vec![f64::NAN; n_days]);
    let mut mkt_excess = mkt_excess_col.map(|_| vec![f64::NAN; n_days]);
    let mut smb = smb_col.map(|_| vec![f64::NAN; n_days]);
    let mut hml = hml_col.map(|_| vec![f64::NAN; n_days]);
    let mut rmw = rmw_col.map(|_| vec![f64::NAN; n_days]);
    let mut cma = cma_col.map(|_| vec![f64::NAN; n_days]);
    let mut umd = umd_col.map(|_| vec![f64::NAN; n_days]);
    let mut returns = vec![f64::NAN; total_len];
    let mut matched_benchmarks = bench_col.map(|_| vec![f64::NAN; total_len]);
    let mut market_caps = cap_col.map(|_| vec![f64::NAN; total_len]);

    let mut events = Vec::new();
    let mut seen_events: HashSet<(String, usize, usize)> = HashSet::new();

    // Pass 2: stream numeric values into flat FactorPanel + ReturnPanel + EventSpec list.
    let file2 = File::open(path)?;
    let mut reader2 = BufReader::with_capacity(256 * 1024, file2);
    let _ = read_csv_headers(&mut reader2, &mut line_buf)?;
    line_no = 1;

    loop {
        line_buf.clear();
        let bytes = reader2.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        splitter.parse(&line_buf, line_no)?;

        let sec_str = splitter.field(&line_buf, sec_col).trim();
        let Some(&sec_idx) = sec_map.get(sec_str) else {
            continue;
        };

        let rel_day_val: Option<isize> = match rel_day_col {
            Some(rc) => {
                let rs = splitter.field(&line_buf, rc).trim();
                if rs.is_empty() {
                    None
                } else {
                    Some(
                        rs.parse::<isize>()
                            .map_err(|_| EventstudyError::ParseError {
                                line: Some(line_no),
                                message: format!("invalid integer rel_day '{rs}'"),
                            })?,
                    )
                }
            }
            None => None,
        };

        let day_idx = match (date_col, synthetic_min_rel, rel_day_val) {
            (Some(dc), _, _) => {
                let d = splitter.field(&line_buf, dc).trim();
                let Some(&idx) = date_map.get(d) else {
                    continue;
                };
                idx
            }
            (None, Some(min_r), Some(rv)) => (rv - min_r) as usize,
            _ => continue,
        };

        let slot = sec_idx * n_days + day_idx;
        let r_val = parse_optional_f64(
            splitter.field(&line_buf, ret_col),
            line_no,
            &headers[ret_col],
        )?;
        if r_val.is_finite() {
            returns[slot] = r_val;
        }

        if let (Some(col), Some(buf)) = (bench_col, matched_benchmarks.as_mut()) {
            let v = parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            if v.is_finite() {
                buf[slot] = v;
            }
        }
        if let (Some(col), Some(buf)) = (cap_col, market_caps.as_mut()) {
            let v = parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            if v.is_finite() {
                buf[slot] = v;
            }
        }

        // Populate calendar factor panel (only parse when day slot not yet populated).
        if let (Some(col), Some(vec)) = (rf_col, rf.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }
        if let (Some(col), Some(vec)) = (mkt_raw_col, mkt_raw.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }
        if let (Some(col), Some(vec)) = (mkt_excess_col, mkt_excess.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }
        if let (Some(col), Some(vec)) = (smb_col, smb.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }
        if let (Some(col), Some(vec)) = (hml_col, hml.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }
        if let (Some(col), Some(vec)) = (rmw_col, rmw.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }
        if let (Some(col), Some(vec)) = (cma_col, cma.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }
        if let (Some(col), Some(vec)) = (umd_col, umd.as_mut()) {
            if vec[day_idx].is_nan() {
                vec[day_idx] =
                    parse_optional_f64(splitter.field(&line_buf, col), line_no, &headers[col])?;
            }
        }

        // Detect event markers using is_event, rel_day == 0, event_date, or sparse event_id.
        let mut detected_ev_day: Option<usize> = None;
        if let Some(flag_col) = is_event_col {
            if parse_event_flag(splitter.field(&line_buf, flag_col)) {
                detected_ev_day = Some(day_idx);
            }
        } else if let Some(rv) = rel_day_val {
            if rv == 0 {
                detected_ev_day = Some(day_idx);
            }
        } else if let Some(ed_col) = event_date_col {
            let ed = splitter.field(&line_buf, ed_col).trim();
            if !ed.is_empty() {
                if let Some(&ed_idx) = date_map.get(ed) {
                    detected_ev_day = Some(ed_idx);
                }
            }
        } else if let Some(eid_col) = event_id_col {
            if eid_col != sec_col && !splitter.field(&line_buf, eid_col).trim().is_empty() {
                detected_ev_day = Some(day_idx);
            }
        }

        if let Some(ev_day_idx) = detected_ev_day {
            let ev_id = match event_id_col {
                Some(c) if !splitter.field(&line_buf, c).trim().is_empty() => {
                    splitter.field(&line_buf, c).trim().to_string()
                }
                _ => format!("{sec_str}_{}", dates[ev_day_idx]),
            };
            let key = (ev_id.clone(), sec_idx, ev_day_idx);
            if seen_events.insert(key) {
                let weight = match weight_col.or(cap_col) {
                    Some(c) => {
                        let w =
                            parse_optional_f64(splitter.field(&line_buf, c), line_no, &headers[c])?;
                        if w.is_finite() && w > 0.0 {
                            Some(w)
                        } else {
                            None
                        }
                    }
                    None => None,
                };
                events.push(EventSpec {
                    event_id: ev_id,
                    security_idx: sec_idx,
                    event_day_idx: ev_day_idx,
                    estimation_window: None,
                    event_window: None,
                    weight,
                });
            }
        }
    }

    if events.is_empty() {
        return Err(EventstudyError::InsufficientEvents {
            found: 0,
            required: 2,
        });
    }

    // Infer estimation & event windows if rel_day was supplied with a distinct gap.
    let (inferred_est_window, inferred_ev_window) = if !rel_days_seen.is_empty() {
        let mut sorted_rel: Vec<isize> = rel_days_seen.into_iter().collect();
        sorted_rel.sort_unstable();
        let mut gap_idx = None;
        for w in 0..sorted_rel.len().saturating_sub(1) {
            if sorted_rel[w] < 0 && sorted_rel[w + 1] - sorted_rel[w] > 1 {
                gap_idx = Some(w);
            }
        }
        if let Some(gi) = gap_idx {
            let est_start = sorted_rel[0];
            let est_end = sorted_rel[gi];
            let ev_start = sorted_rel[gi + 1];
            let ev_end = *sorted_rel.last().unwrap_or(&ev_start);
            let est_len = (est_end - est_start + 1).max(1) as usize;
            let min_obs = est_len.min(60);
            (
                Some(EstimationWindow::new(est_start, est_end, min_obs)),
                Some(EventWindow::new(ev_start, ev_end, 1)),
            )
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(LoadedStudyData {
        factors: FactorPanel {
            dates,
            rf,
            mkt_raw,
            mkt_excess,
            smb,
            hml,
            rmw,
            cma,
            umd,
            custom_factors: Vec::new(),
        },
        returns: ReturnPanel {
            security_ids,
            n_days,
            returns,
            matched_benchmarks,
            market_caps,
        },
        events,
        inferred_est_window,
        inferred_ev_window,
    })
}

/// Auto-detects and loads a study dataset from either:
/// - a directory containing `factors.csv`, `returns.csv`, and `events.csv`,
/// - an `events.csv` file alongside sibling `factors.csv` and `returns.csv`, or
/// - a single unified panel CSV file via [`load_unified_panel_csv`].
pub fn load_study_input(path: &Path) -> Result<LoadedStudyData> {
    if path.is_dir() {
        let f_path = path.join("factors.csv");
        let r_path = path.join("returns.csv");
        let e_path = path.join("events.csv");
        let factors = load_factor_panel_csv(&f_path)?;
        let returns = load_return_panel_csv(&r_path, &factors.dates)?;
        let events = load_events_csv(&e_path, &factors.dates, &returns.security_ids)?;
        return Ok(LoadedStudyData {
            factors,
            returns,
            events,
            inferred_est_window: None,
            inferred_ev_window: None,
        });
    }

    // Peek at header row to determine whether this is a unified panel CSV or an events schedule.
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line_buf = String::new();
    let headers = read_csv_headers(&mut reader, &mut line_buf)?;
    let has_return = find_header_alias(&headers, &["return", "ret", "r", "ret_i"]).is_some();
    if !has_return {
        if let Some(parent) = path.parent() {
            let f_path = parent.join("factors.csv");
            let r_path = parent.join("returns.csv");
            if f_path.exists() && r_path.exists() {
                let factors = load_factor_panel_csv(&f_path)?;
                let returns = load_return_panel_csv(&r_path, &factors.dates)?;
                let events = load_events_csv(path, &factors.dates, &returns.security_ids)?;
                return Ok(LoadedStudyData {
                    factors,
                    returns,
                    events,
                    inferred_est_window: None,
                    inferred_ev_window: None,
                });
            }
        }
    }

    load_unified_panel_csv(path)
}
