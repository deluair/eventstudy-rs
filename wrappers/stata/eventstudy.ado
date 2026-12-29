*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the compiled eventstudy-rs Rust CLI (`eventstudy-cli`).
*!
*! Exports the active dataset (or [if]/[in] subsample) to a temporary CSV, calls the
*! compiled Rust `eventstudy` binary via `shell`, parses the resulting JSON in pure Mata
*! (zero external Stata packages required), and posts all estimates, test statistics,
*! p-values, diagnostics, and matrices to both `e()` and `r()`.
*!
*! Quick examples:
*!   adopath ++ "wrappers/stata"
*!   import delimited "benchmarks/data/parity.csv", clear
*!   eventstudy, model(ff5) calendartime
*!   ereturn list
*!   return list
*!   matrix list e(daily)
*!
*!   * Custom CRSP/Compustat variable names:
*!   eventstudy if year >= 2007, date(caldt) security(permno) return(ret) ///
*!       event(ann_flag) rf(rf) mkt(mktrf) smb(smb) hml(hml) ///
*!       model(ff3) eststart(-250) estend(-11) evstart(-5) evend(5)

program define eventstudy, eclass
    version 16.0

    syntax [if] [in] [, ///
        DATE(varname) SECurity(varname) RETurn(varname) ///
        EVENT(varname) EVENTId(varname) EVENTDate(varname) RELday(varname) ///
        RF(varname) MKT(varname) MKTRaw(varname) SMB(varname) HML(varname) ///
        RMW(varname) CMA(varname) UMD(varname) WEIght(varname) ///
        BENCHmark(varname) MCAP(varname) ///
        MODel(string) ESTStart(string) ESTEnd(string) ESTMin(string) ///
        EVStart(string) EVEnd(string) ///
        SCAR(string) PATell(string) BMPDof KPOverlap(string) ///
        BHARReps(integer 2000) BHARSeed(string) THReads(integer 0) ///
        CALendartime BIN(string) OUTJson(string) NOHeader ]

    marksample touse, novarlist
    quietly count if `touse'
    if r(N) == 0 {
        di as error "eventstudy: no observations satisfy [if]/[in] condition"
        exit 2000
    }

    // -----------------------------------------------------------------------
    // 1. Resolve column mappings (explicit options override auto-detection)
    // -----------------------------------------------------------------------
    if "`date'" == "" {
        _eventstudy_find_var date obs_date trading_date
        local date "`r(var)'"
    }
    if "`relday'" == "" {
        _eventstudy_find_var rel_day tau event_time relative_day
        local relday "`r(var)'"
    }
    if "`date'" == "" & "`relday'" == "" {
        di as error "eventstudy: specify date(varname) or relday(varname) (or have a variable named date/rel_day)"
        exit 198
    }

    if "`eventid'" == "" {
        _eventstudy_find_var event_id evt_id
        local eventid "`r(var)'"
    }
    if "`security'" == "" {
        _eventstudy_find_var security_id ticker permno symbol firm_id bank_id id
        local security "`r(var)'"
    }
    if "`security'" == "" & "`eventid'" == "" {
        di as error "eventstudy: specify security(varname) (or have security_id/ticker/permno)"
        exit 198
    }

    if "`return'" == "" {
        _eventstudy_find_var return ret r ret_i
        local return "`r(var)'"
    }
    if "`return'" == "" {
        di as error "eventstudy: specify return(varname) (or have return/ret)"
        exit 198
    }

    if "`event'" == "" {
        _eventstudy_find_var is_event event_flag event_indicator event
        local event "`r(var)'"
    }
    if "`eventdate'" == "" {
        _eventstudy_find_var event_date evt_date
        local eventdate "`r(var)'"
    }
    if "`rf'" == "" {
        _eventstudy_find_var rf risk_free r_f
        local rf "`r(var)'"
    }
    if "`mkt'" == "" {
        _eventstudy_find_var mkt_rf mkt_excess mktrf mkt
        local mkt "`r(var)'"
    }
    if "`mktraw'" == "" {
        _eventstudy_find_var mkt_raw rm r_m mkt_ret
        local mktraw "`r(var)'"
    }
    if "`smb'" == "" {
        _eventstudy_find_var smb
        local smb "`r(var)'"
    }
    if "`hml'" == "" {
        _eventstudy_find_var hml
        local hml "`r(var)'"
    }
    if "`rmw'" == "" {
        _eventstudy_find_var rmw
        local rmw "`r(var)'"
    }
    if "`cma'" == "" {
        _eventstudy_find_var cma
        local cma "`r(var)'"
    }
    if "`umd'" == "" {
        _eventstudy_find_var umd mom wml
        local umd "`r(var)'"
    }
    if "`weight'" == "" {
        _eventstudy_find_var weight event_weight
        local weight "`r(var)'"
    }
    if "`benchmark'" == "" {
        _eventstudy_find_var benchmark bench_return matched_benchmark
        local benchmark "`r(var)'"
    }
    if "`mcap'" == "" {
        _eventstudy_find_var market_cap mcap me
        local mcap "`r(var)'"
    }

    if "`event'" == "" & "`eventid'" == "" & "`eventdate'" == "" & "`relday'" == "" {
        di as error "eventstudy: no event indicator found (specify event(), eventid(), eventdate(), or relday())"
        exit 198
    }

    // -----------------------------------------------------------------------
    // 2. Validate CLI options & locate compiled Rust binary
    // -----------------------------------------------------------------------
    if `bharreps' < 0 {
        di as error "eventstudy: bharreps() must be >= 0"
        exit 198
    }
    if `threads' < 0 {
        di as error "eventstudy: threads() must be >= 1 (or 0 for auto)"
        exit 198
    }

    local cli_flags "--bhar-reps `bharreps'"
    if "`model'" != "" {
        local cli_flags `"`cli_flags' --model `model'"'
    }
    if "`eststart'" != "" {
        capture confirm integer number `eststart'
        if _rc {
            di as error "eventstudy: eststart() must be an integer"
            exit 198
        }
        local cli_flags `"`cli_flags' --est-start `eststart'"'
    }
    if "`estend'" != "" {
        capture confirm integer number `estend'
        if _rc {
            di as error "eventstudy: estend() must be an integer"
            exit 198
        }
        local cli_flags `"`cli_flags' --est-end `estend'"'
    }
    if "`estmin'" != "" {
        capture confirm integer number `estmin'
        if _rc {
            di as error "eventstudy: estmin() must be a positive integer"
            exit 198
        }
        local cli_flags `"`cli_flags' --est-min `estmin'"'
    }
    if "`evstart'" != "" {
        capture confirm integer number `evstart'
        if _rc {
            di as error "eventstudy: evstart() must be an integer"
            exit 198
        }
        local cli_flags `"`cli_flags' --ev-start `evstart'"'
    }
    if "`evend'" != "" {
        capture confirm integer number `evend'
        if _rc {
            di as error "eventstudy: evend() must be an integer"
            exit 198
        }
        local cli_flags `"`cli_flags' --ev-end `evend'"'
    }
    if "`scar'" != "" {
        local cli_flags `"`cli_flags' --scar `scar'"'
    }
    if "`patell'" != "" {
        local cli_flags `"`cli_flags' --patell `patell'"'
    }
    if "`bmpdof'" != "" {
        local cli_flags `"`cli_flags' --bmp-dof-rescale"'
    }
    if "`kpoverlap'" != "" {
        local cli_flags `"`cli_flags' --kp-overlap `kpoverlap'"'
    }
    if "`bharseed'" != "" {
        local cli_flags `"`cli_flags' --bhar-seed `bharseed'"'
    }
    if `threads' > 0 {
        local cli_flags `"`cli_flags' --threads `threads'"'
    }
    if "`calendartime'" != "" {
        local cli_flags `"`cli_flags' --calendar-time"'
    }

    _eventstudy_find_bin, bin(`"`bin'"')
    local bin_exec `"`r(bin)'"'

    // -----------------------------------------------------------------------
    // 3. Marshal active dataset to temporary RFC-4180 CSV with canonical names
    // -----------------------------------------------------------------------
    tempfile tmpcsv tmpjson tmperr

    local map_date        "`date'"
    local map_security_id "`security'"
    local map_return      "`return'"
    local map_rf          "`rf'"
    local map_mkt_rf      "`mkt'"
    local map_mkt_raw     "`mktraw'"
    local map_smb         "`smb'"
    local map_hml         "`hml'"
    local map_rmw         "`rmw'"
    local map_cma         "`cma'"
    local map_umd         "`umd'"
    local map_is_event    "`event'"
    local map_event_id    "`eventid'"
    local map_event_date  "`eventdate'"
    local map_rel_day     "`relday'"
    local map_weight      "`weight'"
    local map_benchmark   "`benchmark'"
    local map_market_cap  "`mcap'"

    preserve
    quietly keep if `touse'

    local keep_tmpvars ""
    local kept_canons  ""

    foreach canon in date security_id return rf mkt_rf mkt_raw smb hml rmw cma umd ///
        is_event event_id event_date rel_day weight benchmark market_cap {
        local src "`map_`canon''"
        if "`src'" != "" {
            tempvar tv_`canon'
            if "`canon'" == "date" | "`canon'" == "event_date" {
                capture confirm string variable `src'
                if _rc == 0 {
                    quietly generate `tv_`canon'' = `src'
                }
                else {
                    local vfmt : format `src'
                    if strpos("`vfmt'", "%td") > 0 | strpos("`vfmt'", "%d") > 0 {
                        quietly generate str10 `tv_`canon'' = string(`src', "%tdCCYY-NN-DD") if !missing(`src')
                    }
                    else {
                        quietly generate str20 `tv_`canon'' = string(`src', "%012.0f") if !missing(`src')
                    }
                }
            }
            else if "`canon'" == "security_id" | "`canon'" == "event_id" {
                capture confirm string variable `src'
                if _rc == 0 {
                    quietly generate `tv_`canon'' = `src'
                }
                else {
                    quietly generate str32 `tv_`canon'' = strtrim(string(`src', "%18.0g")) if !missing(`src')
                }
            }
            else {
                quietly generate double `tv_`canon'' = `src'
            }
            local keep_tmpvars "`keep_tmpvars' `tv_`canon''"
            local kept_canons  "`kept_canons' `canon'"
        }
    }

    keep `keep_tmpvars'
    foreach canon of local kept_canons {
        rename `tv_`canon'' `canon'
    }

    quietly export delimited using `"`tmpcsv'"', replace
    restore

    // -----------------------------------------------------------------------
    // 4. Invoke compiled Rust CLI via `shell`
    // -----------------------------------------------------------------------
    if "`c(os)'" == "Windows" {
        quietly shell "`bin_exec'" estimate --input "`tmpcsv'" --output "`tmpjson'" `cli_flags' >NUL 2>"`tmperr'"
    }
    else {
        quietly shell "`bin_exec'" estimate --input "`tmpcsv'" --output "`tmpjson'" `cli_flags' >/dev/null 2>"`tmperr'"
    }

    capture confirm file `"`tmpjson'"'
    if _rc != 0 {
        di as error "eventstudy: Rust CLI failed to produce JSON output."
        capture confirm file `"`tmperr'"'
        if _rc == 0 {
            type `"`tmperr'"'
        }
        exit 198
    }

    if `"`outjson'"' != "" {
        quietly copy `"`tmpjson'"' `"`outjson'"', replace
    }

    // -----------------------------------------------------------------------
    // 5. Parse JSON in pure Mata and populate temporary matrices & locals
    // -----------------------------------------------------------------------
    tempname M_daily M_tests M_ct_b M_ct_se M_ct_t
    mata: _es_ado_parse_json(`"`tmpjson'"', "`M_daily'", "`M_tests'", "`M_ct_b'", "`M_ct_se'", "`M_ct_t'")

    if "`_es_parse_ok'" != "1" {
        di as error "eventstudy: failed to parse JSON output from Rust CLI."
        capture confirm file `"`tmperr'"'
        if _rc == 0 {
            type `"`tmperr'"'
        }
        exit 198
    }

    // -----------------------------------------------------------------------
    // 6. Post results into e()
    // -----------------------------------------------------------------------
    ereturn clear

    ereturn local cmd "eventstudy"
    ereturn local cmdline `"eventstudy `0'"'
    ereturn local model "`_es_model'"
    ereturn local bin `"`bin_exec'"'

    ereturn scalar N = real("`_es_n_included'")
    ereturn scalar n_requested = real("`_es_n_requested'")
    ereturn scalar n_included = real("`_es_n_included'")
    ereturn scalar n_days = real("`_es_n_days'")
    ereturn scalar n_securities = real("`_es_n_securities'")
    ereturn scalar threads = real("`_es_threads'")
    ereturn scalar est_start = real("`_es_est_start'")
    ereturn scalar est_end = real("`_es_est_end'")
    ereturn scalar est_min = real("`_es_est_min'")
    ereturn scalar ev_start = real("`_es_ev_start'")
    ereturn scalar ev_end = real("`_es_ev_end'")
    ereturn scalar elapsed_ms = real("`_es_elapsed_ms'")
    ereturn scalar load_ms = real("`_es_load_ms'")
    ereturn scalar compute_ms = real("`_es_compute_ms'")

    ereturn scalar caar = real("`_es_caar'")
    ereturn scalar sum_of_aar = real("`_es_sum_of_aar'")
    ereturn scalar car_sd = real("`_es_car_std_dev'")

    ereturn scalar cross_sectional_t = real("`_es_cs_t'")
    ereturn scalar cross_sectional_p = real("`_es_cs_p'")
    ereturn scalar cda_t = real("`_es_cda_t'")
    ereturn scalar cda_p = real("`_es_cda_p'")
    ereturn scalar patell_z = real("`_es_patell_z'")
    ereturn scalar patell_p = real("`_es_patell_p'")
    ereturn scalar bmp_t = real("`_es_bmp_t'")
    ereturn scalar bmp_p = real("`_es_bmp_p'")
    ereturn scalar kp_patell_z = real("`_es_kp_patell_z'")
    ereturn scalar kp_patell_p = real("`_es_kp_patell_p'")
    ereturn scalar kp_bmp_t = real("`_es_kp_bmp_t'")
    ereturn scalar kp_bmp_p = real("`_es_kp_bmp_p'")
    ereturn scalar kp_rbar = real("`_es_kp_rbar'")
    ereturn scalar kp_patell_vif = real("`_es_kp_patell_vif'")
    ereturn scalar kp_bmp_adj = real("`_es_kp_bmp_adj'")
    ereturn scalar kp_n_cohorts = real("`_es_kp_n_cohorts'")
    ereturn scalar kp_overlapping_pairs = real("`_es_kp_overlapping_pairs'")

    ereturn scalar corrado_z = real("`_es_corrado_z'")
    ereturn scalar corrado_p = real("`_es_corrado_p'")
    ereturn scalar corrado_s_u = real("`_es_corrado_s_u'")
    ereturn scalar cowan_z = real("`_es_cowan_z'")
    ereturn scalar cowan_p = real("`_es_cowan_p'")
    ereturn scalar cowan_pos_count = real("`_es_cowan_pos_cnt'")
    ereturn scalar cowan_est_pos_frac = real("`_es_cowan_p_hat'")
    ereturn scalar cowan_binom_p = real("`_es_cowan_binom_p'")

    ereturn scalar mean_bhar = real("`_es_mean_bhar'")
    ereturn scalar median_bhar = real("`_es_median_bhar'")
    ereturn scalar bhar_sd = real("`_es_bhar_sd'")
    ereturn scalar bhar_skewness = real("`_es_bhar_skew'")
    ereturn scalar bhar_t_unadj = real("`_es_bhar_t_unadj'")
    ereturn scalar bhar_t_sa = real("`_es_bhar_t_sa'")
    ereturn scalar bhar_p = real("`_es_bhar_p_param'")
    if "`_es_bhar_p_boot'" != "." {
        ereturn scalar bhar_p_boot = real("`_es_bhar_p_boot'")
    }

    if "`_es_has_ct'" == "1" {
        ereturn scalar ct_alpha = real("`_es_ct_alpha'")
        ereturn scalar ct_alpha_se = real("`_es_ct_alpha_se'")
        ereturn scalar ct_alpha_t = real("`_es_ct_alpha_t'")
        ereturn scalar ct_p = real("`_es_ct_p'")
        ereturn scalar ct_r2 = real("`_es_ct_r2'")
        ereturn scalar ct_adj_r2 = real("`_es_ct_adj_r2'")
        ereturn scalar ct_n_periods = real("`_es_ct_n_periods'")
        ereturn scalar ct_dof = real("`_es_ct_dof'")
        if "`_es_ct_nw_lag'" != "." {
            ereturn scalar ct_nw_lag = real("`_es_ct_nw_lag'")
        }
        ereturn matrix ct_b = `M_ct_b'
        ereturn matrix ct_se = `M_ct_se'
        ereturn matrix ct_t = `M_ct_t'
    }

    if "`_es_has_daily'" == "1" {
        matrix colnames `M_daily' = tau n_events aar cum_aar cs_sd mean_sar ///
            patell_z bmp_t kp_patell_z kp_bmp_t corrado_z cowan_z
        ereturn matrix daily = `M_daily'
    }
    matrix rownames `M_tests' = cross_sectional_t cda_t patell_z bmp_t ///
        kp_patell_z kp_bmp_t corrado_rank_z cowan_gsign_z
    matrix colnames `M_tests' = statistic p_value p_normal df n_events
    ereturn matrix tests = `M_tests'

    // -----------------------------------------------------------------------
    // 7. Mirror headline scalars into r() so both e() and r() workflows work
    // -----------------------------------------------------------------------
    _eventstudy_post_r, ///
        model("`_es_model'") n("`_es_n_included'") caar("`_es_caar'") ///
        sum_of_aar("`_es_sum_of_aar'") car_sd("`_es_car_std_dev'") ///
        cs_t("`_es_cs_t'") cs_p("`_es_cs_p'") cda_t("`_es_cda_t'") cda_p("`_es_cda_p'") ///
        patell_z("`_es_patell_z'") patell_p("`_es_patell_p'") ///
        bmp_t("`_es_bmp_t'") bmp_p("`_es_bmp_p'") ///
        kp_patell_z("`_es_kp_patell_z'") kp_patell_p("`_es_kp_patell_p'") ///
        kp_bmp_t("`_es_kp_bmp_t'") kp_bmp_p("`_es_kp_bmp_p'") ///
        kp_rbar("`_es_kp_rbar'") kp_vif("`_es_kp_patell_vif'") ///
        corrado_z("`_es_corrado_z'") corrado_p("`_es_corrado_p'") ///
        cowan_z("`_es_cowan_z'") cowan_p("`_es_cowan_p'") ///
        mean_bhar("`_es_mean_bhar'") bhar_t_sa("`_es_bhar_t_sa'") bhar_p("`_es_bhar_p_param'") ///
        elapsed_ms("`_es_elapsed_ms'") ///
        has_ct(`_es_has_ct') ct_alpha("`_es_ct_alpha'") ct_se("`_es_ct_alpha_se'") ///
        ct_t("`_es_ct_alpha_t'") ct_p("`_es_ct_p'")

    // -----------------------------------------------------------------------
    // 8. Display concise summary table
    // -----------------------------------------------------------------------
    if "`noheader'" == "" {
        di as text ""
        di as text "{hline 74}"
        di as result "eventstudy-rs" as text ///
            " | model=" as result "`e(model)'" as text ///
            " | N=" as result strtrim(string(e(n_included), "%12.0f")) ///
            as text "/" as result strtrim(string(e(n_requested), "%12.0f")) as text ///
            " | est=[" as result e(est_start) as text "," as result e(est_end) as text "]" ///
            " | ev=[" as result e(ev_start) as text "," as result e(ev_end) as text "]"
        di as text "CAAR=" as result %9.6f e(caar) as text ///
            " (SD=" as result %8.6f e(car_sd) as text ")" ///
            " | Mean BHAR=" as result %9.6f e(mean_bhar) as text ///
            " (t_sa=" as result %7.4f e(bhar_t_sa) as text ")"
        di as text "KP r_bar=" as result %8.6f e(kp_rbar) as text ///
            " (VIF=" as result strtrim(string(e(kp_patell_vif), "%9.2f")) as text ///
            ", cohorts=" as result e(kp_n_cohorts) as text ")" ///
            " | elapsed=" as result strtrim(string(e(elapsed_ms), "%9.2f")) as text " ms"
        di as text "{hline 74}"
        di as text %-34s "Test Statistic" %14s "Stat" %16s "Two-Sided p"
        di as text "{hline 74}"
        di as text %-34s "Cross-Sectional t" as result %14.4f e(cross_sectional_t) %16.6g e(cross_sectional_p)
        di as text %-34s "Brown-Warner CDA t" as result %14.4f e(cda_t) %16.6g e(cda_p)
        di as text %-34s "Patell (1976) Z" as result %14.4f e(patell_z) %16.6g e(patell_p)
        di as text %-34s "BMP (1991) t" as result %14.4f e(bmp_t) %16.6g e(bmp_p)
        di as text %-34s "Kolari-Pynnonen (2010) Patell Z" as result %14.4f e(kp_patell_z) %16.6g e(kp_patell_p)
        di as text %-34s "Kolari-Pynnonen (2010) BMP t" as result %14.4f e(kp_bmp_t) %16.6g e(kp_bmp_p)
        di as text %-34s "Corrado (1989) Rank Z" as result %14.4f e(corrado_z) %16.6g e(corrado_p)
        di as text %-34s "Cowan (1992) Generalized Sign Z" as result %14.4f e(cowan_z) %16.6g e(cowan_p)
        di as text %-34s "Lyon-Barber-Tsai BHAR t_sa" as result %14.4f e(bhar_t_sa) %16.6g e(bhar_p)
        if "`_es_has_ct'" == "1" {
            di as text "{hline 74}"
            di as text "CTPA alpha=" as result %9.6f e(ct_alpha) as text ///
                " (NW SE=" as result %8.6f e(ct_alpha_se) as text ///
                ", t=" as result %7.4f e(ct_alpha_t) as text ///
                ", p=" as result strtrim(string(e(ct_p), "%9.6g")) as text ///
                ", T=" as result e(ct_n_periods) as text ")"
        }
        di as text "{hline 74}"
    }
end

// ---------------------------------------------------------------------------
// Internal Helper: Mirror headline scalars into r()
// ---------------------------------------------------------------------------
program define _eventstudy_post_r, rclass
    version 16.0
    syntax , model(string) n(string) caar(string) sum_of_aar(string) car_sd(string) ///
        cs_t(string) cs_p(string) cda_t(string) cda_p(string) ///
        patell_z(string) patell_p(string) bmp_t(string) bmp_p(string) ///
        kp_patell_z(string) kp_patell_p(string) kp_bmp_t(string) kp_bmp_p(string) ///
        kp_rbar(string) kp_vif(string) corrado_z(string) corrado_p(string) ///
        cowan_z(string) cowan_p(string) mean_bhar(string) bhar_t_sa(string) bhar_p(string) ///
        elapsed_ms(string) has_ct(integer) ///
        [ ct_alpha(string) ct_se(string) ct_t(string) ct_p(string) ]

    return local model "`model'"
    return scalar N = real("`n'")
    return scalar caar = real("`caar'")
    return scalar sum_of_aar = real("`sum_of_aar'")
    return scalar car_sd = real("`car_sd'")
    return scalar cross_sectional_t = real("`cs_t'")
    return scalar cross_sectional_p = real("`cs_p'")
    return scalar cda_t = real("`cda_t'")
    return scalar cda_p = real("`cda_p'")
    return scalar patell_z = real("`patell_z'")
    return scalar patell_p = real("`patell_p'")
    return scalar bmp_t = real("`bmp_t'")
    return scalar bmp_p = real("`bmp_p'")
    return scalar kp_patell_z = real("`kp_patell_z'")
    return scalar kp_patell_p = real("`kp_patell_p'")
    return scalar kp_bmp_t = real("`kp_bmp_t'")
    return scalar kp_bmp_p = real("`kp_bmp_p'")
    return scalar kp_rbar = real("`kp_rbar'")
    return scalar kp_patell_vif = real("`kp_vif'")
    return scalar corrado_z = real("`corrado_z'")
    return scalar corrado_p = real("`corrado_p'")
    return scalar cowan_z = real("`cowan_z'")
    return scalar cowan_p = real("`cowan_p'")
    return scalar mean_bhar = real("`mean_bhar'")
    return scalar bhar_t_sa = real("`bhar_t_sa'")
    return scalar bhar_p = real("`bhar_p'")
    return scalar elapsed_ms = real("`elapsed_ms'")
    if `has_ct' == 1 {
        return scalar ct_alpha = real("`ct_alpha'")
        return scalar ct_alpha_se = real("`ct_se'")
        return scalar ct_alpha_t = real("`ct_t'")
        return scalar ct_p = real("`ct_p'")
    }
end

// ---------------------------------------------------------------------------
// Internal Helper: Auto-detect first matching variable name in dataset
// ---------------------------------------------------------------------------
program define _eventstudy_find_var, rclass
    version 16.0
    local found ""
    foreach cand of local 0 {
        capture confirm variable `cand', exact
        if _rc == 0 {
            local found "`cand'"
            continue, break
        }
    }
    return local var "`found'"
end

// ---------------------------------------------------------------------------
// Internal Helper: Locate compiled `eventstudy` Rust binary
// ---------------------------------------------------------------------------
program define _eventstudy_find_bin, rclass
    version 16.0
    syntax [, BIN(string)]

    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc != 0 {
            di as error `"eventstudy: specified bin() not found: `bin'"'
            exit 601
        }
        return local bin `"`bin'"'
        exit
    }

    local envbin : environment EVENTSTUDY_BIN
    if `"`envbin'"' != "" {
        capture confirm file `"`envbin'"'
        if _rc != 0 {
            di as error `"eventstudy: EVENTSTUDY_BIN not found: `envbin'"'
            exit 601
        }
        return local bin `"`envbin'"'
        exit
    }

    local ext ""
    if "`c(os)'" == "Windows" {
        local ext ".exe"
    }

    local found_bin ""

    local ctdir : environment CARGO_TARGET_DIR
    if `"`ctdir'"' != "" {
        foreach prof in release debug {
            foreach nm in eventstudy eventstudy-cli {
                if `"`found_bin'"' == "" {
                    local cand `"`ctdir'/`prof'/`nm'`ext'"'
                    capture confirm file `"`cand'"'
                    if _rc == 0 {
                        local found_bin `"`cand'"'
                    }
                }
            }
        }
    }

    // Search relative to this .ado file (<repo>/wrappers/stata/eventstudy.ado)
    if `"`found_bin'"' == "" {
        capture findfile eventstudy.ado
        if _rc == 0 {
            local adofn `"`r(fn)'"'
            local reporoot : subinstr local adofn "/wrappers/stata/eventstudy.ado" "", all
            local reporoot : subinstr local reporoot "\wrappers\stata\eventstudy.ado" "", all
            if `"`reporoot'"' != `"`adofn'"' {
                foreach prof in release debug {
                    foreach nm in eventstudy eventstudy-cli {
                        if `"`found_bin'"' == "" {
                            local cand `"`reporoot'/target/`prof'/`nm'`ext'"'
                            capture confirm file `"`cand'"'
                            if _rc == 0 {
                                local found_bin `"`cand'"'
                            }
                        }
                    }
                }
            }
        }
    }

    // Search relative to current working directory
    if `"`found_bin'"' == "" {
        foreach prof in release debug {
            foreach nm in eventstudy eventstudy-cli {
                if `"`found_bin'"' == "" {
                    local cand `"target/`prof'/`nm'`ext'"'
                    capture confirm file `"`cand'"'
                    if _rc == 0 {
                        local found_bin `"`cand'"'
                    }
                }
            }
        }
    }

    // Fallback to PATH (`eventstudy`)
    if `"`found_bin'"' == "" {
        local found_bin `"eventstudy`ext'"'
    }
    return local bin `"`found_bin'"'
end

// ---------------------------------------------------------------------------
// Pure-Mata Bracket-Aware JSON Parser (Zero External Stata Packages)
// ---------------------------------------------------------------------------
foreach _es_fn in _es_json_skip_str _es_json_skip_val _es_json_get ///
    _es_json_unquote _es_num_str _es_num_val _es_json_split_array ///
    _es_json_num_row _es_ado_parse_json {
    capture mata: mata drop `_es_fn'()
}

mata:
mata set matastrict off

real scalar _es_json_skip_str(string scalar s, real scalar pos, real scalar n)
{
    real scalar i
    string scalar ch
    i = pos + 1
    while (i <= n) {
        ch = substr(s, i, 1)
        if (ch == "\") {
            i = i + 2
        }
        else if (ch == char(34)) {
            return(i + 1)
        }
        else {
            i = i + 1
        }
    }
    return(n + 1)
}

real scalar _es_json_skip_val(string scalar s, real scalar pos, real scalar n)
{
    real scalar i, depth
    string scalar ch
    i = pos
    while (i <= n & (substr(s, i, 1) == " " | substr(s, i, 1) == char(9) | substr(s, i, 1) == char(10) | substr(s, i, 1) == char(13))) {
        i++
    }
    if (i > n) return(n + 1)
    ch = substr(s, i, 1)
    if (ch == char(34)) {
        return(_es_json_skip_str(s, i, n))
    }
    if (ch == "{" | ch == "[") {
        depth = 0
        while (i <= n) {
            ch = substr(s, i, 1)
            if (ch == char(34)) {
                i = _es_json_skip_str(s, i, n)
                continue
            }
            if (ch == "{" | ch == "[") {
                depth++
            }
            else if (ch == "}" | ch == "]") {
                depth--
                if (depth == 0) return(i + 1)
            }
            i++
        }
        return(n + 1)
    }
    while (i <= n) {
        ch = substr(s, i, 1)
        if (ch == "," | ch == "}" | ch == "]" | ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            return(i)
        }
        i++
    }
    return(n + 1)
}

string scalar _es_json_get(string scalar obj, string scalar key)
{
    real scalar n, i, kstart, kend, vstart, vend
    string scalar kfound
    n = strlen(obj)
    i = 1
    while (i <= n & substr(obj, i, 1) != "{") i++
    if (i > n) return("")
    i++

    while (i <= n) {
        while (i <= n & (substr(obj, i, 1) == " " | substr(obj, i, 1) == "," | substr(obj, i, 1) == char(9) | substr(obj, i, 1) == char(10) | substr(obj, i, 1) == char(13))) {
            i++
        }
        if (i > n | substr(obj, i, 1) == "}") return("")
        if (substr(obj, i, 1) != char(34)) return("")
        kstart = i + 1
        kend = _es_json_skip_str(obj, i, n)
        kfound = substr(obj, kstart, kend - kstart - 1)
        i = kend
        while (i <= n & substr(obj, i, 1) != ":") i++
        if (i > n) return("")
        i++
        while (i <= n & (substr(obj, i, 1) == " " | substr(obj, i, 1) == char(9) | substr(obj, i, 1) == char(10) | substr(obj, i, 1) == char(13))) {
            i++
        }
        vstart = i
        vend = _es_json_skip_val(obj, vstart, n)
        if (kfound == key) {
            return(strtrim(substr(obj, vstart, vend - vstart)))
        }
        i = vend
    }
    return("")
}

string scalar _es_json_unquote(string scalar tok)
{
    string scalar s
    s = strtrim(tok)
    if (strlen(s) >= 2 & substr(s, 1, 1) == char(34) & substr(s, strlen(s), 1) == char(34)) {
        s = substr(s, 2, strlen(s) - 2)
    }
    return(s)
}

string scalar _es_num_str(string scalar tok)
{
    real scalar v
    string scalar t
    t = strtrim(tok)
    if (t == "" | t == "null") return(".")
    v = strtoreal(t)
    if (missing(v)) return(".")
    return(strtrim(sprintf("%25.17g", v)))
}

real scalar _es_num_val(string scalar tok)
{
    string scalar t
    t = strtrim(tok)
    if (t == "" | t == "null") return(.)
    return(strtoreal(t))
}

string colvector _es_json_split_array(string scalar arr)
{
    real scalar n, i, vstart, vend
    string colvector elems
    n = strlen(arr)
    i = 1
    while (i <= n & substr(arr, i, 1) != "[") i++
    if (i > n) return(J(0, 1, ""))
    i++
    elems = J(0, 1, "")
    while (i <= n) {
        while (i <= n & (substr(arr, i, 1) == " " | substr(arr, i, 1) == "," | substr(arr, i, 1) == char(9) | substr(arr, i, 1) == char(10) | substr(arr, i, 1) == char(13))) {
            i++
        }
        if (i > n | substr(arr, i, 1) == "]") break
        vstart = i
        vend = _es_json_skip_val(arr, vstart, n)
        elems = elems \ strtrim(substr(arr, vstart, vend - vstart))
        i = vend
    }
    return(elems)
}

real rowvector _es_json_num_row(string scalar arr)
{
    string colvector elems
    real rowvector out
    real scalar j
    elems = _es_json_split_array(arr)
    if (rows(elems) == 0) return(J(1, 0, .))
    out = J(1, rows(elems), .)
    for (j = 1; j <= rows(elems); j++) {
        out[j] = _es_num_val(elems[j])
    }
    return(out)
}

void _es_ado_parse_json(
    string scalar path,
    string scalar m_daily,
    string scalar m_tests,
    string scalar m_ct_b,
    string scalar m_ct_se,
    string scalar m_ct_t
)
{
    string colvector daily_elems, test_keys
    string matrix chunk
    string scalar doc, tests_obj, corr_obj, bhar_obj, est_obj, ev_obj, ct_obj, daily_arr, tobj, el
    real matrix D, Tmat
    real scalar fh, i, n_daily
    real rowvector ct_b, ct_se, ct_t

    st_local("_es_parse_ok", "0")
    fh = _fopen(path, "r")
    if (fh < 0) return
    doc = ""
    chunk = fread(fh, 65536)
    while (rows(chunk) > 0) {
        doc = doc + chunk[1, 1]
        chunk = fread(fh, 65536)
    }
    fclose(fh)
    if (strlen(strtrim(doc)) < 2) return

    st_local("_es_model", _es_json_unquote(_es_json_get(doc, "model")))
    st_local("_es_n_requested", _es_num_str(_es_json_get(doc, "n_requested")))
    st_local("_es_n_included", _es_num_str(_es_json_get(doc, "n_included")))
    st_local("_es_n_days", _es_num_str(_es_json_get(doc, "n_days")))
    st_local("_es_n_securities", _es_num_str(_es_json_get(doc, "n_securities")))
    st_local("_es_threads", _es_num_str(_es_json_get(doc, "threads")))
    st_local("_es_elapsed_ms", _es_num_str(_es_json_get(doc, "elapsed_ms")))
    st_local("_es_load_ms", _es_num_str(_es_json_get(doc, "load_ms")))
    st_local("_es_compute_ms", _es_num_str(_es_json_get(doc, "compute_ms")))

    est_obj = _es_json_get(doc, "estimation_window")
    ev_obj  = _es_json_get(doc, "event_window")
    st_local("_es_est_start", _es_num_str(_es_json_get(est_obj, "start")))
    st_local("_es_est_end", _es_num_str(_es_json_get(est_obj, "end")))
    st_local("_es_est_min", _es_num_str(_es_json_get(est_obj, "min_observations")))
    st_local("_es_ev_start", _es_num_str(_es_json_get(ev_obj, "start")))
    st_local("_es_ev_end", _es_num_str(_es_json_get(ev_obj, "end")))

    st_local("_es_caar", _es_num_str(_es_json_get(doc, "caar")))
    st_local("_es_sum_of_aar", _es_num_str(_es_json_get(doc, "sum_of_aar")))
    st_local("_es_car_std_dev", _es_num_str(_es_json_get(doc, "car_std_dev")))

    tests_obj = _es_json_get(doc, "tests")
    test_keys = ("cross_sectional_t" \ "cda_t" \ "patell_z" \ "bmp_t" \ ///
                 "kp_patell_z" \ "kp_bmp_t" \ "corrado_rank_z" \ "cowan_gsign_z")
    Tmat = J(8, 5, .)
    for (i = 1; i <= 8; i++) {
        tobj = _es_json_get(tests_obj, test_keys[i])
        Tmat[i, 1] = _es_num_val(_es_json_get(tobj, "statistic"))
        Tmat[i, 2] = _es_num_val(_es_json_get(tobj, "p_value"))
        Tmat[i, 3] = _es_num_val(_es_json_get(tobj, "p_value_normal"))
        Tmat[i, 4] = _es_num_val(_es_json_get(tobj, "df"))
        Tmat[i, 5] = _es_num_val(_es_json_get(tobj, "n_events"))
    }
    st_matrix(m_tests, Tmat)

    st_local("_es_cs_t", strtrim(sprintf("%25.17g", Tmat[1, 1])))
    st_local("_es_cs_p", strtrim(sprintf("%25.17g", Tmat[1, 2])))
    st_local("_es_cda_t", strtrim(sprintf("%25.17g", Tmat[2, 1])))
    st_local("_es_cda_p", strtrim(sprintf("%25.17g", Tmat[2, 2])))
    st_local("_es_patell_z", strtrim(sprintf("%25.17g", Tmat[3, 1])))
    st_local("_es_patell_p", strtrim(sprintf("%25.17g", Tmat[3, 2])))
    st_local("_es_bmp_t", strtrim(sprintf("%25.17g", Tmat[4, 1])))
    st_local("_es_bmp_p", strtrim(sprintf("%25.17g", Tmat[4, 2])))
    st_local("_es_kp_patell_z", strtrim(sprintf("%25.17g", Tmat[5, 1])))
    st_local("_es_kp_patell_p", strtrim(sprintf("%25.17g", Tmat[5, 2])))
    st_local("_es_kp_bmp_t", strtrim(sprintf("%25.17g", Tmat[6, 1])))
    st_local("_es_kp_bmp_p", strtrim(sprintf("%25.17g", Tmat[6, 2])))
    st_local("_es_corrado_z", strtrim(sprintf("%25.17g", Tmat[7, 1])))
    st_local("_es_corrado_p", strtrim(sprintf("%25.17g", Tmat[7, 2])))
    st_local("_es_cowan_z", strtrim(sprintf("%25.17g", Tmat[8, 1])))
    st_local("_es_cowan_p", strtrim(sprintf("%25.17g", Tmat[8, 2])))

    st_local("_es_corrado_s_u", _es_num_str(_es_json_get(tests_obj, "corrado_rank_std_dev")))
    st_local("_es_cowan_pos_cnt", _es_num_str(_es_json_get(tests_obj, "cowan_positive_count")))
    st_local("_es_cowan_p_hat", _es_num_str(_es_json_get(tests_obj, "cowan_estimation_positive_fraction")))
    st_local("_es_cowan_binom_p", _es_num_str(_es_json_get(tests_obj, "cowan_exact_binomial_p")))

    corr_obj = _es_json_get(doc, "correlation_summary")
    st_local("_es_kp_rbar", _es_num_str(_es_json_get(corr_obj, "mean_correlation")))
    st_local("_es_kp_patell_vif", _es_num_str(_es_json_get(corr_obj, "patell_vif")))
    st_local("_es_kp_bmp_adj", _es_num_str(_es_json_get(corr_obj, "bmp_adjustment_factor")))
    st_local("_es_kp_n_cohorts", _es_num_str(_es_json_get(corr_obj, "n_cohorts")))
    st_local("_es_kp_overlapping_pairs", _es_num_str(_es_json_get(corr_obj, "overlapping_pairs")))

    bhar_obj = _es_json_get(doc, "bhar")
    st_local("_es_mean_bhar", _es_num_str(_es_json_get(bhar_obj, "mean_bhar")))
    st_local("_es_median_bhar", _es_num_str(_es_json_get(bhar_obj, "median_bhar")))
    st_local("_es_bhar_sd", _es_num_str(_es_json_get(bhar_obj, "std_bhar")))
    st_local("_es_bhar_skew", _es_num_str(_es_json_get(bhar_obj, "skewness")))
    st_local("_es_bhar_t_unadj", _es_num_str(_es_json_get(bhar_obj, "t_unadjusted")))
    st_local("_es_bhar_t_sa", _es_num_str(_es_json_get(bhar_obj, "t_skewness_adjusted")))
    st_local("_es_bhar_p_param", _es_num_str(_es_json_get(bhar_obj, "p_value_parametric")))
    st_local("_es_bhar_p_boot", _es_num_str(_es_json_get(bhar_obj, "p_value_bootstrap")))

    daily_arr = _es_json_get(doc, "daily")
    daily_elems = _es_json_split_array(daily_arr)
    n_daily = rows(daily_elems)
    if (n_daily > 0) {
        D = J(n_daily, 12, .)
        for (i = 1; i <= n_daily; i++) {
            el = daily_elems[i]
            D[i, 1]  = _es_num_val(_es_json_get(el, "tau"))
            D[i, 2]  = _es_num_val(_es_json_get(el, "n_events"))
            D[i, 3]  = _es_num_val(_es_json_get(el, "aar"))
            D[i, 4]  = _es_num_val(_es_json_get(el, "cumulative_aar"))
            D[i, 5]  = _es_num_val(_es_json_get(el, "cross_sectional_std"))
            D[i, 6]  = _es_num_val(_es_json_get(el, "mean_sar"))
            D[i, 7]  = _es_num_val(_es_json_get(el, "patell_z"))
            D[i, 8]  = _es_num_val(_es_json_get(el, "bmp_t"))
            D[i, 9]  = _es_num_val(_es_json_get(el, "kp_patell_z"))
            D[i, 10] = _es_num_val(_es_json_get(el, "kp_bmp_t"))
            D[i, 11] = _es_num_val(_es_json_get(el, "corrado_rank_z"))
            D[i, 12] = _es_num_val(_es_json_get(el, "cowan_gsign_z"))
        }
        st_matrix(m_daily, D)
        st_local("_es_has_daily", "1")
    }
    else {
        st_local("_es_has_daily", "0")
    }

    ct_obj = _es_json_get(doc, "calendar_time")
    if (ct_obj != "" & ct_obj != "null") {
        st_local("_es_has_ct", "1")
        st_local("_es_ct_alpha", _es_num_str(_es_json_get(ct_obj, "alpha")))
        st_local("_es_ct_alpha_se", _es_num_str(_es_json_get(ct_obj, "alpha_se")))
        st_local("_es_ct_alpha_t", _es_num_str(_es_json_get(ct_obj, "alpha_t")))
        st_local("_es_ct_p", _es_num_str(_es_json_get(ct_obj, "p_value")))
        st_local("_es_ct_r2", _es_num_str(_es_json_get(ct_obj, "r_squared")))
        st_local("_es_ct_adj_r2", _es_num_str(_es_json_get(ct_obj, "adj_r_squared")))
        st_local("_es_ct_n_periods", _es_num_str(_es_json_get(ct_obj, "n_periods")))
        st_local("_es_ct_dof", _es_num_str(_es_json_get(ct_obj, "dof")))
        st_local("_es_ct_nw_lag", _es_num_str(_es_json_get(ct_obj, "newey_west_lag")))
        ct_b  = _es_json_num_row(_es_json_get(ct_obj, "coefficients"))
        ct_se = _es_json_num_row(_es_json_get(ct_obj, "std_errors"))
        ct_t  = _es_json_num_row(_es_json_get(ct_obj, "t_stats"))
        st_matrix(m_ct_b, ct_b)
        st_matrix(m_ct_se, ct_se)
        st_matrix(m_ct_t, ct_t)
    }
    else {
        st_local("_es_has_ct", "0")
        st_local("_es_ct_alpha", ".")
        st_local("_es_ct_alpha_se", ".")
        st_local("_es_ct_alpha_t", ".")
        st_local("_es_ct_p", ".")
    }

    st_local("_es_parse_ok", "1")
}

end
