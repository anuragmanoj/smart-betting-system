//! Local stdin/stdout JSON CLI for simulation-only sports forecasting.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::process::ExitCode;
use std::time::Instant;

use smart_betting_system::dixon_coles::{
    fit_dixon_coles, predict_fixtures, DEFAULT_MAX_GOALS, MAX_GOALS,
};
use smart_betting_system::json_io::{
    decode_fit_config, decode_fixtures, decode_matches, decode_params, decode_sim_config,
    decode_sim_events, encode_fit_result, encode_probs, encode_sim_summary, parse_json,
    parse_json_within, JsonValue, MAX_BACKTEST_BYTES, MAX_BACKTEST_NODES, MAX_JSON_BYTES,
};

fn read_stdin_bounded(limit_bytes: usize) -> Result<String, String> {
    let mut buf = Vec::new();
    let stdin = io::stdin();
    let mut handle = stdin.lock().take((limit_bytes as u64) + 1);
    handle
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading stdin: {e}"))?;
    if buf.len() > limit_bytes {
        return Err(format!("stdin exceeds safety limit of {limit_bytes} bytes"));
    }
    String::from_utf8(buf).map_err(|e| format!("stdin must be valid UTF-8: {e}"))
}

fn run_fit(input: &str) -> Result<String, String> {
    let root = parse_json(input).map_err(|e| e.to_string())?;
    let obj = root.as_object().map_err(|e| e.to_string())?;
    let matches_val = obj
        .get("matches")
        .ok_or_else(|| "missing required field 'matches'".to_owned())?;
    let matches = decode_matches(matches_val).map_err(|e| e.to_string())?;
    let cfg = decode_fit_config(obj.get("config")).map_err(|e| e.to_string())?;

    let start = Instant::now();
    let res = fit_dixon_coles(&matches, cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    encode_fit_result(&res, elapsed_ms)
        .to_json_string()
        .map_err(|e| e.to_string())
}

fn run_predict(input: &str) -> Result<String, String> {
    let root = parse_json(input).map_err(|e| e.to_string())?;
    let obj = root.as_object().map_err(|e| e.to_string())?;
    let params_val = obj
        .get("params")
        .ok_or_else(|| "missing required field 'params'".to_owned())?;
    let fixtures_val = obj
        .get("fixtures")
        .ok_or_else(|| "missing required field 'fixtures'".to_owned())?;
    let params = decode_params(params_val).map_err(|e| e.to_string())?;
    let fixtures = decode_fixtures(fixtures_val).map_err(|e| e.to_string())?;
    let max_goals = match obj.get("max_goals") {
        Some(v) => {
            let n = v.as_u64().map_err(|e| e.to_string())?;
            let g = usize::try_from(n).map_err(|_| "max_goals overflows usize".to_owned())?;
            if g == 0 || g > MAX_GOALS {
                return Err(format!("max_goals must be in 1..={MAX_GOALS}, got {g}"));
            }
            g
        }
        None => DEFAULT_MAX_GOALS,
    };

    let start = Instant::now();
    let preds = predict_fixtures(&params, &fixtures, max_goals).map_err(|e| e.to_string())?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let mut out = BTreeMap::new();
    out.insert(
        "predictions".to_owned(),
        JsonValue::Array(preds.iter().map(encode_probs).collect()),
    );
    out.insert("elapsed_ms".to_owned(), JsonValue::Number(elapsed_ms));
    JsonValue::Object(out)
        .to_json_string()
        .map_err(|e| e.to_string())
}

fn run_simulate(input: &str) -> Result<String, String> {
    let root = parse_json(input).map_err(|e| e.to_string())?;
    let obj = root.as_object().map_err(|e| e.to_string())?;
    let cfg_val = obj
        .get("config")
        .ok_or_else(|| "missing required field 'config'".to_owned())?;
    let events_val = obj
        .get("events")
        .ok_or_else(|| "missing required field 'events'".to_owned())?;
    let cfg = decode_sim_config(cfg_val).map_err(|e| e.to_string())?;
    let events = decode_sim_events(events_val).map_err(|e| e.to_string())?;

    let start = Instant::now();
    let summary =
        smart_betting_system::kelly::simulate_bankroll(&events, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    encode_sim_summary(&summary, elapsed_ms)
        .to_json_string()
        .map_err(|e| e.to_string())
}

fn run(args: &[String]) -> Result<String, String> {
    let cmd = args
        .get(1)
        .map(String::as_str)
        .ok_or_else(|| "usage: smart-betting-system <fit|predict|simulate|backtest>".to_owned())?;
    if args.len() > 2 {
        return Err("unexpected extra arguments; pass JSON payload on stdin".to_owned());
    }
    let input = read_stdin_bounded(if cmd == "backtest" {
        MAX_BACKTEST_BYTES
    } else {
        MAX_JSON_BYTES
    })?;
    match cmd {
        "fit" => run_fit(&input),
        "predict" => run_predict(&input),
        "simulate" => run_simulate(&input),
        "backtest" => parse_json_within(&input, MAX_BACKTEST_BYTES, MAX_BACKTEST_NODES)
            .and_then(|value| smart_betting_system::backtest::run(&value))
            .and_then(|report| report.to_json_string())
            .map_err(|e| e.to_string()),
        other => Err(format!(
            "unknown subcommand '{other}' (expected fit, predict, simulate, or backtest)"
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(json_out) => {
            let mut stdout = io::stdout().lock();
            if writeln!(stdout, "{json_out}").is_err() {
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Err(msg) => {
            let mut err_map = BTreeMap::new();
            err_map.insert("error".to_owned(), JsonValue::String(msg));
            let rendered = JsonValue::Object(err_map)
                .to_json_string()
                .unwrap_or_else(|_| "{\"error\":\"encoding failure\"}".to_owned());
            let _ = writeln!(io::stderr(), "{rendered}");
            ExitCode::FAILURE
        }
    }
}
