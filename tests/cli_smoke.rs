//! End-to-end CLI smoke and safety-rejection tests.

use std::io::Write;
use std::process::{Command, Stdio};

use smart_betting_system::json_io::parse_json;

const BIN: &str = env!("CARGO_BIN_EXE_smart-betting-system");

fn run_cli(subcmd: &str, stdin_json: &str) -> (bool, String, String) {
    let mut child = Command::new(BIN)
        .arg(subcmd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn binary");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_json.as_bytes())
        .expect("failed writing stdin");
    let out = child.wait_with_output().expect("failed waiting for binary");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn cli_fit_predict_simulate_roundtrip() {
    let fit_payload = r#"{
        "matches": [
            {"home":0,"away":1,"home_goals":2,"away_goals":0,"days_ago":10},
            {"home":1,"away":0,"home_goals":1,"away_goals":1,"days_ago":7},
            {"home":0,"away":2,"home_goals":1,"away_goals":0,"days_ago":5},
            {"home":2,"away":0,"home_goals":0,"away_goals":1,"days_ago":4},
            {"home":1,"away":2,"home_goals":2,"away_goals":1,"days_ago":2},
            {"home":2,"away":1,"home_goals":0,"away_goals":0,"days_ago":1}
        ],
        "config": {"xi": 0.001, "l2_reg": 0.01, "max_iter": 100, "tol": 1e-6}
    }"#;
    let (ok, stdout, stderr) = run_cli("fit", fit_payload);
    assert!(ok, "fit failed: {stderr}");
    let fit_json = parse_json(&stdout).unwrap();
    let params_json = fit_json
        .as_object()
        .unwrap()
        .get("params")
        .unwrap()
        .to_json_string()
        .unwrap();

    let pred_payload = format!(
        r#"{{"params":{params_json},"fixtures":[{{"home":0,"away":1}},{{"home":9,"away":10}}],"max_goals":10}}"#
    );
    let (ok, stdout, stderr) = run_cli("predict", &pred_payload);
    assert!(ok, "predict failed: {stderr}");
    let pred_json = parse_json(&stdout).unwrap();
    let preds = pred_json
        .as_object()
        .unwrap()
        .get("predictions")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(preds.len(), 2);

    let sim_payload = r#"{
            "config": {"mode":"virtual_only","kelly_fraction":0.25,"max_stake_pct":0.05,"initial_bankroll":1000},
            "events": [
                {"probs":{"home":0.7,"draw":0.2,"away":0.1},"odds":{"home":2.5,"draw":5.0,"away":10.0},"outcome":"home","devig":"shin"}
            ]
        }"#;
    let (ok, stdout, stderr) = run_cli("simulate", sim_payload);
    assert!(ok, "simulate failed: {stderr}");
    let sim_json = parse_json(&stdout).unwrap();
    let obj = sim_json.as_object().unwrap();
    assert_eq!(obj.get("mode").unwrap().as_str().unwrap(), "virtual_only");
    // Raw Kelly = (0.7*2.5 - 1)/1.5 = 0.5; 0.25 * 0.5 = 0.125 capped at 0.05 -> stake = 50, win = 75.
    let final_bankroll = obj.get("final_bankroll").unwrap().as_f64().unwrap();
    assert!(
        (final_bankroll - 1075.0).abs() < 1e-9,
        "got {final_bankroll}"
    );
    assert_eq!(obj.get("bets_placed").unwrap().as_u64().unwrap(), 1);
    let first_obj = preds[0].as_object().unwrap();
    let p_sum = first_obj.get("home").unwrap().as_f64().unwrap()
        + first_obj.get("draw").unwrap().as_f64().unwrap()
        + first_obj.get("away").unwrap().as_f64().unwrap();
    assert!((p_sum - 1.0).abs() < 1e-9);
}

#[test]
fn cli_rejects_live_mode_malformed_json_and_unknown_cmd() {
    let live_payload = r#"{
        "config": {"mode":"real_money","kelly_fraction":0.25,"max_stake_pct":0.05,"initial_bankroll":1000},
        "events": []
    }"#;
    let (ok, _, stderr) = run_cli("simulate", live_payload);
    assert!(!ok);
    assert!(stderr.contains("simulation-only"));

    let fair_payload = r#"{
        "config": {"mode":"virtual_only","kelly_fraction":0.25,"max_stake_pct":0.05,"initial_bankroll":1000},
        "events": [
            {"probs":{"home":0.7,"draw":0.2,"away":0.1},"odds":{"home":2.5,"draw":5.0,"away":10.0},
             "odds_kind":"fair","outcome":"home"}
        ]
    }"#;
    let (ok, _, stderr) = run_cli("simulate", fair_payload);
    assert!(!ok);
    assert!(stderr.contains("margin-free"));

    let (ok, _, stderr) = run_cli("fit", "{not json");
    assert!(!ok);
    assert!(stderr.contains("json error"));

    let (ok, _, stderr) = run_cli("trade", "{}");
    assert!(!ok);
    assert!(stderr.contains("unknown subcommand"));
}

#[test]
fn only_the_backtest_reads_more_than_the_common_limit() {
    let padding = " ".repeat(smart_betting_system::MAX_JSON_BYTES);
    let (ok, stdout, stderr) = run_cli("backtest", &format!(r#"{padding}{{"games":[]}}"#));
    assert!(ok, "{stderr}");
    assert!(stdout.contains("by_sport"));
    for command in ["fit", "predict", "simulate"] {
        let (ok, _, stderr) = run_cli(command, &format!("{padding} "));
        assert!(!ok && stderr.contains("limit"), "{command}: {stderr}");
    }
}
