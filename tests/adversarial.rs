//! Deterministic adversarial, malformed-input, and safety-invariant stress tests.

use std::io::Write;
use std::process::{Command, Stdio};

use smart_betting_system::dixon_coles::{
    fit_dixon_coles, predict_fixtures, tau_correction, FitConfig, MAX_FIT_ITER, MAX_GOALS,
    MAX_TEAMS, MIN_TAU,
};
use smart_betting_system::domain::{
    DixonColesParams, ExecutionMode, Fixture, MarketOdds, Match, Outcome, OutcomeProbs, SimConfig,
    TeamId, MAX_ALLOWED_STAKE_PCT,
};
use smart_betting_system::json_io::{
    decode_fixtures, decode_params, parse_json, JsonValue, MAX_DECODE_ITEMS, MAX_JSON_DEPTH,
    MAX_JSON_NODES,
};
use smart_betting_system::kelly::{devig_shin, simulate_bankroll, DevigMethod, SimEvent};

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
fn rejects_deep_json_nesting_and_oversized_bounds() {
    let deep_arr = "[".repeat(MAX_JSON_DEPTH + 1) + &"]".repeat(MAX_JSON_DEPTH + 1);
    assert!(parse_json(&deep_arr).is_err());

    let deep_obj = "{\"a\":".repeat(MAX_JSON_DEPTH + 1) + "0" + &"}".repeat(MAX_JSON_DEPTH + 1);
    assert!(parse_json(&deep_obj).is_err());

    let params = DixonColesParams {
        attack: vec![0.1, -0.1],
        defense: vec![-0.1, 0.1],
        home_adv: 0.2,
        rho: -0.05,
    };
    let fixture = Fixture {
        home: TeamId(0),
        away: TeamId(1),
    };
    for bad_goals in [0, MAX_GOALS + 1, 1_000_000, usize::MAX] {
        assert!(predict_fixtures(&params, &[], bad_goals).is_err());
        assert!(predict_fixtures(&params, &[fixture], bad_goals).is_err());
    }

    for payload in [
        r#"{"params":{"attack":[0.1,-0.1],"defense":[-0.1,0.1],"home_adv":0.2,"rho":0.0},"fixtures":[],"max_goals":18446744073709551615}"#,
        r#"{"params":{"attack":[0.1,-0.1],"defense":[-0.1,0.1],"home_adv":0.2,"rho":0.0},"fixtures":[{"home":0,"away":1}],"max_goals":1000000}"#,
        r#"{"params":{"attack":[0.1,-0.1],"defense":[-0.1,0.1],"home_adv":0.2,"rho":0.0},"fixtures":[],"max_goals":0}"#,
    ] {
        let (ok, _, stderr) = run_cli("predict", payload);
        assert!(!ok, "expected predict rejection for {payload}");
        assert!(stderr.contains("max_goals"));
    }

    let bad_iter_cfg = FitConfig {
        max_iter: MAX_FIT_ITER + 1,
        ..FitConfig::default()
    };
    assert!(bad_iter_cfg.validate().is_err());
    let sample_match = [Match {
        home: TeamId(0),
        away: TeamId(1),
        home_goals: 1,
        away_goals: 0,
        days_ago: 1.0,
    }];
    assert!(fit_dixon_coles(&sample_match, bad_iter_cfg).is_err());

    let huge_params = DixonColesParams {
        attack: vec![0.0; MAX_TEAMS + 1],
        defense: vec![0.0; MAX_TEAMS + 1],
        home_adv: 0.0,
        rho: 0.0,
    };
    assert!(huge_params.validate().is_err());

    let oversized_fixtures = JsonValue::Array(vec![JsonValue::Null; MAX_DECODE_ITEMS + 1]);
    assert!(decode_fixtures(&oversized_fixtures).is_err());

    // Pre-decode team cap rejection for 1,025-team params JSON.
    let mut team_map = std::collections::BTreeMap::new();
    team_map.insert(
        "attack".to_owned(),
        JsonValue::Array(vec![JsonValue::Number(0.0); MAX_TEAMS + 1]),
    );
    team_map.insert(
        "defense".to_owned(),
        JsonValue::Array(vec![JsonValue::Number(0.0); MAX_TEAMS + 1]),
    );
    team_map.insert("home_adv".to_owned(), JsonValue::Number(0.0));
    team_map.insert("rho".to_owned(), JsonValue::Number(0.0));
    assert!(decode_params(&JsonValue::Object(team_map)).is_err());

    // Cumulative JSON node budget stops compact array allocation bombs during parse.
    let mut compact_bomb = String::with_capacity(MAX_JSON_NODES * 2 + 4);
    compact_bomb.push('[');
    for i in 0..MAX_JSON_NODES {
        if i > 0 {
            compact_bomb.push(',');
        }
        compact_bomb.push('0');
    }
    compact_bomb.push(']');
    assert!(parse_json(&compact_bomb).is_err());
}

#[test]
fn tau_and_devig_shin_handle_extreme_and_non_finite_inputs() {
    let cases = [
        (0, 0, f64::NAN, 1.0, 0.5),
        (0, 0, f64::INFINITY, 1.0, 0.5),
        (1, 0, 1.0, f64::NEG_INFINITY, 0.5),
        (0, 1, f64::MAX, 1.0, -0.9),
        (1, 1, 1.0, 1.0, 2.0),
        (1, 1, 1.0, 1.0, f64::NAN),
    ];
    for (x, y, lam, mu, rho) in cases {
        let t = tau_correction(x, y, lam, mu, rho);
        assert!(t.is_finite() && t >= MIN_TAU, "bad tau={t}");
    }

    let extreme_markets = [
        MarketOdds {
            home: 1.01,
            draw: 1.01,
            away: 1.01,
        },
        MarketOdds {
            home: 3.0,
            draw: 3.0,
            away: 3.0,
        },
        MarketOdds {
            home: 1.0001,
            draw: 1.0001,
            away: 1e300,
        },
    ];
    for odds in extreme_markets {
        let (probs, z) = devig_shin(&odds).unwrap();
        assert!(probs.validate(1e-9).is_ok());
        assert!(z.is_finite() && (0.0..=1.0).contains(&z));
    }

    for bad in [
        MarketOdds {
            home: f64::NAN,
            draw: 2.0,
            away: 3.0,
        },
        MarketOdds {
            home: f64::INFINITY,
            draw: 2.0,
            away: 3.0,
        },
        MarketOdds {
            home: 1.0,
            draw: 2.0,
            away: 3.0,
        },
    ] {
        assert!(devig_shin(&bad).is_err());
    }
}

#[test]
fn simulation_only_zero_bankroll_and_u64_precision_boundaries() {
    for mode in ["live", "real", "production", "real_money", "broker"] {
        assert!(ExecutionMode::parse(mode).is_err());
        let payload = format!(
            r#"{{"config":{{"mode":"{mode}","kelly_fraction":0.25,"max_stake_pct":0.05,"initial_bankroll":1000}},"events":[]}}"#
        );
        let (ok, _, stderr) = run_cli("simulate", &payload);
        assert!(!ok);
        assert!(stderr.contains("simulation-only"));
    }

    let cfg = SimConfig::virtual_default(1000.0);
    assert!(cfg.validate_stake(0.0, 0.0).is_ok());
    assert!(cfg.validate_stake(1e-13, 0.0).is_err());
    assert!(cfg.validate_stake(1e-12, 0.0).is_err());

    for bad_u64 in [
        JsonValue::Number(9_007_199_254_740_992.0),
        JsonValue::Number(-1.0),
        JsonValue::Number(1.5),
        JsonValue::Number(f64::NAN),
        JsonValue::Number(f64::INFINITY),
    ] {
        assert!(bad_u64.as_u64().is_err());
    }

    // Stress virtual bankroll cap invariant across 200 adversarial events.
    let stress_cfg = SimConfig {
        mode: ExecutionMode::VirtualOnly,
        kelly_fraction: 1.0,
        max_stake_pct: MAX_ALLOWED_STAKE_PCT,
        initial_bankroll: 1000.0,
    };
    let events: Vec<SimEvent> = (0..200)
        .map(|i| SimEvent {
            model_probs: OutcomeProbs {
                home: 0.90,
                draw: 0.05,
                away: 0.05,
            },
            odds: MarketOdds {
                home: 5.0,
                draw: 20.0,
                away: 20.0,
            },
            outcome: if i % 7 == 0 {
                Outcome::Home
            } else {
                Outcome::Away
            },
            devig: if i % 2 == 0 {
                DevigMethod::Shin
            } else {
                DevigMethod::Multiplicative
            },
        })
        .collect();
    let summary = simulate_bankroll(&events, &stress_cfg).unwrap();
    let mut running = stress_cfg.initial_bankroll;
    for step in &summary.steps {
        assert!(step.total_stake <= running * stress_cfg.max_stake_pct * (1.0 + 1e-12));
        assert!(step.bankroll_after.is_finite() && step.bankroll_after >= 0.0);
        running = step.bankroll_after;
    }
}

#[test]
fn malformed_json_corpus_never_panics() {
    let corpus = [
        "",
        " ",
        "{",
        "[",
        "null null",
        "01",
        "-",
        "1.",
        "1e",
        "1e+",
        "NaN",
        "Infinity",
        r#""unterminated"#,
        r#""\x41""#,
        r#""\u123""#,
        r#""\uD800""#,
        r#""\uDC00""#,
        r#""\uD800\u0041""#,
        "\"\n\"",
        r#"{"a":1,}"#,
        r#"[1,2,]"#,
        r#"{1:2}"#,
    ];
    for raw in corpus {
        assert!(parse_json(raw).is_err(), "unexpected Ok for {raw:?}");
    }
}
