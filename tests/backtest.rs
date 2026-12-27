//! Exercise the real CLI with shared-format fixtures and hand-computed settlements.
use smart_betting_system::{parse_json, JsonValue};
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Output, Stdio};

type Object = BTreeMap<String, JsonValue>;

fn invoke(games: &[String], config: &str) -> Output {
    let input = format!(r#"{{"games":[{}],"config":{{{config}}}}}"#, games.join(","));
    let mut child = Command::new(env!("CARGO_BIN_EXE_smart-betting-system"))
        .arg("backtest")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn report(games: &[String], config: &str) -> Object {
    let out = invoke(games, config);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let JsonValue::Object(root) = parse_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap()
    else {
        panic!("expected a report")
    };
    root
}

fn game(id: usize, start: &str, result: &str) -> String {
    format!(
        r#"{{
        "sport":"tennis","league":"Tour","event_id":"{id}","start_utc":"2024-{start}:00Z",
        "home":"A","away":"B","neutral":true,"home_score":null,"away_score":null,
        "result":"{result}","odds_home":3,"odds_draw":null,"odds_away":1.5,
        "odds_kind":"closing","source":"fixture"
    }}"#
    )
}

fn obj<'a>(map: &'a Object, key: &str) -> &'a Object {
    map[key].as_object().unwrap()
}

fn number(map: &Object, key: &str) -> f64 {
    map[key].as_f64().unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "got {a}, expected {b}");
}

fn homes(games: &[String], config: &str) -> Vec<f64> {
    let settings = format!(r#""include_predictions":true{config}"#);
    report(games, &settings)["predictions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| number(obj(p.as_object().unwrap(), "probs"), "home"))
        .collect()
}

#[test]
fn later_results_cannot_change_earlier_predictions_even_in_unsorted_input() {
    let mut games = [
        game(3, "03-03T12:00", "away"),
        game(1, "03-01T12:00", "home"),
        game(4, "03-04T12:00", "away"),
        game(2, "03-02T12:00", "home"),
    ];
    let before = homes(&games, "");
    games[0] = game(3, "03-03T12:00", "home");
    let after = homes(&games, "");
    assert_eq!(&before[..3], &after[..3]);
    assert!(before[3] < after[3]);
    assert_eq!(before[0], 0.5);
    assert!(before[2] > before[1] && before[1] > 0.5);
}

#[test]
fn a_date_only_row_freezes_the_whole_day_including_known_times_and_warmup() {
    let games = [
        game(1, "02-29T00:00", "home").replace(r#""neutral""#, r#""time_known":false,"neutral""#),
        game(2, "02-29T08:00", "home"),
        game(3, "02-29T15:00", "home"),
        game(4, "03-01T00:00", "away"),
    ];
    let p = homes(&games, "");
    assert_eq!(&p[..3], &[0.5; 3]);
    assert!(p[3] > 0.5);
    assert_eq!(homes(&games, r#","warmup_games":1"#), vec![p[3]]);
    assert!(homes(&games[1..], "")[1] > 0.5);
}

#[test]
fn simultaneous_stakes_share_the_opening_balance_and_settle_once() {
    let games = [
        game(1, "01-01T11:00", "away"),
        game(2, "01-01T11:00", "home"),
    ];
    let root = report(&games, "");
    let s = obj(&root, "overall");
    assert_eq!(root["mode"].as_str().unwrap(), "virtual_only");
    close(number(s, "bets"), 2.0);
    close(number(s, "staked"), 100.0);
    close(number(s, "profit"), 50.0);
    close(number(s, "roi"), 0.5);
    close(number(s, "max_drawdown"), 0.0);
    assert_eq!(s["roi_ci95"], JsonValue::Null);
    close(number(obj(s, "model"), "brier_score"), 0.5);
    close(number(obj(s, "market"), "brier_score"), 5.0 / 9.0);
    close(number(obj(s, "market"), "log_loss"), (4.5_f64).ln() / 2.0);
}

#[test]
fn missing_prices_still_score_and_partial_markets_never_fund_bets() {
    let missing = game(1, "01-01T11:00", "home")
        .replace("odds_home\":3", "odds_home\":null")
        .replace("odds_away\":1.5", "odds_away\":null");
    let partial = game(2, "01-02T11:00", "home").replace("odds_home\":3", "odds_home\":null");
    let pending = game(3, "01-03T11:00", "home").replace(r#""result":"home""#, r#""result":null"#);
    let mut games = vec![missing, partial, pending];
    let root = report(&games, "");
    let s = obj(&root, "overall");
    close(number(s, "games"), 3.);
    close(number(s, "predicted"), 2.);
    close(number(s, "bets"), 0.);
    for key in ["staked", "profit", "roi", "roi_ci95", "max_drawdown"] {
        assert_eq!(s[key], JsonValue::Null);
    }
    assert!(number(obj(s, "model"), "log_loss") < std::f64::consts::LN_2);
    assert_eq!(obj(s, "market")["log_loss"], JsonValue::Null);
    games.push(game(4, "01-04T11:00", "away"));
    let root = report(&games, r#""min_edge":1"#);
    let s = obj(&root, "overall");
    close(number(s, "bets"), 0.);
    close(number(obj(s, "model"), "games"), 3.);
    close(number(obj(s, "model_with_odds"), "games"), 1.);
    close(number(obj(s, "market"), "games"), 1.);
    close(number(obj(s, "market"), "log_loss"), 1.5_f64.ln());
    assert!(number(obj(s, "model_with_odds"), "log_loss") > std::f64::consts::LN_2);
}

#[test]
fn soccer_draw_is_a_real_third_outcome_and_two_way_ties_are_void() {
    let soccer = game(1, "01-01T11:00", "draw")
        .replace("tennis", "soccer")
        .replace("odds_draw\":null", "odds_draw\":5")
        .replace("odds_home\":3", "odds_home\":2");
    let root = report(&[soccer, game(2, "01-01T11:00", "draw")], "");
    let sports = obj(&root, "by_sport");
    let s = obj(sports, "soccer");
    close(number(obj(s, "model"), "log_loss"), 4.0_f64.ln());
    close(number(obj(s, "model"), "brier_score"), 0.84375);
    close(number(obj(s, "market"), "log_loss"), (41.0_f64 / 6.0).ln());
    close(number(s, "bets"), 1.);
    close(number(s, "roi"), 4.);
    let tennis = obj(sports, "tennis");
    close(number(tennis, "bets"), 0.);
    close(number(tennis, "void_draws"), 1.);
    assert_eq!(obj(tennis, "model")["log_loss"], JsonValue::Null);
}

#[test]
fn all_sports_and_leagues_keep_separate_ratings_and_warmup_counts() {
    let mut games = Vec::new();
    for (id, sport) in [
        "soccer",
        "basketball",
        "american_football",
        "ice_hockey",
        "baseball",
        "tennis",
        "cricket",
    ]
    .iter()
    .enumerate()
    {
        games.push(game(id, "01-01T11:00", "home").replace("tennis", sport));
        games.push(game(id + 10, "01-02T11:00", "away").replace("tennis", sport));
    }
    games.push(game(30, "01-03T11:00", "home").replace("Tour", "Other"));
    let root = report(&games, r#""warmup_games":1"#);
    assert_eq!(obj(&root, "by_sport").len(), 7);
    for s in obj(&root, "by_sport").values() {
        close(number(s.as_object().unwrap(), "predicted"), 1.);
    }
    close(number(obj(&root, "overall"), "predicted"), 7.);
}

#[test]
fn margin_neutrality_and_season_gap_affect_only_the_intended_ratings() {
    let first = game(1, "01-01T00:00", "home")
        .replace("tennis", "basketball")
        .replace("home_score\":null", "home_score\":120")
        .replace("away_score\":null", "away_score\":90");
    let second = game(2, "06-01T00:00", "away").replace("tennis", "basketball");
    let hosted = first.replace("neutral\":true", "neutral\":false");
    assert!(homes(&[hosted], "")[0] > 0.5);
    let games = [first, second];
    let plain = homes(&games, r#","margin_scaling":false,"season_regression":0"#);
    let scaled = homes(&games, r#","margin_scaling":true,"season_regression":0"#);
    let regressed = homes(&games, r#","margin_scaling":false,"season_regression":1"#);
    assert_eq!(plain[0], 0.5);
    assert!(scaled[1] > plain[1] && plain[1] > 0.5);
    assert_eq!(regressed[1], 0.5);
}

#[test]
fn simultaneous_losses_cannot_overdraw_the_virtual_balance() {
    let games: Vec<_> = (0..10).map(|i| game(i, "01-01T00:00", "away")).collect();
    let root = report(&games, r#""max_stake_pct":0.25,"kelly_fraction":1"#);
    let s = obj(&root, "overall");
    close(number(s, "staked"), 1000.);
    close(number(s, "profit"), -1000.);
    close(number(s, "max_drawdown"), 1.);
}

#[test]
fn bootstrap_is_repeatable_and_resamples_settlement_groups() {
    let games = [
        game(1, "01-01T00:00", "away"),
        game(2, "01-02T00:00", "home"),
    ];
    let config = r#""bootstrap_seed":18446744073709551615"#;
    let root = report(&games, config);
    assert_eq!(root, report(&games, config));
    let s = obj(&root, "overall");
    let ci = s["roi_ci95"].as_array().unwrap();
    close(ci[0].as_f64().unwrap(), -1.);
    close(ci[1].as_f64().unwrap(), 2.);
    close(number(s, "max_drawdown"), 0.05);
    assert_eq!(obj(obj(&root, "by_sport"), "tennis"), s);
}

#[test]
fn rejects_real_money_invalid_limits_bad_dates_and_duplicates() {
    for (config, message) in [
        (r#""mode":"real_money""#, "simulation-only"),
        (r#""mode":"live""#, "simulation-only"),
        (r#""kelly_fraction":0"#, "kelly_fraction"),
        (r#""max_stake_pct":0.26"#, "max_stake_pct"),
        (r#""initial_bankroll":0"#, "initial_bankroll"),
        (r#""min_edge":-1"#, "min_edge"),
        (r#""season_regression":1.1"#, "season_regression"),
    ] {
        let out = invoke(&[], config);
        assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains(message));
    }
    let g = game(1, "01-01T00:00", "home");
    for invalid in [
        vec![game(1, "02-30T11:00", "away")],
        vec![g.clone(), g.clone()],
        vec![g.replace("tennis", "rugby")],
        vec![g.replace("odds_home\":3", "odds_home\":1")],
        vec![g.replace("odds_home\":3", "odds_home\":1e308")],
    ] {
        assert!(!invoke(&invalid, "").status.success());
    }
}

#[test]
fn a_full_bankroll_loss_cannot_leave_dust_to_fund_another_bet() {
    for (count, cap) in [(10, 0.1), (20, 0.05), (22, 0.05), (100, 0.05)] {
        let mut games: Vec<_> = (0..count).map(|i| game(i, "01-01T00:00", "away")).collect();
        games.push(game(count, "01-02T00:00", "home").replace("Tour", "Other"));
        let config = format!(r#""kelly_fraction":1,"max_stake_pct":{cap}"#);
        let root = report(&games, &config);
        let s = obj(&root, "overall");
        assert_eq!(number(s, "bets"), count as f64);
        assert_eq!(number(s, "staked"), 1000.);
        assert_eq!(number(s, "profit"), -1000.);
        assert_eq!(number(s, "max_drawdown"), 1.);
    }
}

#[test]
fn duplicate_config_keys_cannot_hide_a_non_virtual_mode() {
    let out = invoke(&[], r#""mode":"live","mode":"virtual_only""#);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("duplicate"));
}

#[test]
fn portfolio_compounds_across_sports_but_their_ratings_and_standalone_banks_do_not() {
    let games = [
        game(1, "01-01T00:00", "away"),
        game(2, "01-02T00:00", "home").replace("tennis", "basketball"),
    ];
    assert_eq!(homes(&games, ""), vec![0.5, 0.5]);
    let root = report(&games, "");
    let sports = obj(&root, "by_sport");
    close(number(obj(sports, "tennis"), "staked"), 50.);
    close(number(obj(sports, "basketball"), "staked"), 50.);
    let combined = obj(&root, "overall");
    close(number(combined, "staked"), 97.5);
    close(number(combined, "profit"), 45.);
    close(number(combined, "roi"), 45. / 97.5);
}

#[test]
fn market_strips_two_way_vig_and_kelly_uses_the_offered_price() {
    // Implied probabilities 1/3 and 5/6 normalize to 2/7 and 5/7.
    let games = [game(1, "01-01T00:00", "away").replace("odds_away\":1.5", "odds_away\":1.2")];
    let root = report(
        &games,
        r#""min_edge":0.5,"kelly_fraction":0.1,"initial_bankroll":400"#,
    );
    let s = obj(&root, "overall");
    close(number(obj(s, "market"), "log_loss"), (7.0_f64 / 5.0).ln());
    close(number(obj(s, "market"), "brier_score"), 8. / 49.);
    close(number(s, "staked"), 10.);
    close(number(s, "profit"), -10.);
}

#[test]
fn bootstrap_preserves_within_group_offsets_and_uses_the_seed() {
    let mut games = Vec::new();
    for day in 1..=12 {
        let when = format!("02-{day:02}T12:00");
        games.push(game(day * 2, &when, "home"));
        games.push(game(day * 2 + 1, &when, "away"));
    }
    let equal = report(&games, "");
    for endpoint in obj(&equal, "overall")["roi_ci95"].as_array().unwrap() {
        close(endpoint.as_f64().unwrap(), 0.5);
    }
    for (index, g) in games.iter_mut().step_by(2).enumerate() {
        *g = g.replace("odds_home\":3", &format!("odds_home\":{}", 3 + index));
    }
    let a = report(&games, r#""bootstrap_seed":0"#);
    let b = report(&games, r#""bootstrap_seed":321"#);
    assert_ne!(
        obj(&a, "overall")["roi_ci95"],
        obj(&b, "overall")["roi_ci95"]
    );
    assert_eq!(a, report(&games, r#""bootstrap_seed":0"#));
}

#[test]
fn resampling_the_same_large_win_twice_preserves_finite_roi() {
    let games = [
        game(1, "01-01T00:00", "home").replace("odds_home\":3", "odds_home\":31"),
        game(2, "01-02T00:00", "away"),
    ];
    // Both settlements fit in f64. Adding the first profit to itself would overflow.
    let root = report(&games, r#""initial_bankroll":7e307"#);
    let ci = obj(&root, "overall")["roi_ci95"].as_array().unwrap();
    close(ci[0].as_f64().unwrap(), -1.);
    close(ci[1].as_f64().unwrap(), 30.);
}
