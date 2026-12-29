//! Exercise the real CLI with shared-format fixtures and hand-computed settlements.
use smart_betting_system::backtest::{starting_settings, Sport, Training};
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

/// The rough tennis settings plus `changes`, so tuning the built-in ones moves no test.
fn rough(changes: &str) -> String {
    let fields = |text: &str| match parse_json(text).unwrap() {
        JsonValue::Object(fields) => fields,
        _ => panic!("expected settings"),
    };
    let mut all = fields(r#"{"price":[0,1],"activity":[0,45]}"#);
    let start = starting_settings(Sport::Tennis).into_iter();
    all.extend(start.map(|(name, value)| (name.to_owned(), value)));
    all.extend(fields(&format!("{{{changes}}}")));
    let all = JsonValue::Object(all).to_json_string().unwrap();
    format!(r#","model":"ratings","ratings":{{"tennis":{all}}}"#)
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
fn a_date_only_result_waits_for_the_end_of_its_day_and_holds_back_no_other() {
    let games = [
        with_fields(game(1, "02-29T00:00", "home"), r#""time_known":false"#),
        game(2, "02-29T08:00", "home"),
        game(3, "02-29T15:00", "home"),
        game(4, "03-01T00:00", "away"),
    ];
    let p = homes(&games, "");
    assert_eq!(&p[..2], &[0.5; 2]);
    assert!(p[2] > 0.5 && p[3] > p[2]);
    assert_eq!(p[2], homes(&games[1..], "")[1]);
    assert_eq!(homes(&games, r#","warmup_games":2"#), vec![p[3]]);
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
        vec![with_fields(
            game(1, "01-01T23:00", "home"),
            r#""time_known":false"#,
        )],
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
        close(number(s, "staked"), 1000.);
        close(number(s, "profit"), -1000.);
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

fn with_fields(row: String, fields: &str) -> String {
    format!("{},{fields}}}", row.strip_suffix('}').unwrap())
}

fn prediction(root: &Object, index: usize) -> &Object {
    root["predictions"].as_array().unwrap()[index]
        .as_object()
        .unwrap()
}

#[test]
fn legacy_reports_keep_their_shape_and_ignore_unknown_game_fields() {
    let row = game(1, "01-01T12:00", "home");
    let config = r#""include_predictions":true"#;
    let baseline = invoke(std::slice::from_ref(&row), config);
    let extra = with_fields(row, r#""future_field":{"value":1}"#);
    let root = report(std::slice::from_ref(&extra), config);
    assert_eq!(baseline.stdout, invoke(&[extra], config).stdout);
    assert_eq!(obj(&root, "overall").len(), 12);
    assert_eq!(prediction(&root, 0).len(), 3);
}

#[test]
fn fair_prices_score_the_market_but_cannot_fund_a_bet() {
    let fair = game(1, "01-01T12:00", "home").replace("closing", "fair");
    let root = report(&[fair], r#""model":"ratings","report_blend":true"#);
    let s = obj(&root, "overall");
    close(number(obj(s, "market"), "log_loss"), 3_f64.ln());
    close(number(obj(s, "blend"), "games"), 1.);
    close(number(s, "bets"), 0.);
    close(number(obj(s, "flat"), "bets"), 0.);
}

#[test]
fn lag_hides_a_result_until_the_exact_release_time() {
    let rows = [
        game(1, "01-01T12:00", "home"),
        game(2, "01-01T17:29", "away"),
        game(3, "01-01T17:30", "home"),
    ];
    let p = homes(&rows, &format!(r#"{},"result_lag_hours":5.5"#, rough("")));
    assert_eq!(&p[..2], &[0.5, 0.5]);
    assert!(p[2] > 0.5);
    // A date-only game may have begun just before midnight, so its delay starts there.
    let unknown = [
        with_fields(game(1, "01-01T00:00", "home"), r#""time_known":false"#),
        game(2, "01-03T11:59", "away").replace("\"A\"", "\"C\""),
        game(3, "01-03T12:00", "away"),
    ];
    let p = homes(&unknown, &format!(r#"{},"result_lag_hours":36"#, rough("")));
    assert!(p[2] > 0.5);
    let early = [unknown[0].clone(), game(2, "01-03T11:59", "away")];
    let config = format!(r#"{},"result_lag_hours":36"#, rough(""));
    assert_eq!(homes(&early, &config)[1], 0.5);
}

#[test]
fn starter_surface_and_home_strengths_follow_their_own_keys() {
    // A zero team spread isolates the three optional contributions.
    let cfg = r#","model":"ratings","ratings":{
        "tennis":{"team":[0,0,1],"lead":[1,0,1],"surface":[1,0,1],"win_bonus":1,"price":[0,1],"activity":[0,45]},
        "cricket":{"team":[0,0,1],"team_home":[1,0,1],"home":0,"win_bonus":1}
    }"#;
    let first = game(1, "01-01T12:00", "home");
    let next = game(2, "01-02T12:00", "home");
    let after = |a, b| homes(&[a, b], cfg)[1];

    let start = with_fields(first.clone(), r#""home_lead":"X""#);
    let switched = with_fields(next.clone(), r#""away_lead":"X""#);
    assert!(after(start.clone(), switched.clone()) < 0.5);
    close(after(start, switched.replace("Tour", "Other")), 0.5);

    let hard = with_fields(first.clone(), r#""surface":"Indoor Hard""#);
    let outdoor = with_fields(next.clone(), r#""surface":"Outdoor Hard""#);
    assert!(after(hard.clone(), outdoor.clone()) > 0.5);
    close(after(hard, outdoor.replace("Hard", "Clay")), 0.5);

    let hosted = first.replace("tennis", "cricket").replace("true", "false");
    let next = next.replace("tennis", "cricket");
    let home = next.replace("true", "false");
    assert!(after(hosted.clone(), home.clone()) > 0.5);
    close(after(hosted.clone(), home.replace("\"A\"", "\"C\"")), 0.5);
    close(after(hosted, next), 0.5);
}

#[test]
fn excluded_dates_and_levels_still_teach_the_ratings() {
    let rows = [
        with_fields(game(1, "01-01T12:00", "home"), r#""level":"tour""#),
        with_fields(game(2, "01-02T12:00", "home"), r#""level":"itf""#),
        with_fields(game(3, "01-03T12:00", "home"), r#""level":"tour""#),
    ];
    let cfg = r#""model":"ratings","include_predictions":true,"score_from":"2024-01-02","levels":["tour"]"#;
    let root = report(&rows, cfg);
    let s = obj(&root, "overall");
    close(number(s, "games"), 1.);
    close(number(s, "predicted"), 1.);
    close(number(s, "bets"), 1.);
    assert_eq!(root["predictions"].as_array().unwrap().len(), 1);
    let predicted = |r: &Object| number(obj(prediction(r, 0), "probs"), "home");
    for i in 0..2 {
        let mut changed = rows.clone();
        changed[i] = rows[i].replace(r#""result":"home""#, r#""result":"away""#);
        assert!(predicted(&report(&changed, cfg)) < predicted(&root));
    }
}

#[test]
fn blend_refits_use_only_results_from_before_the_period_and_score_from() {
    // Crossing 200 at noon must not change the evening forecast's weights.
    let tour = |id, start, result| with_fields(game(id, start, result), r#""level":"tour""#);
    let mut rows: Vec<_> = (0..199).map(|i| tour(i, "01-16T12:00", "home")).collect();
    rows.extend([
        tour(199, "01-17T12:00", "home"),
        tour(200, "01-17T18:00", "away"),
        tour(201, "01-18T12:00", "home"),
        tour(202, "01-18T14:00", "away"),
    ]);
    // Neither a different sport nor an excluded level may tip the training count to 200.
    rows.push(with_fields(
        game(203, "01-16T12:00", "away").replace("Tour", "Other"),
        r#""level":"itf""#,
    ));
    rows.push(tour(204, "01-16T12:00", "home").replace("tennis", "cricket"));
    let cfg = &format!(
        r#""report_blend":true,"levels":["tour"],"score_from":"2024-01-17","include_predictions":true{}"#,
        rough("")
    );
    let before = report(&rows, cfg);
    rows[201] = tour(201, "01-18T12:00", "away");
    let after = report(&rows, cfg);
    for i in 0..=2 {
        assert_eq!(prediction(&before, i), prediction(&after, i));
    }
    assert_ne!(
        prediction(&before, 3)["probs"],
        prediction(&after, 3)["probs"]
    );
    assert_ne!(
        prediction(&before, 3)["blend"],
        prediction(&after, 3)["blend"]
    );
    close(
        number(obj(prediction(&before, 1), "blend"), "home"),
        1. / 3.,
    );
    // Reference fit on the first 201 rows.
    fn weights(r: &Object) -> &Object {
        obj(obj(obj(r, "by_sport"), "tennis"), "blend_weights")
    }
    assert_eq!(weights(&before), weights(&after));
    close(number(weights(&before), "model"), 0.0006352408620032146);
    close(number(weights(&before), "market"), 0.7815300596704953);
    assert!(!obj(&before, "overall").contains_key("blend_weights"));
}

#[test]
fn flat_stakes_continue_after_a_full_kelly_loss() {
    let mut rows: Vec<_> = (0..10).map(|i| game(i, "01-01T12:00", "away")).collect();
    rows.push(game(10, "01-02T12:00", "home").replace("Tour", "Other"));
    let root = report(
        &rows,
        r#""report_blend":true,"kelly_fraction":1,"max_stake_pct":0.1"#,
    );
    let s = obj(&root, "overall");
    close(number(s, "bets"), 10.);
    let flat = obj(s, "flat");
    close(number(flat, "bets"), 11.);
    close(number(flat, "roi"), -8. / 11.);
    let bounds = flat["roi_ci95"].as_array().unwrap();
    close(bounds[0].as_f64().unwrap(), -1.);
    close(bounds[1].as_f64().unwrap(), 2.);
}

#[test]
fn paired_losses_and_flat_returns_resample_whole_days() {
    let mut rows = vec![];
    for d in 1..=2 {
        for (hour, result) in [(12, "home"), (18, "away")] {
            let id = 100 * d + hour;
            let row = game(id, &format!("01-0{d}T{hour}:00"), result);
            rows.push(row.replace("Tour", &format!("Tour{id}")));
        }
    }
    let root = report(&rows, r#""report_blend":true"#);
    let s = obj(&root, "overall");
    let paired = obj(obj(s, "comparisons"), "model_vs_market");
    let expected = (8_f64 / 9.).ln() / 2.;
    close(number(paired, "mean"), expected);
    for bound in paired["ci95"].as_array().unwrap() {
        close(bound.as_f64().unwrap(), expected);
    }
    for bound in obj(s, "flat")["roi_ci95"].as_array().unwrap() {
        close(bound.as_f64().unwrap(), 0.5);
    }
}

#[test]
fn best_changes_only_the_offer_and_open_also_changes_the_market() {
    let rows = [with_fields(
        game(1, "01-01T12:00", "away"),
        r#""best_home":3.3,"best_away":2.1,"open_home":4,"open_away":1.5"#,
    )];
    for (source, roi) in [("model", -1.), ("market", 1.1), ("blend", 1.1)] {
        let cfg = format!(r#""bet_at":"best","bet_with":"{source}","include_predictions":true"#);
        let root = report(&rows, &cfg);
        let s = obj(&root, "overall");
        close(number(obj(prediction(&root, 0), "market"), "home"), 1. / 3.);
        close(number(s, "roi"), roi);
        assert!(!s.contains_key("closing_value"));
    }
    let root = report(
        &rows,
        r#""bet_at":"open","report_blend":true,"include_predictions":true"#,
    );
    let s = obj(&root, "overall");
    for key in ["market", "recalibrated", "blend"] {
        close(number(obj(prediction(&root, 0), key), "home"), 3. / 11.);
        close(number(obj(s, key), "log_loss"), (11_f64 / 8.).ln());
    }
    let value = obj(s, "closing_value");
    close(number(value, "count"), 1.);
    close(number(value, "mean"), 1. / 3.);
}

#[test]
fn invalid_rating_settings_and_replay_options_are_rejected() {
    for setting in [
        r#""unknown":1"#,
        r#""noise":0"#,
        r#""noise":1e999"#,
        r#""team":[-1,0,1]"#,
        r#""lead":[1,-1,0.5]"#,
        r#""surface":[1,0,1.1]"#,
        r#""league_home":[1,0]"#,
        r#""rested":[1.5,1]"#,
        r#""break_days":0"#,
        r#""power":0"#,
    ] {
        let cfg = format!(r#""model":"ratings","ratings":{{"tennis":{{{setting}}}}}"#);
        assert!(!invoke(&[], &cfg).status.success(), "{setting}");
    }
    for cfg in [
        r#""model":"other""#,
        r#""ratings":{"unknown":{}}"#,
        r#""result_lag_hours":-1"#,
        r#""result_lag_hours":1e16"#,
        r#""score_from":"2024-02-30""#,
        r#""bet_with":"other""#,
        r#""bet_at":"other""#,
    ] {
        assert!(!invoke(&[], cfg).status.success(), "{cfg}");
    }
}

#[test]
fn a_draw_price_in_a_two_way_sport_belongs_to_another_bet() {
    let row = game(1, "01-01T12:00", "home").replace("odds_draw\":null", "odds_draw\":5");
    let row = with_fields(row, r#""open_home":3,"open_draw":5,"open_away":1.5"#);
    for config in [
        "",
        r#""model":"elo""#,
        r#""bet_with":"blend","bet_at":"open""#,
    ] {
        let root = report(std::slice::from_ref(&row), config);
        let s = obj(&root, "overall");
        close(number(obj(s, "market"), "games"), 0.);
        close(number(s, "bets"), 0.);
    }
}

#[test]
fn only_a_price_labelled_closing_gives_a_closing_value() {
    let row = with_fields(
        game(1, "01-01T12:00", "home"),
        r#""open_home":3,"open_away":1.5"#,
    );
    for (kind, count) in [("closing", 1.), ("opening", 0.), ("unknown", 0.)] {
        let root = report(&[row.replace("closing", kind)], r#""bet_at":"open""#);
        let s = obj(&root, "overall");
        close(number(s, "bets"), 1.);
        close(number(obj(s, "closing_value"), "count"), count);
    }
}

#[test]
fn pushes_reserve_exposure() {
    let rows: Vec<_> = (0..5)
        .map(|id| {
            let result = if id == 0 { "draw" } else { "home" };
            let row = game(id, "01-01T12:00", result);
            with_fields(row, r#""best_home":12,"best_away":1.1"#)
        })
        .collect();
    for source in ["blend", "market"] {
        let config = format!(
            r#""bet_with":"{source}","bet_at":"best","kelly_fraction":1,"max_stake_pct":0.25"#
        );
        let root = report(&rows, &config);
        let s = obj(&root, "overall");
        close(number(obj(s, "market"), "log_loss"), 3_f64.ln());
        close(number(obj(s, "blend"), "games"), 4.);
        close(number(s, "staked"), 800.);
        close(number(obj(s, "flat"), "bets"), 4.);
    }
}

#[test]
fn tuning_warms_on_target_dates_and_never_fits_on_check_results() {
    let mut rows: Vec<_> = (1..=8)
        .map(|day| {
            let level = if day == 2 { "itf" } else { "tour" };
            with_fields(
                game(day, &format!("01-{day:02}T12:00"), "home"),
                &format!(r#""level":"{level}""#),
            )
        })
        .collect();
    let prepare = |rows: &[String]| {
        let input = parse_json(&format!(r#"{{"games":[{}]}}"#, rows.join(","))).unwrap();
        Training::new(&input, Sport::Tennis, &["tour"], Some("2024-01-07")).unwrap()
    };
    let data = prepare(&rows);
    let settings = starting_settings(Sport::Tennis);
    let config = format!(r#"{},"levels":["tour"]"#, rough(""));
    let losses: Vec<_> = homes(&rows, &config).iter().map(|p| -p.ln()).collect();
    assert_eq!(losses.len(), 7);
    // First target warms up, four fit, and two are reserved for the check.
    let expected = losses[1..5].iter().sum::<f64>() / 4.;
    close(data.fit_loss(&settings), expected);
    let mut other = settings.clone();
    other.iter_mut().find(|s| s.0 == "noise").unwrap().1 = JsonValue::Number(2.);
    let (games, difference, _) = data.compare(&settings, &other).unwrap();
    assert_eq!(games, 2);
    rows[6] = rows[6].replace(r#""result":"home""#, r#""result":"away""#);
    let changed = prepare(&rows);
    close(changed.fit_loss(&settings), expected);
    assert_ne!(changed.compare(&settings, &other).unwrap().1, difference);
    // Where some games have a price, those without one teach but are not scored.
    let unprice = |row: &mut String| *row = row.replace(r#""odds_home":3"#, r#""odds_home":null"#);
    unprice(&mut rows[3]);
    assert_eq!((data.fit_games(), prepare(&rows).fit_games()), (4, 3));
    rows.iter_mut().for_each(unprice);
    assert_eq!(prepare(&rows).fit_games(), 4);
}

#[test]
fn a_lower_tennis_tour_scored_alone_uses_its_own_built_in_settings() {
    let itf = |id, start| with_fields(game(id, start, "home"), r#""level":"itf""#);
    let games = [itf(1, "01-01T12:00"), itf(2, "01-02T12:00")];
    let forecast = |rest: &str| homes(&games, &format!(r#","model":"ratings","levels":{rest}"#))[1];
    let (alone, mixed) = (forecast(r#"["itf"]"#), forecast(r#"["itf","tour"]"#));
    assert_ne!(alone, mixed);
    close(mixed, homes(&games, r#","model":"ratings""#)[1]);
    // Naming one setting changes only that one.
    let named = r#"["itf"],"ratings":{"tennis":{"slam_scale":1.3}}"#;
    close(forecast(named), alone);
}

#[test]
fn delayed_blend_freezes_the_available_history_when_a_period_starts() {
    let mut rows: Vec<_> = (0..199).map(|i| game(i, "01-17T12:00", "home")).collect();
    rows.push(game(199, "01-17T23:00", "home"));
    rows.push(game(200, "01-18T15:00", "away"));
    let weights = |rows: &[String], lag: u32| {
        let cfg = format!(r#""report_blend":true,"result_lag_hours":{lag}"#);
        let root = report(rows, &cfg);
        obj(obj(&root, "by_sport"), "tennis")["blend_weights"].clone()
    };
    let delayed = weights(&rows, 5);
    let immediate = weights(&rows, 0);
    close(number(delayed.as_object().unwrap(), "market"), 1.);
    rows[199] = game(199, "01-17T23:00", "away");
    assert_eq!(weights(&rows, 5), delayed);
    assert_ne!(weights(&rows, 0), immediate);
    // A result available exactly at midnight is included in the fit.
    rows[199] = game(199, "01-17T19:00", "home");
    assert_eq!(weights(&rows, 5), immediate);
}

#[test]
fn delayed_win_funds_only_later_groups_after_release() {
    let cfg = r#""result_lag_hours":5"#;
    let mut rows = [
        game(1, "01-01T15:00", "home"),
        game(2, "01-01T15:30", "away").replace("Tour", "Other"),
        game(3, "01-01T21:00", "away").replace("Tour", "Third"),
    ];
    let before = report(&rows[..2], cfg);
    let s = obj(&before, "overall");
    close(number(s, "staked"), 50. + 47.5);
    close(number(s, "profit"), 100. - 47.5);
    close(number(s, "max_drawdown"), 47.5 / 1100.);
    for (result, free) in [("home", 1052.5), ("away", 902.5)] {
        rows[0] = game(1, "01-01T15:00", result);
        let root = report(&rows, cfg);
        for s in [obj(&root, "overall"), obj(obj(&root, "by_sport"), "tennis")] {
            close(number(s, "staked"), 97.5 + 0.05 * free);
        }
    }
}

#[test]
fn delayed_groups_cannot_spend_open_stakes_even_on_pushes() {
    let cfg = r#""result_lag_hours":5,"kelly_fraction":1,"max_stake_pct":0.25"#;
    let mut rows = vec![game(1, "01-01T15:00", "draw")];
    rows.extend((2..=6).map(|i| game(i, "01-01T15:30", "away")));
    rows.push(game(7, "01-01T16:00", "home"));
    let root = report(&rows, cfg);
    let s = obj(&root, "overall");
    close(number(s, "bets"), 5.);
    close(number(s, "staked"), 750.);
    close(number(s, "profit"), -750.);
    close(number(s, "max_drawdown"), 0.75);
    assert_eq!(s["roi_ci95"], JsonValue::Null);
    rows.push(game(8, "01-01T20:00", "home").replace("Tour", "Fresh"));
    let root = report(&rows, cfg);
    close(number(obj(&root, "overall"), "staked"), 812.5);
}

#[test]
fn an_unknown_result_moves_no_refit_and_no_earlier_forecast() {
    // The period starts on 01-18. Its first game ends in a win, a tie or not at all.
    let mut rows: Vec<_> = (0..250).map(|i| game(i, "01-10T12:00", "home")).collect();
    rows.push(game(250, "01-18T00:30", "home"));
    rows.push(game(251, "01-18T02:00", "away"));
    rows.push(game(252, "01-19T12:00", "away"));
    rows.push(game(253, "01-20T12:00", "home"));
    let config = r#""result_lag_hours":36,"report_blend":true,"include_predictions":true"#;
    let base = report(&rows, config);
    for result in [r#""draw""#, r#""away""#, "null"] {
        rows[250] = game(250, "01-18T00:30", "?").replace(r#""?""#, result);
        let root = report(&rows, config);
        let skipped = usize::from(result == "null");
        // Released on 01-19 at 12:30, so only the last game may notice it.
        for i in 251..=252 {
            assert_eq!(prediction(&base, i), prediction(&root, i - skipped));
        }
    }
}

#[test]
fn an_extra_refit_leaves_no_trace_in_the_next_one() {
    let mut rows: Vec<_> = (0..500)
        .map(|i| {
            let day = 1 + i / 20;
            let result = if i % 5 == 0 { "away" } else { "home" };
            let price = format!("odds_home\":{}", 1.4 + (i % 7) as f64 * 0.3);
            game(i, &format!("01-{day:02}T12:00"), result).replace("odds_home\":3", &price)
        })
        .collect();
    rows.push(game(501, "03-25T12:00", "home"));
    let config = r#""report_blend":true,"include_predictions":true"#;
    let without = report(&rows, config);
    // This void game is the only one of its 30 days, so it alone causes a refit.
    rows.insert(500, game(500, "02-20T12:00", "?").replace(r#""?""#, "null"));
    let with = report(&rows, config);
    assert_eq!(prediction(&without, 500), prediction(&with, 500));
}

#[test]
fn a_void_game_holds_its_stake_like_any_other_and_pays_it_back() {
    let config = r#""result_lag_hours":5,"report_blend":true"#;
    let mut rows = [
        game(1, "01-01T15:00", "home"),
        game(2, "01-01T15:30", "away").replace("Tour", "Other"),
        game(3, "01-01T21:00", "away").replace("Tour", "Third"),
    ];
    let staked = |rows: &[String]| number(obj(&report(rows, config), "overall"), "staked");
    let settled = staked(&rows[..2]) - 50.;
    rows[0] = game(1, "01-01T15:00", "?").replace(r#""?""#, "null");
    close(staked(&rows[..2]), settled);
    let root = report(&rows, config);
    let s = obj(&root, "overall");
    close(number(s, "games"), 3.);
    close(number(s, "predicted"), 2.);
    close(number(s, "void_draws"), 0.);
    close(number(s, "bets"), 2.);
    close(number(obj(s, "flat"), "bets"), 2.);
    // The refund arrives before the last bet, the loss as well.
    close(number(s, "staked"), 47.5 + 0.05 * 952.5);
}

#[test]
fn an_offer_that_looks_too_good_to_be_true_is_left_alone() {
    let rows = [game(1, "01-01T12:00", "home")];
    let bets = |limit: &str| {
        let root = report(&rows, &format!(r#""report_blend":true{limit}"#));
        let s = obj(&root, "overall");
        (number(s, "bets"), number(obj(s, "flat"), "bets"))
    };
    // Even odds at a price of 3 promise a gain of 50%.
    assert_eq!(bets(r#","max_edge":0.5"#), (1., 1.));
    assert_eq!(bets(r#","max_edge":0.49"#), (0., 0.));
    // A price of 2.1 promises exactly 5%, which lies inside both limits.
    let rows = [rows[0].replace("odds_home\":3", "odds_home\":2.1")];
    let root = report(&rows, r#""min_edge":0.05,"max_edge":0.05"#);
    close(number(obj(&root, "overall"), "bets"), 1.);
    let rows = [game(1, "01-01T12:00", "home")];
    assert!(!invoke(&rows, r#""min_edge":0.1,"max_edge":0.05"#)
        .status
        .success());
}

#[test]
fn a_date_only_bet_settles_after_its_day_with_or_without_a_delay() {
    let rows = [
        with_fields(game(1, "01-01T00:00", "home"), r#""time_known":false"#),
        game(2, "01-01T12:00", "away"),
        game(3, "01-01T18:00", "home").replace("Tour", "Other"),
    ];
    for (lag, free) in [(0, 902.5), (5, 902.5), (12, 902.5)] {
        let root = report(&rows, &format!(r#""result_lag_hours":{lag}"#));
        let s = obj(&root, "overall");
        close(number(s, "staked"), 50. + 47.5 + 0.05 * free);
        close(number(s, "profit"), 100. - 47.5 + 0.1 * free);
        // The timed loss settles first, the date-only win on the next day.
        close(number(s, "max_drawdown"), 0.0475);
    }
}

#[test]
fn one_day_of_bets_gets_no_interval() {
    let rows = [
        game(1, "01-01T12:00", "home"),
        game(2, "01-01T18:00", "home"),
    ];
    let root = report(&rows, r#""report_blend":true"#);
    let s = obj(&root, "overall");
    close(number(obj(s, "flat"), "bets"), 2.);
    close(number(obj(s, "flat"), "days"), 1.);
    assert_eq!(obj(s, "flat")["roi_ci95"], JsonValue::Null);
    let paired = obj(obj(s, "comparisons"), "blend_vs_market");
    assert_eq!(paired["ci95"], JsonValue::Null);
}

#[test]
fn a_closing_price_teaches_later_games_and_never_its_own_forecast() {
    let config = &rough(r#""price":[0.2,1]"#);
    let with_price = |home: &str, away: &str| {
        let first = game(1, "01-01T12:00", "home")
            .replace(r#""odds_home":3"#, &format!(r#""odds_home":{home}"#))
            .replace(r#""odds_away":1.5"#, &format!(r#""odds_away":{away}"#));
        homes(&[first, game(2, "01-02T12:00", "home")], config)
    };
    let (outsider, favourite) = (with_price("3", "1.5"), with_price("1.5", "3"));
    close(outsider[0], favourite[0]);
    assert!(outsider[1] < favourite[1]);
    // Without a price only the result is left to learn from.
    let unpriced = with_price("null", "null");
    assert!(outsider[1] < unpriced[1]);
    // Under a delay the price waits together with the result.
    let late = format!(r#"{config},"result_lag_hours":36"#);
    let games = [
        game(1, "01-01T12:00", "home"),
        game(2, "01-02T12:00", "home"),
    ];
    close(homes(&games, &late)[1], outsider[0]);
    close(homes(&games, &rough(r#""price":[0,1]"#))[1], unpriced[1]);
    // A price as doubtful as the game itself counts as much as the result: one look,
    // halfway between the two, with half the noise.
    let logistic = std::f64::consts::PI / 3_f64.sqrt();
    let (noise, before) = (0.75_f64.powi(2), 2. * 0.45_f64.powi(2));
    let quoted = 0.75 * 0.25_f64.ln() / (2. * logistic);
    let mean = (0.4 + quoted) / 2. * before / (before + noise / 2.);
    // Each player keeps half the doubt, less what the look removed, plus a day's drift.
    let after = before - before.powi(2) / 2. / (before + noise / 2.) + 2. * 0.0002;
    let x = mean / (after + noise).sqrt();
    let expected = 1. / (1. + (-logistic * x).exp());
    close(homes(&games, &rough(r#""price":[0.75,1]"#))[1], expected);
    for bad in ["[0.2]", "[-1,1]", "[0.2,-1]", "0.2"] {
        let config = rough(&format!(r#""price":{bad}"#));
        assert!(!invoke(&games, &config[1..]).status.success(), "{bad}");
    }
}

#[test]
fn a_recently_active_player_gets_an_edge_that_fades() {
    let named = |id, start: &str, home: &str, away: &str| {
        game(id, start, "home")
            .replace(r#""home":"A""#, &format!(r#""home":"{home}""#))
            .replace(r#""away":"B""#, &format!(r#""away":"{away}""#))
    };
    // A has beaten B before; C is new. Only the activity setting can favour B over C.
    let games = [
        named(1, "01-01T12:00", "A", "B"),
        named(2, "01-02T12:00", "B", "C"),
        named(3, "06-01T12:00", "B", "D"),
    ];
    let config = |edge: &str| rough(&format!(r#""activity":[{edge},45],"break_days":1000"#));
    let (without, with) = (homes(&games, &config("0")), homes(&games, &config("0.2")));
    close(without[0], with[0]);
    let gains = [with[1] - without[1], with[2] - without[2]];
    assert!(gains[0] > 0.02 && gains[1] > 0. && gains[1] < gains[0]);
    for bad in ["[0.2]", "[-1,45]", "[0.2,0]"] {
        let config = rough(&format!(r#""activity":{bad}"#));
        assert!(!invoke(&games, &config[1..]).status.success(), "{bad}");
    }
}
