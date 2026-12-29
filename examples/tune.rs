//! Coordinate search on the fit years of one local tuning file. With `--all`, the
//! check years join the search and nothing is left to confirm the result.
#![forbid(unsafe_code)]

use std::{env, error::Error, fs, thread};

use smart_betting_system::backtest::{starting_settings, Sport, Training};
use smart_betting_system::{
    parse_json, parse_json_within, JsonValue as Value, MAX_BACKTEST_BYTES, MAX_BACKTEST_NODES,
};

// Preserve the reference's trial order when two changes have equal loss.
type Setting = (&'static str, Value);
type Settings = Vec<Setting>;

// Smaller gains are noise, and chasing them lets a setting drift without limit.
const MIN_GAIN: f64 = 0.00005;

fn check_from(sport: Sport, levels: &[&str]) -> &'static str {
    match sport {
        Sport::AmericanFootball if levels == ["college"] => "2014-08-01",
        Sport::AmericanFootball => "2012-08-01",
        Sport::Basketball | Sport::IceHockey => "2009-08-01",
        Sport::Baseball => "2010-01-01",
        Sport::Soccer => "2009-07-01",
        Sport::Tennis => "2023-01-01",
        Sport::Cricket => "2016-01-01",
    }
}

// Parts a sport may add, in the order they are tried.
fn optional(sport: Sport) -> Settings {
    let list = |items: &[f64]| Value::Array(items.iter().map(|&v| Value::Number(v)).collect());
    let one = Value::Number;
    match sport {
        Sport::AmericanFootball => vec![
            ("price", list(&[4., 1.])),
            ("team_home", list(&[1., 0., 1.])),
            ("league_home", list(&[0.5, 0.0005, 1.])),
            ("rested", Value::Array(vec![Value::UInt(12), one(0.5)])),
            ("win_bonus", one(2.)),
            ("power", one(1.)),
            ("playoff_scale", one(1.)),
        ],
        Sport::Basketball => vec![
            ("price", list(&[4., 1.])),
            ("team_home", list(&[1., 0.001, 0.9])),
            ("league_home", list(&[0.5, 0.0005, 1.])),
            ("rested", Value::Array(vec![Value::UInt(3), one(0.3)])),
            ("win_bonus", one(2.)),
            ("power", one(1.)),
            ("playoff_scale", one(1.)),
        ],
        Sport::IceHockey => vec![
            ("price", list(&[0.7, 1.])),
            ("team_home", list(&[0.1, 0.00001, 0.9])),
            ("league_home", list(&[0.05, 0.000005, 1.])),
            ("rested", Value::Array(vec![Value::UInt(3), one(0.05)])),
            ("win_bonus", one(0.3)),
            ("power", one(1.)),
            ("playoff_scale", one(1.)),
        ],
        Sport::Baseball => vec![
            ("price", list(&[1.5, 1.])),
            ("team_home", list(&[0.1, 0.00001, 0.9])),
            ("league_home", list(&[0.05, 0.000005, 1.])),
            ("win_bonus", one(0.5)),
            ("power", one(1.)),
            ("playoff_scale", one(1.)),
        ],
        Sport::Soccer => vec![
            ("price", list(&[0.5, 1.])),
            ("team_home", list(&[0.15, 0.00005, 0.9])),
            ("league_home", list(&[0.1, 0.00002, 1.])),
            ("win_bonus", one(0.2)),
            ("power", one(1.)),
        ],
        Sport::Tennis => vec![
            ("price", list(&[0.2, 1.])),
            ("activity", list(&[0.13, 45.])),
            ("power", one(1.)),
        ],
        Sport::Cricket => vec![
            ("team_home", list(&[8., 0., 1.])),
            ("win_bonus", one(10.)),
            ("power", one(1.)),
        ],
    }
}

fn paths(settings: &[Setting]) -> Vec<(usize, usize)> {
    let mut paths = Vec::new();
    for (i, (name, value)) in settings.iter().enumerate() {
        if *name == "break_days" {
            continue;
        }
        let len = match value {
            Value::Array(items) => {
                if items.iter().all(|v| v.as_f64().unwrap() == 0.) {
                    continue;
                }
                items.len()
            }
            Value::Object(levels) => levels.len(),
            _ => 1,
        };
        // The rest threshold, like the break length, is a fixed number of days.
        for j in usize::from(*name == "rested")..len {
            paths.push((i, j));
        }
    }
    paths
}

fn moved(settings: &[Setting], (i, j): (usize, usize), step: f64) -> Settings {
    let mut trial = settings.to_vec();
    let kept = matches!(trial[i].1, Value::Array(_)) && j == 2;
    let item = match &mut trial[i].1 {
        Value::Array(items) => &mut items[j],
        Value::Object(levels) => levels.values_mut().nth(j).unwrap(),
        scalar => scalar,
    };
    let value = item.as_f64().unwrap() * step;
    *item = Value::Number(if kept { value.min(1.) } else { value });
    trial
}

fn search(data: &Training, name: &str, mut settings: Settings) -> (Settings, f64) {
    let mut best = data.fit_loss(&settings);
    let mut size: f64 = 1.5;
    while size > 1.04 {
        let order = paths(&settings);
        let steps = [size, 1. / size];
        let trial = |base: &[Setting], i: usize| moved(base, order[i / 2], steps[i % 2]);
        let mut ranked: Vec<_> = (0..2 * order.len()).map(|i| (i, 0.)).collect();
        let chunk = ranked.len().div_ceil(6);
        let evaluate = |batch: &mut [(usize, f64)]| {
            for (i, score) in batch {
                *score = data.fit_loss(&trial(&settings, *i));
            }
        };
        thread::scope(|scope| {
            let (first, rest) = ranked.split_at_mut(chunk);
            for batch in rest.chunks_mut(chunk) {
                scope.spawn(move || evaluate(batch));
            }
            evaluate(first);
        });
        ranked.retain(|&(_, score)| score < best - MIN_GAIN);
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut used = Vec::new();
        for (i, mut score) in ranked.into_iter().take(6) {
            if used.contains(&(i / 2)) {
                continue;
            }
            // Once a move sticks, recheck every remaining move against the new settings.
            let candidate = trial(&settings, i);
            if !used.is_empty() {
                score = data.fit_loss(&candidate);
            }
            if score < best - MIN_GAIN {
                settings = candidate;
                best = score;
                used.push(i / 2);
            }
        }
        println!(
            "{name}: step {size:.3} fit loss {best:.5} changed {}",
            used.len()
        );
        if used.is_empty() {
            size = size.sqrt();
        }
    }
    (settings, best)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    let all = args
        .iter()
        .position(|a| a == "--all")
        .map(|i| args.remove(i));
    let all = all.is_some();
    let (name, path, out, levels) = match args.as_slice() {
        [name, path, out] => (name, path, out, Vec::new()),
        [name, path, out, levels] => (name, path, out, levels.split(',').collect()),
        _ => {
            return Err("usage: tune <sport> <games.json> <out.json> [level,level] [--all]".into())
        }
    };
    let sport = Sport::parse(name).ok_or("unrecognized sport")?;
    let text = fs::read_to_string(path)?;
    let mut input = parse_json_within(&text, MAX_BACKTEST_BYTES, MAX_BACKTEST_NODES)?;
    drop(text);
    // Results arrive as late as they do in the backtest.
    if let Value::Object(root) = &mut input {
        root.insert("config".into(), parse_json(r#"{"result_lag_hours":5}"#)?);
    }
    let data = Training::new(
        &input,
        sport,
        &levels,
        (!all).then(|| check_from(sport, &levels)),
    )?;
    drop(input);
    let start = starting_settings(sport);
    // Bayesian information criterion: what each extra number must add to the log
    // likelihood. One unit would let luck through, because several parts are tried.
    let games = data.fit_games() as f64;
    let needed = 0.5 * games.ln();
    let (mut tuned, mut best) = search(&data, name, start.clone());
    for (key, value) in optional(sport) {
        let mut trial = tuned.clone();
        trial.push((key, value));
        let size = paths(&trial).len() - paths(&tuned).len();
        let (candidate, score) = search(&data, name, trial);
        let gain = (best - score) * games / size as f64;
        println!(
            "{name}: optional {key}: log likelihood gain per number {gain:+.2}, needed {needed:.2}"
        );
        if gain > needed {
            tuned = candidate;
            best = score;
        }
    }
    if !all {
        let (games, mean, [low, high]) = data.compare(&start, &tuned)?;
        println!(
            "{name}: check years: tuned minus rough {mean:+.5} [{low:+.5}, {high:+.5}] on {games} games"
        );
    }
    let json = Value::Object(tuned.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        .to_json_string()?;
    fs::write(out, &json)?;
    println!("{name}: {json}");
    Ok(())
}
