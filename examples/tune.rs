//! Coordinate search on the fit years of one local tuning file. With `--all`, the
//! check years join the search and nothing is left to confirm the result.
#![forbid(unsafe_code)]

use std::{env, error::Error, fs, thread};

use smart_betting_system::backtest::{starting_settings, Sport, Training};
use smart_betting_system::{parse_json, JsonValue as Value};

// Preserve the reference's trial order when two changes have equal loss.
type Setting = (&'static str, Value);
type Settings = Vec<Setting>;

// Smaller gains are noise, and chasing them lets a setting drift without limit.
const MIN_GAIN: f64 = 0.00005;
// An optional part of the model has to earn more than a changed number.
const PART_GAIN: f64 = 0.0002;

fn check_from(sport: Sport) -> &'static str {
    match sport {
        Sport::AmericanFootball => "2012-08-01",
        Sport::Basketball | Sport::IceHockey => "2009-08-01",
        Sport::Baseball => "2010-01-01",
        Sport::Soccer => "2009-07-01",
        Sport::Tennis => "2023-01-01",
        Sport::Cricket => "2016-01-01",
    }
}

fn optional(sport: Sport) -> Settings {
    let kind = |spread, drift, kept| {
        Value::Array(vec![
            Value::Number(spread),
            Value::Number(drift),
            Value::Number(kept),
        ])
    };
    match sport {
        Sport::AmericanFootball => vec![
            ("team_home", kind(1., 0., 1.)),
            ("league_home", kind(0.5, 0.0005, 1.)),
            (
                "rested",
                Value::Array(vec![Value::UInt(12), Value::Number(0.5)]),
            ),
        ],
        Sport::Basketball => vec![
            ("team_home", kind(1., 0.001, 0.9)),
            ("league_home", kind(0.5, 0.0005, 1.)),
        ],
        Sport::IceHockey | Sport::Baseball => vec![
            ("team_home", kind(0.1, 0.00001, 0.9)),
            ("league_home", kind(0.05, 0.000005, 1.)),
        ],
        Sport::Soccer => vec![
            ("team_home", kind(0.15, 0.00005, 0.9)),
            ("league_home", kind(0.1, 0.00002, 1.)),
        ],
        Sport::Tennis => vec![],
        Sport::Cricket => vec![
            ("team_home", kind(8., 0., 1.)),
            ("win_bonus", Value::Number(10.)),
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
    let args: Vec<_> = env::args().skip(1).collect();
    let (all, args) = match args.split_last() {
        Some((flag, rest)) if flag == "--all" => (true, rest),
        _ => (false, args.as_slice()),
    };
    let [name, path, out] = args else {
        return Err("usage: tune <sport> <games.json> <out.json> [--all]".into());
    };
    let sport = Sport::parse(name).ok_or("unrecognized sport")?;
    let input = parse_json(&fs::read_to_string(path)?)?;
    let data = Training::new(&input, sport, (!all).then(|| check_from(sport)))?;
    drop(input);
    let start = starting_settings(sport);
    let (mut tuned, mut best) = search(&data, name, start.clone());
    for (key, value) in optional(sport) {
        let mut trial = tuned.clone();
        trial.push((key, value));
        let (candidate, score) = search(&data, name, trial);
        let gain = best - score;
        println!("{name}: optional {key}: fit gain {gain:+.5}");
        if gain > PART_GAIN {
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
