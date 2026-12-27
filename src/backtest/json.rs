//! Boundary between the shared games file and the replay.

use std::collections::{BTreeMap, BTreeSet};

use super::stats::{Scores, Summary};
use super::{Config, Game, Market, Replay, Sport};
use crate::json_io::{encode_probs, req};
use crate::kelly::devig_multiplicative;
use crate::{ExecutionMode, JsonError, JsonValue as Value, MarketOdds, Outcome, OutcomeProbs};

type Object = BTreeMap<String, Value>;

fn boolean(value: &Value) -> Result<bool, JsonError> {
    if let Value::Bool(b) = value {
        Ok(*b)
    } else {
        Err(JsonError("expected boolean".into()))
    }
}

fn config(value: Option<&Value>) -> Result<Config, JsonError> {
    let mut cfg = Config::default();
    let Some(value) = value else { return Ok(cfg) };
    for (name, v) in value.as_object()? {
        match name.as_str() {
            "mode" => {
                cfg.sim.mode =
                    ExecutionMode::parse(v.as_str()?).map_err(|e| JsonError(e.to_string()))?
            }
            "kelly_fraction" => cfg.sim.kelly_fraction = v.as_f64()?,
            "max_stake_pct" => cfg.sim.max_stake_pct = v.as_f64()?,
            "initial_bankroll" => cfg.sim.initial_bankroll = v.as_f64()?,
            "warmup_games" => cfg.warmup_games = v.as_u64()?,
            "min_edge" => cfg.min_edge = v.as_f64()?,
            "margin_scaling" => cfg.margin_scaling = boolean(v)?,
            "season_gap_days" => cfg.season_gap_days = v.as_u64()?,
            "season_regression" => cfg.season_regression = v.as_f64()?,
            "bootstrap_seed" => cfg.bootstrap_seed = v.as_u64()?,
            "include_predictions" => cfg.include_predictions = boolean(v)?,
            _ => return Err(JsonError(format!("unknown backtest config field '{name}'"))),
        }
    }
    cfg.sim.validate()?;
    if cfg.min_edge < 0. {
        return Err(JsonError("min_edge must be non-negative".into()));
    }
    if cfg.season_gap_days == 0 || !(0.0..=1.0).contains(&cfg.season_regression) {
        return Err(JsonError(
            "season_gap_days must be positive and season_regression in [0,1]".into(),
        ));
    }
    Ok(cfg)
}

/// Seconds from 0001-01-01 in the proleptic Gregorian calendar.
fn timestamp(s: &str) -> Result<u64, JsonError> {
    let invalid = || JsonError("expected valid start_utc YYYY-MM-DDTHH:MM:SSZ".into());
    let pattern = b"0000-00-00T00:00:00Z";
    if s.len() != pattern.len()
        || !s.bytes().zip(pattern).all(|(c, &p)| {
            if p == b'0' {
                c.is_ascii_digit()
            } else {
                c == p
            }
        })
    {
        return Err(invalid());
    }
    let field = |text: &str| text.parse::<u64>().map_err(|_| invalid());
    let year = field(&s[..4])?;
    let month = field(&s[5..7])? as usize;
    let day = field(&s[8..10])?;
    let hour = field(&s[11..13])?;
    let minute = field(&s[14..16])?;
    let second = field(&s[17..19])?;
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let months = [
        31,
        28 + u64::from(leap),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if year == 0
        || !(1..=12).contains(&month)
        || !(1..=months[month - 1]).contains(&day)
        || hour >= 24
        || minute >= 60
        || second >= 60
    {
        return Err(invalid());
    }
    let y = year - 1;
    let days =
        y * 365 + y / 4 - y / 100 + y / 400 + months[..month - 1].iter().sum::<u64>() + day - 1;
    Ok(((days * 24 + hour) * 60 + minute) * 60 + second)
}

fn optional(obj: &Object, key: &str) -> Result<Option<f64>, JsonError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(v.as_f64()?)),
    }
}

fn market(obj: &Object, sport: Sport) -> Result<Option<Market>, JsonError> {
    let prices = [
        optional(obj, "odds_home")?,
        optional(obj, "odds_draw")?,
        optional(obj, "odds_away")?,
    ];
    if prices.iter().flatten().any(|&p| p <= 1.) {
        return Err(JsonError("decimal odds must exceed 1".into()));
    }
    if let Some(v) = obj.get("odds_kind").filter(|v| **v != Value::Null) {
        if !matches!(v.as_str()?, "opening" | "closing" | "unknown") {
            return Err(JsonError("invalid odds_kind".into()));
        }
    }
    let fair = match prices {
        [Some(home), Some(draw), Some(away)] if sport == Sport::Soccer => {
            devig_multiplicative(&MarketOdds { home, draw, away })?
        }
        [Some(home), None, Some(away)] if sport != Sport::Soccer => {
            let total = 1. / home + 1. / away;
            OutcomeProbs {
                home: (1. / home) / total,
                draw: 0.,
                away: (1. / away) / total,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(Market { prices, fair }))
}

fn game(value: &Value) -> Result<Game<'_>, JsonError> {
    let obj = value.as_object()?;
    let text = |name: &str| {
        let s = req(obj, name)?.as_str()?;
        if s.trim().is_empty() {
            return Err(JsonError(format!("empty '{name}'")));
        }
        Ok(s)
    };
    let sport =
        Sport::parse(text("sport")?).ok_or_else(|| JsonError("unrecognized sport".into()))?;
    let home = text("home")?;
    let away = text("away")?;
    if home == away {
        return Err(JsonError("home and away must differ".into()));
    }
    let home_score = optional(obj, "home_score")?;
    let away_score = optional(obj, "away_score")?;
    if [home_score, away_score]
        .into_iter()
        .flatten()
        .any(|x| x < 0.)
    {
        return Err(JsonError("negative score".into()));
    }
    let result = match req(obj, "result")? {
        Value::Null => None,
        v => Some(Outcome::parse(v.as_str()?)?),
    };
    Ok(Game {
        sport,
        league: text("league")?,
        source: text("source")?,
        event_id: text("event_id")?,
        start: timestamp(text("start_utc")?)?,
        time_known: obj
            .get("time_known")
            .map(boolean)
            .transpose()?
            .unwrap_or(true),
        home,
        away,
        neutral: boolean(req(obj, "neutral")?)?,
        margin: home_score.zip(away_score).map(|(h, a)| (h - a).abs()),
        result,
        market: market(obj, sport)?,
    })
}

pub(super) fn decode(input: &Value) -> Result<(Vec<Game<'_>>, Config), JsonError> {
    let root = input.as_object()?;
    if root.contains_key("mode") {
        return Err(JsonError(
            "simulation-only mode must be specified in config".into(),
        ));
    }
    let cfg = config(root.get("config"))?;
    let rows = req(root, "games")?.as_array()?;
    let mut games = Vec::with_capacity(rows.len());
    let mut seen = BTreeSet::new();
    for (i, row) in rows.iter().enumerate() {
        let g = game(row).map_err(|e| JsonError(format!("games[{i}]: {}", e.0)))?;
        if !seen.insert((g.source, g.event_id)) {
            return Err(JsonError(format!(
                "games[{i}]: duplicate source and event_id"
            )));
        }
        games.push(g);
    }
    Ok((games, cfg))
}

fn object<const N: usize>(fields: [(&str, Value); N]) -> Value {
    Value::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

pub(super) fn prediction(game: &Game, p: OutcomeProbs) -> Value {
    object([
        ("source", Value::String(game.source.into())),
        ("event_id", Value::String(game.event_id.into())),
        ("probs", encode_probs(&p)),
    ])
}

fn scores(s: &Scores) -> Value {
    let mean = |total| {
        if s.games == 0 {
            Value::Null
        } else {
            Value::Number(total / s.games as f64)
        }
    };
    object([
        ("games", Value::UInt(s.games)),
        ("log_loss", mean(s.log_loss)),
        ("brier_score", mean(s.brier)),
    ])
}

fn summary(s: &Summary, seed: u64) -> Value {
    let ledger = &s.ledger;
    let measured = |x| {
        if ledger.bets == 0 {
            Value::Null
        } else {
            Value::Number(x)
        }
    };
    let interval = ledger.interval(seed).map_or(Value::Null, |bounds| {
        Value::Array(bounds.into_iter().map(Value::Number).collect())
    });
    object([
        ("games", Value::UInt(s.games)),
        ("predicted", Value::UInt(s.predicted)),
        ("void_draws", Value::UInt(s.void_draws)),
        ("model", scores(&s.model)),
        ("model_with_odds", scores(&s.model_with_odds)),
        ("market", scores(&s.market)),
        ("bets", Value::UInt(ledger.bets)),
        ("staked", measured(ledger.staked())),
        ("profit", measured(ledger.profit())),
        ("roi", ledger.roi().map_or(Value::Null, Value::Number)),
        ("roi_ci95", interval),
        ("max_drawdown", measured(ledger.drawdown)),
    ])
}

pub(super) fn encode(replay: Replay, cfg: &Config) -> Value {
    let sports = replay
        .by_sport
        .iter()
        .map(|(sport, s)| (sport.as_str().to_owned(), summary(s, cfg.bootstrap_seed)))
        .collect();
    let mut report = BTreeMap::from([
        ("mode".into(), Value::String(cfg.sim.mode.as_str().into())),
        ("by_sport".into(), Value::Object(sports)),
        (
            "overall".into(),
            summary(&replay.overall, cfg.bootstrap_seed),
        ),
    ]);
    if cfg.include_predictions {
        report.insert("predictions".into(), Value::Array(replay.predictions));
    }
    Value::Object(report)
}
