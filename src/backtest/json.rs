//! Boundary between the shared games file and the replay.

use std::collections::{BTreeMap, BTreeSet};

use super::ratings::{Layout, Names, Row};
use super::settings::Settings;
use super::stats::{Daily, Scores, Summary};
use super::{BetAt, BetWith, Config, Game, Market, Replay, Sport};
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
            "max_edge" => cfg.max_edge = v.as_f64()?,
            "margin_scaling" => cfg.margin_scaling = boolean(v)?,
            "season_gap_days" => cfg.season_gap_days = v.as_u64()?,
            "season_regression" => cfg.season_regression = v.as_f64()?,
            "bootstrap_seed" => cfg.bootstrap_seed = v.as_u64()?,
            "include_predictions" => cfg.include_predictions = boolean(v)?,
            "model" => {
                cfg.ratings_model = match v.as_str()? {
                    "elo" => false,
                    "ratings" => true,
                    _ => return Err(JsonError("model must be elo or ratings".into())),
                };
                cfg.extended = true;
            }
            "ratings" => {
                for (name, fields) in v.as_object()? {
                    let sport = Sport::parse(name)
                        .ok_or_else(|| JsonError(format!("unknown sport '{name}'")))?;
                    // Keys arrive in alphabetical order, so the levels are known by now.
                    let mut settings = Settings::tuned(sport, cfg.levels.as_ref());
                    for (key, value) in fields.as_object()? {
                        settings.set(sport, key, value)?;
                    }
                    cfg.ratings.insert(sport, settings);
                }
                cfg.extended = true;
            }
            "score_from" => {
                cfg.score_from = date(v.as_str()?)?;
                cfg.extended = true;
            }
            "levels" => {
                let mut levels = BTreeSet::new();
                for value in v.as_array()? {
                    let name = value.as_str()?;
                    if name.trim().is_empty() {
                        return Err(JsonError("empty level".into()));
                    }
                    levels.insert(name.to_owned());
                }
                cfg.levels = Some(levels);
                cfg.extended = true;
            }
            "result_lag_hours" => {
                let hours = v.as_f64()?;
                if !(0.0..=8784.0).contains(&hours) {
                    return Err(JsonError("result_lag_hours must be in [0, 8784]".into()));
                }
                cfg.lag = hours * 3600.;
                cfg.extended = true;
            }
            "bet_with" => {
                cfg.bet_with = match v.as_str()? {
                    "model" => BetWith::Model,
                    "market" => BetWith::Market,
                    "blend" => BetWith::Blend,
                    _ => return Err(JsonError("invalid bet_with".into())),
                };
                cfg.extended = true;
            }
            "bet_at" => {
                cfg.bet_at = match v.as_str()? {
                    "close" => BetAt::Close,
                    "open" => BetAt::Open,
                    "best" => BetAt::Best,
                    _ => return Err(JsonError("invalid bet_at".into())),
                };
                cfg.extended = true;
            }
            "report_blend" => cfg.report_blend = boolean(v)?,
            _ => return Err(JsonError(format!("unknown backtest config field '{name}'"))),
        }
    }
    cfg.report_blend |= cfg.bet_with != BetWith::Model;
    cfg.extended |= cfg.report_blend;
    cfg.sim.validate()?;
    if cfg.min_edge < 0. || cfg.max_edge < cfg.min_edge {
        return Err(JsonError(
            "min_edge must be non-negative and no larger than max_edge".into(),
        ));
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

pub(super) fn date(s: &str) -> Result<u64, JsonError> {
    timestamp(&format!("{s}T00:00:00Z"))
        .map(|t| t / 86400)
        .map_err(|_| JsonError("expected a valid YYYY-MM-DD date".into()))
}

fn optional(obj: &Object, key: &str) -> Result<Option<f64>, JsonError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(v.as_f64()?)),
    }
}

fn market(
    obj: &Object,
    sport: Sport,
    names: [&str; 3],
    extended: bool,
) -> Result<Option<Market>, JsonError> {
    let mut prices = [None; 3];
    for (price, key) in prices.iter_mut().zip(names) {
        *price = optional(obj, key)?;
        if price.is_some_and(|p| p <= 1.) {
            return Err(JsonError("decimal odds must exceed 1".into()));
        }
    }
    if extended && sport != Sport::Soccer {
        prices[1] = None;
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

fn game<'a>(
    value: &'a Value,
    cfg: &Config,
    names: &mut BTreeMap<Sport, Names<'a>>,
) -> Result<Game<'a>, JsonError> {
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
    let context = |key: &str| obj.get(key).map(|_| text(key)).transpose();
    let league = text("league")?;
    let pool = context("pool")?.unwrap_or(league);
    let level = context("level")?.unwrap_or("");
    let neutral = boolean(req(obj, "neutral")?)?;
    let start = timestamp(text("start_utc")?)?;
    let time_known = obj
        .get("time_known")
        .map(boolean)
        .transpose()?
        .unwrap_or(true);
    if !time_known && start % 86400 != 0 {
        return Err(JsonError(
            "a date-only game must start at midnight UTC".into(),
        ));
    }
    let day = context("local_date")?
        .map(date)
        .transpose()?
        .unwrap_or(start / 86400);
    let playoff = match context("stage")? {
        None | Some("regular") => false,
        Some("playoff") => true,
        _ => return Err(JsonError("invalid stage".into())),
    };
    let tier = obj.get("tier").map(Value::as_u64).transpose()?.unwrap_or(1);
    if tier == 0 {
        return Err(JsonError("tier must be positive".into()));
    }
    let difference = home_score.zip(away_score).map(|(h, a)| h - a);
    let margin = match (obj.get("home_games"), obj.get("away_games")) {
        (None, None) => difference.unwrap_or(0.),
        (Some(h), Some(a)) => {
            let (h, a) = (h.as_u64()? as f64, a.as_u64()? as f64);
            if h + a > 0. {
                (h - a) / (h + a)
            } else {
                0.
            }
        }
        _ => return Err(JsonError("home_games and away_games must be paired".into())),
    };
    let names = names.entry(sport).or_default();
    let fair_only = match obj.get("odds_kind") {
        None | Some(Value::Null) => false,
        Some(v) => match v.as_str()? {
            "fair" => true,
            "opening" | "closing" | "unknown" => false,
            _ => return Err(JsonError("invalid odds_kind".into())),
        },
    };
    let quoted = |names| market(obj, sport, names, cfg.extended);
    let close = quoted(["odds_home", "odds_draw", "odds_away"])?;
    let open = quoted(["open_home", "open_draw", "open_away"])?;
    let best = quoted(["best_home", "best_draw", "best_away"])?;
    let rating = Row {
        price: close.or(open).map(|m| {
            let logit = |p: f64| (p / (1. - p)).ln();
            (logit(m.fair.home) - logit(m.fair.away)) * 3_f64.sqrt() / (2. * std::f64::consts::PI)
        }),
        day: day as i64,
        teams: [home, away].map(|team| names.id("team", pool, team)),
        leads: [context("home_lead")?, context("away_lead")?]
            .map(|lead| lead.map(|name| names.id("lead", pool, name))),
        surface: context("surface")?
            .and_then(|s| s.split_whitespace().next_back())
            .map(|kind| [home, away].map(|team| names.id(kind, pool, team))),
        host: (!neutral).then(|| [names.id("home", league, ""), names.id("home", pool, home)]),
        level: names.level(level),
        tier,
        playoff,
        atp_slam: level == "grand_slam" && league.starts_with("ATP"),
        soccer: sport == Sport::Soccer,
        margin,
    };
    let offered = match cfg.bet_at {
        BetAt::Close => close,
        BetAt::Open => open,
        BetAt::Best => best,
    };
    let benchmark = if cfg.bet_at == BetAt::Open {
        open
    } else {
        close
    };
    Ok(Game {
        sport,
        league,
        level,
        rating,
        source: text("source")?,
        event_id: text("event_id")?,
        start,
        time_known,
        home,
        away,
        neutral,
        margin: difference.map(f64::abs),
        result,
        market: benchmark.map(|m| m.fair),
        closing: close.map(|m| m.fair),
        offer: if fair_only { None } else { offered },
    })
}

pub(super) struct Decoded<'a> {
    pub games: Vec<Game<'a>>,
    pub cfg: Config,
    pub layouts: BTreeMap<Sport, Layout>,
}

pub(super) fn decode(input: &Value) -> Result<Decoded<'_>, JsonError> {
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
    let mut names = BTreeMap::new();
    for (i, row) in rows.iter().enumerate() {
        let g =
            game(row, &cfg, &mut names).map_err(|e| JsonError(format!("games[{i}]: {}", e.0)))?;
        if !seen.insert((g.source, g.event_id)) {
            return Err(JsonError(format!(
                "games[{i}]: duplicate source and event_id"
            )));
        }
        games.push(g);
    }
    games.sort_unstable_by_key(|g| (g.start, g.event_id, g.source));
    let layouts = names
        .into_iter()
        .map(|(sport, names)| (sport, names.layout()))
        .collect();
    Ok(Decoded {
        games,
        cfg,
        layouts,
    })
}

fn object<const N: usize>(fields: [(&str, Value); N]) -> Value {
    Value::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

pub(super) fn prediction(
    game: &Game,
    p: OutcomeProbs,
    pooled: Option<(OutcomeProbs, OutcomeProbs)>,
    extended: bool,
) -> Value {
    let mut out = BTreeMap::from([
        ("source".into(), Value::String(game.source.into())),
        ("event_id".into(), Value::String(game.event_id.into())),
        ("probs".into(), encode_probs(&p)),
    ]);
    if let Some(fair) = game.market.filter(|_| extended) {
        out.insert("market".into(), encode_probs(&fair));
    }
    if let Some((alone, mix)) = pooled {
        out.insert("recalibrated".into(), encode_probs(&alone));
        out.insert("blend".into(), encode_probs(&mix));
    }
    Value::Object(out)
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

fn interval(bounds: Option<[f64; 2]>) -> Value {
    bounds.map_or(Value::Null, |b| {
        Value::Array(b.into_iter().map(Value::Number).collect())
    })
}

fn summary(s: &Summary, cfg: &Config, weights: Option<[f64; 2]>) -> Value {
    let seed = cfg.bootstrap_seed;
    let ledger = &s.ledger;
    let measured = |x| {
        if ledger.bets == 0 {
            Value::Null
        } else {
            Value::Number(x)
        }
    };
    let mut report = BTreeMap::from([
        ("games".into(), Value::UInt(s.games)),
        ("predicted".into(), Value::UInt(s.predicted)),
        ("void_draws".into(), Value::UInt(s.void_draws)),
        ("model".into(), scores(&s.model)),
        ("model_with_odds".into(), scores(&s.model_with_odds)),
        ("market".into(), scores(&s.market)),
        ("bets".into(), Value::UInt(ledger.bets)),
        ("staked".into(), measured(ledger.staked())),
        ("profit".into(), measured(ledger.profit())),
        (
            "roi".into(),
            ledger.roi().map_or(Value::Null, Value::Number),
        ),
        ("roi_ci95".into(), interval(ledger.interval(seed))),
        ("max_drawdown".into(), measured(ledger.drawdown)),
    ]);
    let paired = |d: &Daily| {
        object([
            ("mean", d.mean().map_or(Value::Null, Value::Number)),
            ("ci95", interval(d.interval(seed))),
        ])
    };
    if cfg.report_blend {
        report.insert("recalibrated".into(), scores(&s.recalibrated));
        report.insert("blend".into(), scores(&s.blend));
        report.insert(
            "comparisons".into(),
            object([
                ("model_vs_market", paired(&s.comparisons[0])),
                ("blend_vs_market", paired(&s.comparisons[1])),
                ("blend_vs_recalibrated", paired(&s.comparisons[2])),
            ]),
        );
        if let Some([a, b]) = weights {
            report.insert(
                "blend_weights".into(),
                object([("model", Value::Number(a)), ("market", Value::Number(b))]),
            );
        }
    }
    if cfg.extended {
        report.insert(
            "flat".into(),
            object([
                ("bets", Value::UInt(s.flat.count)),
                ("days", Value::UInt(s.flat.days())),
                ("roi", s.flat.mean().map_or(Value::Null, Value::Number)),
                ("roi_ci95", interval(s.flat.interval(seed))),
            ]),
        );
    }
    if cfg.bet_at == BetAt::Open {
        report.insert(
            "closing_value".into(),
            object([
                ("count", Value::UInt(s.closing.count)),
                ("days", Value::UInt(s.closing.days())),
                ("mean", s.closing.mean().map_or(Value::Null, Value::Number)),
                ("ci95", interval(s.closing.interval(seed))),
            ]),
        );
    }
    Value::Object(report)
}

pub(super) fn encode(replay: Replay, cfg: &Config) -> Value {
    let sports = replay
        .by_sport
        .iter()
        .map(|(sport, s)| {
            let weights = replay.blends.get(sport).map_or([0., 1.], |b| b.weights());
            (sport.as_str().to_owned(), summary(s, cfg, Some(weights)))
        })
        .collect();
    let mut report = BTreeMap::from([
        ("mode".into(), Value::String(cfg.sim.mode.as_str().into())),
        ("by_sport".into(), Value::Object(sports)),
        ("overall".into(), summary(&replay.overall, cfg, None)),
    ]);
    if cfg.include_predictions {
        report.insert("predictions".into(), Value::Array(replay.predictions));
    }
    Value::Object(report)
}
