//! Offline walk-forward evaluation. Only a completed group can change ratings or cash.

mod blend;
mod elo;
mod json;
mod ratings;
mod settings;
mod stats;
mod training;

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::kelly::kelly_fraction_single;
use crate::{DomainError, JsonError, JsonValue, Outcome, OutcomeProbs, SimConfig};
use blend::Blend;
use elo::League;
pub use elo::Sport;
use ratings::{Model, Row};
pub use settings::starting_settings;
use settings::Settings;
use stats::{Summary, Ticket};
pub use training::Training;

#[derive(PartialEq)]
enum BetAt {
    Close,
    Open,
    Best,
}

#[derive(PartialEq)]
enum BetWith {
    Model,
    Blend,
    Market,
}

struct Config {
    sim: SimConfig,
    warmup_games: u64,
    min_edge: f64,
    margin_scaling: bool,
    season_gap_days: u64,
    season_regression: f64,
    bootstrap_seed: u64,
    include_predictions: bool,
    ratings_model: bool,
    ratings: BTreeMap<Sport, Settings>,
    score_from: u64,
    levels: Option<BTreeSet<String>>,
    lag: f64,
    bet_with: BetWith,
    bet_at: BetAt,
    report_blend: bool,
    extended: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            sim: SimConfig::virtual_default(1000.),
            warmup_games: 0,
            min_edge: 0.,
            margin_scaling: false,
            season_gap_days: 90,
            season_regression: 0.25,
            bootstrap_seed: 42,
            include_predictions: false,
            ratings_model: false,
            ratings: BTreeMap::new(),
            score_from: 0,
            levels: None,
            lag: 0.,
            bet_with: BetWith::Model,
            bet_at: BetAt::Close,
            report_blend: false,
            extended: false,
        }
    }
}

struct Game<'a> {
    sport: Sport,
    league: &'a str,
    event_id: &'a str,
    source: &'a str,
    start: u64,
    time_known: bool,
    home: &'a str,
    away: &'a str,
    neutral: bool,
    margin: Option<f64>,
    result: Option<Outcome>,
    level: &'a str,
    rating: Row,
    market: Option<OutcomeProbs>,
    closing: Option<OutcomeProbs>,
    offer: Option<Market>,
}

impl Game<'_> {
    fn day(&self) -> u64 {
        self.start / 86400
    }

    fn scored(&self) -> bool {
        self.result != Some(Outcome::Draw) || self.sport == Sport::Soccer
    }

    fn seconds(&self) -> i64 {
        self.start as i64 - 62_135_596_800 // Unix epoch, as in the reference clock.
    }

    fn available(&self, lag: f64) -> i64 {
        let delay = if !self.time_known && lag > 0. {
            86400.
        } else {
            lag
        };
        // All group starts and daily cutoffs fall on whole seconds.
        (self.seconds() as f64 + delay).ceil() as i64
    }
}

#[derive(Clone, Copy)]
struct Market {
    prices: [Option<f64>; 3],
    fair: OutcomeProbs,
}

impl Market {
    // Select a single positive expected return before looking at the result.
    fn select(
        &self,
        p: OutcomeProbs,
        cfg: &Config,
    ) -> Result<Option<(usize, f64, f64)>, DomainError> {
        let mut best = None;
        let mut best_edge = 0.;
        for (i, prob) in p.as_array().into_iter().enumerate() {
            if let Some(price) = self.prices[i] {
                let edge = prob * price - 1.;
                if edge >= cfg.min_edge && edge > best_edge {
                    let fraction = kelly_fraction_single(prob, price, &cfg.sim)?;
                    best = Some((i, price, fraction));
                    best_edge = edge;
                }
            }
        }
        Ok(best)
    }
}

fn groups<'a>(games: &'a [Game<'a>]) -> impl Iterator<Item = &'a [Game<'a>]> {
    games.chunk_by(|a, b| a.day() == b.day()).flat_map(|day| {
        let whole_day = day.iter().any(|g| !g.time_known);
        day.chunk_by(move |a, b| whole_day || a.start == b.start)
    })
}

struct Replay<'a> {
    leagues: BTreeMap<(Sport, &'a str), League<'a>>,
    ratings: BTreeMap<Sport, Model>,
    waiting: VecDeque<(i64, &'a Game<'a>, Outcome, OutcomeProbs)>,
    blends: BTreeMap<Sport, Blend>,
    by_sport: BTreeMap<Sport, Summary>,
    overall: Summary,
    predictions: Vec<JsonValue>,
}

impl<'a> Replay<'a> {
    fn group(&mut self, games: &'a [Game<'a>], cfg: &Config) -> Result<(), DomainError> {
        let now = games[0].seconds();
        if cfg.lag > 0. {
            self.release(now)?;
        }
        // Keep prediction order even when a later result would be available sooner.
        while self.waiting.front().is_some_and(|row| row.0 <= now) {
            let (_, game, result, p) = self.waiting.pop_front().unwrap();
            let league = self.leagues.get_mut(&(game.sport, game.league)).unwrap();
            if let Some(model) = self.ratings.get_mut(&game.sport) {
                model.update(&game.rating, result);
                league.played += 1;
            } else {
                league.update(game, result, p, cfg);
            }
        }
        for game in games {
            let sport = self
                .by_sport
                .entry(game.sport)
                .or_insert_with(|| Summary::new(cfg.sim.initial_bankroll));
            let eligible = cfg
                .levels
                .as_ref()
                .is_none_or(|levels| levels.contains(game.level));
            let counted = eligible && game.day() >= cfg.score_from;
            if counted {
                sport.games += 1;
                self.overall.games += 1;
            }
            let Some(result) = game.result else { continue };
            let league = self.leagues.entry((game.sport, game.league)).or_default();
            let p = if let Some(model) = self.ratings.get(&game.sport) {
                let p = model.predict(&game.rating);
                p.validate(1e-9)?;
                p
            } else {
                league.predict(game, cfg)
            };
            let available = game.available(cfg.lag);
            self.waiting.push_back((available, game, result, p));
            if !eligible {
                continue;
            }
            let pooled = game.market.filter(|_| cfg.report_blend).map(|market| {
                let blend = self.blends.entry(game.sport).or_default();
                blend.forecast(game, p, market, available)
            });
            if !counted || league.played < cfg.warmup_games {
                continue;
            }
            if cfg.include_predictions {
                self.predictions
                    .push(json::prediction(game, p, pooled, cfg.extended));
            }
            let forecast = match cfg.bet_with {
                BetWith::Model => Some(p),
                BetWith::Market => pooled.map(|(recalibrated, _)| recalibrated),
                BetWith::Blend => pooled.map(|(_, blend)| blend),
            };
            let selection = match (game.offer, forecast) {
                (Some(offer), Some(probs)) => offer.select(probs, cfg)?,
                _ => None,
            };
            for summary in [&mut *sport, &mut self.overall] {
                summary.predicted += 1;
                if game.scored() {
                    summary.record(game.day(), p, result, game.market, pooled);
                } else {
                    summary.void_draws += 1;
                }
                if let Some((index, price, fraction)) = selection {
                    let payout = if index == result.index() { price } else { 0. };
                    summary.ledger.pending.push(Ticket {
                        fraction,
                        available,
                        payout: game.scored().then_some(payout),
                    });
                    if cfg.extended && game.scored() {
                        summary.flat.add(game.day(), payout - 1.);
                        if let (BetAt::Open, Some(close)) = (&cfg.bet_at, game.closing) {
                            summary
                                .closing
                                .add(game.day(), price * close.as_array()[index] - 1.);
                        }
                    }
                }
            }
        }

        // One opening balance per ledger. No earlier row in this group can fund a bet.
        for summary in self.by_sport.values_mut().chain([&mut self.overall]) {
            summary.ledger.place(&cfg.sim, cfg.lag > 0.)?;
        }
        Ok(())
    }

    fn release(&mut self, now: i64) -> Result<(), DomainError> {
        for summary in self.by_sport.values_mut().chain([&mut self.overall]) {
            summary.ledger.release(now)?;
        }
        Ok(())
    }
}

/// Decode a shared games file, replay it in UTC order and return a deterministic report.
pub fn run(input: &JsonValue) -> Result<JsonValue, JsonError> {
    let json::Decoded {
        games,
        mut cfg,
        layouts,
    } = json::decode(input)?;
    let mut ratings = BTreeMap::new();
    if cfg.ratings_model {
        for (sport, layout) in layouts {
            let settings = cfg
                .ratings
                .remove(&sport)
                .unwrap_or_else(|| Settings::tuned(sport, cfg.levels.as_ref()));
            ratings.insert(sport, Model::new(settings, &layout));
        }
    }
    let mut replay = Replay {
        leagues: BTreeMap::new(),
        ratings,
        waiting: VecDeque::new(),
        blends: BTreeMap::new(),
        by_sport: BTreeMap::new(),
        overall: Summary::new(cfg.sim.initial_bankroll),
        predictions: Vec::new(),
    };
    for group in groups(&games) {
        replay.group(group, &cfg)?;
    }
    replay.release(i64::MAX)?;
    Ok(json::encode(replay, &cfg))
}
