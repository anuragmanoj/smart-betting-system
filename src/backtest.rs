//! Offline walk-forward evaluation. Only a completed group can change ratings or cash.

mod elo;
mod json;
mod stats;

use std::collections::BTreeMap;

use crate::kelly::kelly_fraction_single;
use crate::{DomainError, JsonError, JsonValue, Outcome, OutcomeProbs, SimConfig};
use elo::League;
pub use elo::Sport;
use stats::{Summary, Ticket};

struct Config {
    sim: SimConfig,
    warmup_games: u64,
    min_edge: f64,
    margin_scaling: bool,
    season_gap_days: u64,
    season_regression: f64,
    bootstrap_seed: u64,
    include_predictions: bool,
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
    market: Option<Market>,
}

impl Game<'_> {
    fn day(&self) -> u64 {
        self.start / 86400
    }
}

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

struct Replay<'a> {
    leagues: BTreeMap<(Sport, &'a str), League<'a>>,
    by_sport: BTreeMap<Sport, Summary>,
    overall: Summary,
    predictions: Vec<JsonValue>,
}

impl<'a> Replay<'a> {
    fn group(&mut self, games: &[Game<'a>], cfg: &Config) -> Result<(), DomainError> {
        let mut updates = Vec::with_capacity(games.len());
        for game in games {
            let sport = self
                .by_sport
                .entry(game.sport)
                .or_insert_with(|| Summary::new(cfg.sim.initial_bankroll));
            sport.games += 1;
            self.overall.games += 1;
            let Some(result) = game.result else { continue };
            let key = (game.sport, game.league);
            let league = self.leagues.entry(key).or_default();
            let p = league.predict(game, cfg);
            updates.push((key, game, result, p));
            if league.played < cfg.warmup_games {
                continue;
            }
            if cfg.include_predictions {
                self.predictions.push(json::prediction(game, p));
            }
            let void = result == Outcome::Draw && game.sport != Sport::Soccer;
            let selection = match &game.market {
                Some(market) => market.select(p, cfg)?,
                None => None,
            };
            for summary in [&mut *sport, &mut self.overall] {
                summary.predicted += 1;
                if void {
                    summary.void_draws += 1;
                } else {
                    summary.model.record(p, result);
                    if let Some(market) = &game.market {
                        summary.model_with_odds.record(p, result);
                        summary.market.record(market.fair, result);
                    }
                }
                if let Some((index, price, fraction)) = selection {
                    let payout = if index == result.index() { price } else { 0. };
                    summary.ledger.pending.push(Ticket {
                        fraction,
                        payout: (!void).then_some(payout),
                    });
                }
            }
        }

        // One opening balance per ledger. No earlier row in this group can fund a bet.
        self.overall.ledger.settle(&cfg.sim)?;
        for summary in self.by_sport.values_mut() {
            summary.ledger.settle(&cfg.sim)?;
        }
        for (key, game, result, p) in updates {
            self.leagues
                .get_mut(&key)
                .unwrap()
                .update(game, result, p, cfg);
        }
        Ok(())
    }
}

/// Decode a shared games file, replay it in UTC order and return a deterministic report.
pub fn run(input: &JsonValue) -> Result<JsonValue, JsonError> {
    let (mut games, cfg) = json::decode(input)?;
    games.sort_unstable_by_key(|g| (g.start, g.event_id, g.source));
    let mut replay = Replay {
        leagues: BTreeMap::new(),
        by_sport: BTreeMap::new(),
        overall: Summary::new(cfg.sim.initial_bankroll),
        predictions: Vec::new(),
    };
    for day in games.chunk_by(|a, b| a.day() == b.day()) {
        if day.iter().any(|g| !g.time_known) {
            replay.group(day, &cfg)?;
        } else {
            for group in day.chunk_by(|a, b| a.start == b.start) {
                replay.group(group, &cfg)?;
            }
        }
    }
    Ok(json::encode(replay, &cfg))
}
