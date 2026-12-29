//! Online ratings, isolated by sport and league.

use std::collections::BTreeMap;

use super::{Config, Game};
use crate::{Outcome, OutcomeProbs};

/// Supported sports and their canonical names in a games file.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub enum Sport {
    Soccer,
    Basketball,
    AmericanFootball,
    IceHockey,
    Baseball,
    Tennis,
    Cricket,
}

impl Sport {
    pub const ALL: [Self; 7] = [
        Self::Soccer,
        Self::Basketball,
        Self::AmericanFootball,
        Self::IceHockey,
        Self::Baseball,
        Self::Tennis,
        Self::Cricket,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Soccer => "soccer",
            Self::Basketball => "basketball",
            Self::AmericanFootball => "american_football",
            Self::IceHockey => "ice_hockey",
            Self::Baseball => "baseball",
            Self::Tennis => "tennis",
            Self::Cricket => "cricket",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|sport| sport.as_str() == name)
    }

    // Starting assumptions (K, home advantage in Elo points, margin unit).
    fn defaults(self) -> (f64, f64, f64) {
        match self {
            Self::Soccer => (20., 60., 1.),
            Self::Basketball => (20., 65., 10.),
            Self::AmericanFootball => (32., 55., 7.),
            Self::IceHockey => (16., 35., 2.),
            Self::Baseball => (8., 25., 3.),
            Self::Tennis => (24., 0., 1.),
            Self::Cricket => (20., 40., 30.),
        }
    }

    /// Pre-game probabilities given the difference between the two ratings.
    pub fn probabilities(self, difference: f64, neutral: bool) -> OutcomeProbs {
        let advantage = if neutral { 0. } else { self.defaults().1 };
        let p = 1. / (1. + 10_f64.powf(-(difference + advantage) / 400.));
        // Davidson draw weight gives 25% draws between equal neutral sides.
        let draw_weight = if self == Self::Soccer {
            (2. / 3.) * (p * (1. - p)).sqrt()
        } else {
            0.
        };
        let total = 1. + draw_weight;
        OutcomeProbs {
            home: p / total,
            draw: draw_weight / total,
            away: (1. - p) / total,
        }
    }
}

/// Ratings are offsets from the common initial rating, so regression targets zero.
#[derive(Default)]
pub(super) struct League<'a> {
    pub played: u64,
    ratings: BTreeMap<&'a str, (f64, u64)>,
}

impl<'a> League<'a> {
    fn rating(&self, team: &str, day: u64, cfg: &Config) -> f64 {
        match self.ratings.get(team) {
            None => 0.,
            Some(&(value, last)) if day - last >= cfg.season_gap_days => {
                value * (1. - cfg.season_regression)
            }
            Some(&(value, _)) => value,
        }
    }

    pub fn predict(&self, game: &Game, cfg: &Config) -> OutcomeProbs {
        let home = self.rating(game.home, game.day(), cfg);
        let away = self.rating(game.away, game.day(), cfg);
        game.sport.probabilities(home - away, game.neutral)
    }

    /// All deltas use frozen expectations, even for multiple games by one team.
    pub fn update(&mut self, game: &Game<'a>, outcome: Outcome, p: OutcomeProbs, cfg: &Config) {
        let actual = match outcome {
            Outcome::Home => 1.,
            Outcome::Draw => 0.5,
            Outcome::Away => 0.,
        };
        let (k, _, unit) = game.sport.defaults();
        let multiplier = if cfg.margin_scaling && outcome != Outcome::Draw {
            (1. + 0.5 * (game.margin.unwrap_or(0.) / unit).ln_1p()).min(2.)
        } else {
            1.
        };
        let delta = k * multiplier * (actual - (p.home + 0.5 * p.draw));
        for (team, change) in [(game.home, delta), (game.away, -delta)] {
            // Updating the date here applies regression just once per gap.
            let rating = self.rating(team, game.day(), cfg);
            self.ratings.insert(team, (rating + change, game.day()));
        }
        self.played += 1;
    }
}
