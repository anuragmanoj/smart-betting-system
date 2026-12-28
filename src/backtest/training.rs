//! Prepared single-sport groups for repeated, allocation-free rating updates.

use super::ratings::{Layout, Model, Row};
use super::settings::Settings;
use super::stats::Daily;
use super::{groups, json, Sport};
use crate::{JsonError, JsonValue, Outcome};

struct Game {
    row: Row,
    result: Outcome,
    target: bool,
}

/// The tuner scores only target games, but every finished game teaches the model. Games
/// without a price are often of another kind, so where prices exist they are no target.
pub struct Training {
    sport: Sport,
    layout: Layout,
    games: Vec<Game>,
    ends: Vec<(u64, usize)>,
    warm: u64,
    check: u64,
}

impl Training {
    /// Games from the `check` day onwards never enter `fit_loss`. Without it, all do.
    pub fn new(
        input: &JsonValue,
        sport: Sport,
        levels: &[&str],
        check: Option<&str>,
    ) -> Result<Self, JsonError> {
        let mut data = json::decode(input)?;
        let check = check.map(json::date).transpose()?;
        if data.layouts.len() != 1 || !data.layouts.contains_key(&sport) {
            return Err(JsonError("expected one matching sport".into()));
        }
        let priced = data.games.iter().any(|g| g.rating.price.is_some());
        let mut games = Vec::with_capacity(data.games.len());
        let mut ends = Vec::new();
        let mut dates = Vec::new();
        for group in groups(&data.games) {
            let day = group[0].day();
            for g in group {
                let Some(result) = g.result else { continue };
                let target = g.scored()
                    && (levels.is_empty() || levels.contains(&g.level))
                    && (!priced || g.rating.price.is_some());
                if target {
                    dates.push(day);
                }
                games.push(Game {
                    row: g.rating,
                    result,
                    target,
                });
            }
            ends.push((day, games.len()));
        }
        let warm = *dates
            .get(dates.len() / 6)
            .ok_or_else(|| JsonError("no target games".into()))?;
        if check.is_some_and(|day| warm >= day || dates.last().unwrap() < &day) {
            return Err(JsonError(
                "need target games in both fit and check years".into(),
            ));
        }
        Ok(Self {
            sport,
            layout: data.layouts.remove(&sport).unwrap(),
            games,
            ends,
            warm,
            check: check.unwrap_or(u64::MAX),
        })
    }

    fn replay(
        &self,
        settings: &[(&str, JsonValue)],
        from: u64,
        until: u64,
        mut score: impl FnMut(u64, f64),
    ) -> Result<(), JsonError> {
        let mut model = Model::new(Settings::parse(self.sport, settings)?, &self.layout);
        let mut start = 0;
        for &(day, end) in &self.ends {
            if day >= until {
                break;
            }
            let group = &self.games[start..end];
            if day >= from {
                for game in group.iter().filter(|g| g.target) {
                    let p = model.predict(&game.row).as_array()[game.result.index()];
                    if !p.is_finite() {
                        return Err(JsonError("invalid forecast".into()));
                    }
                    score(day, -p.max(1e-12).ln());
                }
            }
            for game in group {
                model.update(&game.row, game.result);
            }
            start = end;
        }
        Ok(())
    }

    pub fn fit_games(&self) -> usize {
        let mut start = 0;
        let mut count = 0;
        for &(day, end) in &self.ends {
            if (self.warm..self.check).contains(&day) {
                count += self.games[start..end].iter().filter(|g| g.target).count();
            }
            start = end;
        }
        count
    }

    pub fn fit_loss(&self, settings: &[(&str, JsonValue)]) -> f64 {
        let (mut total, mut count) = (0., 0usize);
        let status = self.replay(settings, self.warm, self.check, |_, loss| {
            total += loss;
            count += 1;
        });
        if status.is_err() {
            f64::INFINITY
        } else {
            total / count as f64
        }
    }

    /// Check-year games and their mean loss under `new` minus `old`, with a 95% interval.
    pub fn compare(
        &self,
        old: &[(&str, JsonValue)],
        new: &[(&str, JsonValue)],
    ) -> Result<(u64, f64, [f64; 2]), JsonError> {
        let mut before = Vec::new();
        self.replay(old, self.check, u64::MAX, |_, loss| before.push(loss))?;
        let mut before = before.into_iter();
        let mut difference = Daily::default();
        self.replay(new, self.check, u64::MAX, |day, loss| {
            difference.add(day, loss - before.next().unwrap());
        })?;
        let mean = difference
            .mean()
            .ok_or_else(|| JsonError("no games in the check years".into()))?;
        Ok((difference.count, mean, difference.interval(42).unwrap()))
    }
}
