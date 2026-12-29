//! One sport as a fixed list of forecasts and lessons, for fast repeated replays.

use super::ratings::{Layout, Model, Row};
use super::settings::Settings;
use super::stats::Daily;
use super::{groups, json, Sport, Waiting};
use crate::{JsonError, JsonValue, Outcome};

struct Game {
    row: Row,
    result: Outcome,
}

/// On `day`, forecast a target game or learn the result of a game that is over.
struct Step {
    day: u64,
    game: usize,
    learn: bool,
}

/// The tuner scores only target games, but every finished game teaches the model. Games
/// without a price are often of another kind, so where prices exist they are no target.
pub struct Training {
    sport: Sport,
    layout: Layout,
    games: Vec<Game>,
    steps: Vec<Step>,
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
        let mut steps = Vec::with_capacity(2 * data.games.len());
        let mut waiting = Waiting::new();
        for group in groups(&data.games) {
            let day = group[0].day();
            while let Some(game) = waiting.pop(group[0].seconds()) {
                steps.push(Step {
                    day,
                    game,
                    learn: true,
                });
            }
            for g in group {
                let Some(result) = g.result else { continue };
                if g.settled().is_some()
                    && (levels.is_empty() || levels.contains(&g.level))
                    && (!priced || g.rating.price.is_some())
                {
                    steps.push(Step {
                        day,
                        game: games.len(),
                        learn: false,
                    });
                }
                waiting.push(g.available(data.cfg.lag), games.len());
                games.push(Game {
                    row: g.rating,
                    result,
                });
            }
        }
        let dates: Vec<_> = steps.iter().filter(|s| !s.learn).map(|s| s.day).collect();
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
            steps,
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
        for step in self.steps.iter().take_while(|s| s.day < until) {
            let game = &self.games[step.game];
            if step.learn {
                model.update(&game.row, game.result);
            } else if step.day >= from {
                let p = model.predict(&game.row).as_array()[game.result.index()];
                if !p.is_finite() {
                    return Err(JsonError("invalid forecast".into()));
                }
                score(step.day, -p.max(1e-12).ln());
            }
        }
        Ok(())
    }

    pub fn fit_games(&self) -> usize {
        let fit = self.warm..self.check;
        self.steps
            .iter()
            .filter(|s| !s.learn && fit.contains(&s.day))
            .count()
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
        let (Some(mean), Some(interval)) = (difference.mean(), difference.interval(42)) else {
            return Err(JsonError("the check years need games on two days".into()));
        };
        Ok((difference.count, mean, interval))
    }
}
