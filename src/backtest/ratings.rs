//! Independent uncertain strengths, measured in units of score margin.

use std::collections::HashMap;

use super::settings::{Kind, Settings};
use crate::{Outcome, OutcomeProbs};

/// Resolve identities once. No names or maps are needed when replaying a trial.
#[derive(Default)]
pub(super) struct Names<'a> {
    keys: HashMap<(&'a str, &'a str, &'a str), usize>,
    levels: HashMap<&'a str, usize>,
}

impl<'a> Names<'a> {
    pub fn id(&mut self, kind: &'a str, pool: &'a str, name: &'a str) -> usize {
        let next = self.keys.len();
        *self.keys.entry((kind, pool, name)).or_insert(next)
    }

    pub fn level(&mut self, name: &'a str) -> usize {
        let next = self.levels.len();
        *self.levels.entry(name).or_insert(next)
    }

    pub fn layout(self) -> Layout {
        let mut levels = vec![String::new(); self.levels.len()];
        for (name, index) in self.levels {
            levels[index] = name.into();
        }
        Layout {
            size: self.keys.len(),
            levels,
        }
    }
}

pub(super) struct Layout {
    size: usize,
    levels: Vec<String>,
}

#[derive(Clone, Copy)]
pub(super) struct Row {
    pub day: i64,
    pub teams: [usize; 2],
    pub leads: [Option<usize>; 2],
    pub surface: Option<[usize; 2]>,
    pub host: Option<[usize; 2]>,
    pub level: usize,
    pub tier: u64,
    pub playoff: bool,
    pub atp_slam: bool,
    pub soccer: bool,
    pub margin: f64,
    /// Closing price as an expected margin in units of game noise, known only afterwards.
    pub price: Option<f64>,
}

#[derive(Clone, Copy, Default)]
struct Strength {
    mean: f64,
    variance: f64,
    day: i64,
    start: f64,
}

pub(super) struct Model {
    settings: Settings,
    levels: Vec<f64>,
    state: Vec<Option<Strength>>,
    /// Fading count of recent games and the day of the last one, per team.
    recent: Vec<(f64, i64)>,
}

impl Model {
    pub fn new(settings: Settings, layout: &Layout) -> Self {
        let levels = layout
            .levels
            .iter()
            .map(|name| settings.level_start.get(name).copied().unwrap_or_default())
            .collect();
        Self {
            settings,
            levels,
            state: vec![None; layout.size],
            recent: vec![(0., 0); layout.size],
        }
    }

    fn now(&self, id: usize, kind: Kind, start: f64, day: i64) -> Strength {
        let Some(mut s) = self.state[id] else {
            return Strength {
                mean: start,
                variance: kind.spread * kind.spread,
                day,
                start,
            };
        };
        // Local dates can run backwards across time zones.
        let gap = (day - s.day).max(0);
        if gap >= self.settings.break_days {
            s.mean = s.start + kind.kept * (s.mean - s.start);
            let kept = kind.kept * kind.kept;
            s.variance = kept * s.variance + (1. - kept) * kind.spread * kind.spread;
        }
        s.variance =
            (s.variance + kind.drift * gap as f64).min((kind.spread * kind.spread).max(s.variance));
        s.day = day;
        s
    }

    fn recent(&self, id: usize, day: i64) -> f64 {
        let (count, last) = self.recent[id];
        count * (-((day - last).max(0) as f64) / self.settings.activity.1).exp()
    }

    fn expected(&self, row: &Row, mut visit: impl FnMut(usize, f64, Strength)) -> (f64, f64) {
        let s = &self.settings;
        let start = -s.tier_gap * (row.tier - 1) as f64 + self.levels[row.level];
        let (mut margin, mut variance) = (0., 0.);
        let mut add = |id, sign, kind, start| {
            let part = self.now(id, kind, start, row.day);
            margin += sign * part.mean;
            variance += part.variance;
            visit(id, sign, part);
        };
        for (i, sign) in [1., -1.].into_iter().enumerate() {
            add(row.teams[i], sign, s.team, start);
            if let Some(id) = row.leads[i].filter(|_| s.lead.spread > 0.) {
                add(id, sign, s.lead, 0.);
            }
            if let Some(ids) = row.surface.filter(|_| s.surface.spread > 0.) {
                add(ids[i], sign, s.surface, 0.);
            }
        }
        if let Some([league, team]) = row.host {
            add(league, 1., s.league_home, s.home);
            if s.team_home.spread > 0. {
                add(team, 1., s.team_home, 0.);
            }
        }
        for (id, sign) in row.teams.into_iter().zip([1., -1.]) {
            let off = self.state[id].map_or(7, |team| row.day - team.day);
            if off <= 1 {
                margin -= sign * s.tired;
            } else if s.rested.0 != 0 && off >= s.rested.0 && off < s.break_days {
                margin += sign * s.rested.1;
            }
        }
        if s.activity.0 > 0. {
            // The square root makes the first games back count most.
            let [home, away] = row.teams.map(|id| self.recent(id, row.day).sqrt());
            margin += s.activity.0 * (home - away);
        }
        (margin, variance + s.noise_variance)
    }

    /// How much a playoff game or a best-of-five match stretches the expected margin.
    fn stretch(&self, row: &Row) -> f64 {
        let s = &self.settings;
        let playoff = if row.playoff { s.playoff_scale } else { 1. };
        playoff * if row.atp_slam { s.slam_scale } else { 1. }
    }

    pub fn predict(&self, row: &Row) -> OutcomeProbs {
        let (mut margin, variance) = self.expected(row, |_, _, _| {});
        let s = &self.settings;
        margin *= self.stretch(row);
        let spread = variance.sqrt();
        let chance = |x: f64| 1. / (1. + (-std::f64::consts::PI / 3_f64.sqrt() * x).exp());
        let home = chance((margin - s.draw_band) / spread);
        let away = chance((-margin - s.draw_band) / spread);
        OutcomeProbs {
            home,
            draw: if row.soccer {
                (1. - home - away).max(0.)
            } else {
                0.
            },
            away,
        }
    }

    pub fn update(&mut self, row: &Row, result: Outcome) {
        // Recompute at settlement: earlier updates in this group may have changed a strength.
        let mut parts = [(0, 0., Strength::default()); 8];
        let mut count = 0;
        let (margin, variance) = self.expected(row, |id, sign, part| {
            parts[count] = (id, sign, part);
            count += 1;
        });
        let stretch = self.stretch(row);
        let s = &self.settings;
        let won = 1. - result.index() as f64;
        let mut seen = row.margin.abs().powf(s.power).copysign(row.margin) + s.win_bonus * won;
        let mut noise = s.noise_variance;
        if let Some(price) = row.price.filter(|_| s.price.0 > 0.) {
            // The result and the closing price are two looks at one margin: weigh them
            // by how sure each is, then learn from both at once.
            let quoted = price * s.price.1 * s.noise_variance.sqrt() / stretch;
            let doubt = s.price.0 * s.price.0;
            seen = (seen * doubt + quoted * noise) / (doubt + noise);
            noise = doubt * noise / (doubt + noise);
        }
        let total = variance - s.noise_variance + noise;
        let surprise = (seen - margin) / total;
        for &(id, sign, mut part) in &parts[..count] {
            part.mean += sign * part.variance * surprise;
            part.variance -= part.variance * part.variance / total;
            self.state[id] = Some(part);
        }
        for id in row.teams {
            self.recent[id] = (self.recent(id, row.day) + 1., row.day);
        }
    }
}
