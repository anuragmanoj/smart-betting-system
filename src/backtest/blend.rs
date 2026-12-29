//! Walk-forward geometric pooling and its market-only baseline.

use super::{Game, Waiting};
use crate::OutcomeProbs;

// A closing market is nearly right. This pull equals a prior spread of 0.05 on each
// weight, so a larger correction needs thousands of games behind it.
const PULL: f64 = 400.;
const MIN_PAST: usize = 200;
const REFIT: i64 = 30 * 86400;

// Every refit revisits the full history, so keep the log probabilities.
struct Logs {
    model: [f64; 3],
    market: [f64; 3],
    has_draw: bool,
}

impl Logs {
    fn new(model: OutcomeProbs, market: OutcomeProbs) -> Self {
        let log = |p: f64| p.max(1e-12).ln();
        Self {
            model: model.as_array().map(log),
            market: market.as_array().map(log),
            has_draw: market.draw > 0.,
        }
    }

    fn pool(&self, [a, b]: [f64; 2]) -> [f64; 3] {
        let mut logs = [0, 1, 2].map(|i| a * self.model[i] + b * self.market[i]);
        if !self.has_draw {
            logs[1] = f64::NEG_INFINITY;
        }
        let top = logs[0].max(logs[1]).max(logs[2]);
        let weights = logs.map(|v| (v - top).exp());
        let total: f64 = weights.iter().sum();
        weights.map(|w| w / total)
    }
}

fn fit(past: &[(Logs, usize)], free_a: bool) -> [f64; 2] {
    // Always from the original market, so earlier refits leave no trace in this one.
    let (mut a, mut b) = (0., 1.);
    for _ in 0..20 {
        // The penalty pulls the two weights toward the original market.
        let (mut ga, mut gb) = (PULL * a, PULL * (b - 1.));
        let (mut aa, mut ab, mut bb) = (PULL, 0., PULL);
        for (row, outcome) in past {
            let (mut mx, mut my, mut xx, mut xy, mut yy) = (0., 0., 0., 0., 0.);
            for (i, w) in row.pool([a, b]).into_iter().enumerate() {
                let (x, y) = (row.model[i], row.market[i]);
                mx += w * x;
                my += w * y;
                xx += w * x * x;
                xy += w * x * y;
                yy += w * y * y;
            }
            ga += mx - row.model[*outcome];
            gb += my - row.market[*outcome];
            aa += xx - mx * mx;
            ab += xy - mx * my;
            bb += yy - my * my;
        }
        let (da, db) = if free_a {
            let det = aa * bb - ab * ab;
            ((bb * ga - ab * gb) / det, (aa * gb - ab * ga) / det)
        } else {
            (0., gb / bb)
        };
        a -= da;
        b -= db;
        if da.abs() + db.abs() < 1e-10 {
            break;
        }
    }
    [a, b]
}

pub(super) struct Blend {
    past: Vec<(Logs, usize)>,
    waiting: Waiting<(Logs, usize)>,
    weights: [f64; 2],
    alone: [f64; 2],
    period: i64,
}

impl Default for Blend {
    fn default() -> Self {
        Self {
            past: Vec::new(),
            waiting: Waiting::new(),
            weights: [0., 1.],
            alone: [0., 1.],
            period: i64::MIN,
        }
    }
}

impl Blend {
    pub fn forecast(
        &mut self,
        game: &Game,
        own: OutcomeProbs,
        market: OutcomeProbs,
        available: i64,
    ) -> (OutcomeProbs, OutcomeProbs) {
        // Refits follow the calendar, so no result can bring one forward or put it off.
        let period = game.seconds().div_euclid(REFIT);
        if period != self.period {
            self.period = period;
            while let Some(row) = self.waiting.pop(period * REFIT) {
                self.past.push(row);
            }
            if self.past.len() >= MIN_PAST {
                self.weights = fit(&self.past, true);
                self.alone = fit(&self.past, false);
            }
        }
        let row = Logs::new(own, market);
        let pair = (
            OutcomeProbs::from_array(row.pool(self.alone)),
            OutcomeProbs::from_array(row.pool(self.weights)),
        );
        if let Some(result) = game.settled() {
            self.waiting.push(available, (row, result.index()));
        }
        pair
    }

    pub fn weights(&self) -> [f64; 2] {
        self.weights
    }
}
