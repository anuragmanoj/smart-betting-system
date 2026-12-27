//! Proper scores and virtual bankroll accounting at settlement boundaries.

use crate::{DomainError, Outcome, OutcomeProbs, SimConfig};

#[derive(Default)]
pub(super) struct Scores {
    pub games: u64,
    pub log_loss: f64,
    pub brier: f64,
}

impl Scores {
    pub fn record(&mut self, probs: OutcomeProbs, outcome: Outcome) {
        let p = probs.as_array();
        self.games += 1;
        self.log_loss -= p[outcome.index()].max(1e-12).ln();
        for (i, value) in p.iter().enumerate() {
            let target = if i == outcome.index() { 1. } else { 0. };
            self.brier += (value - target).powi(2);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Ticket {
    pub fraction: f64,
    /// Decimal price for a win, zero for a loss. A push only reserves exposure.
    pub payout: Option<f64>,
}

// Compensate summation error near full exposure (e.g. ten fractions of 0.1).
fn sum_fractions(tickets: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut error) = (0., 0.);
    for fraction in tickets {
        let corrected = fraction - error;
        let next = sum + corrected;
        error = (next - sum) - corrected;
        sum = next;
    }
    sum
}

#[derive(Default, Clone, Copy)]
struct Flow {
    staked: f64,
    profit: f64,
}

impl Flow {
    fn add(&mut self, other: Self) {
        self.staked += other.staked;
        self.profit += other.profit;
    }

    fn roi(self) -> f64 {
        self.profit / self.staked
    }
}

pub(super) struct Ledger {
    pub bets: u64,
    pub drawdown: f64,
    balance: f64,
    peak: f64,
    total: Flow,
    groups: Vec<Flow>,
    pub pending: Vec<Ticket>,
}

impl Ledger {
    pub fn new(initial: f64) -> Self {
        Self {
            bets: 0,
            drawdown: 0.,
            balance: initial,
            peak: initial,
            total: Flow::default(),
            groups: Vec::new(),
            pending: Vec::new(),
        }
    }

    pub fn settle(&mut self, cfg: &SimConfig) -> Result<(), DomainError> {
        if self.pending.is_empty() || self.balance == 0. {
            self.pending.clear();
            return Ok(());
        }
        let exposure = |void| {
            sum_fractions(
                self.pending
                    .iter()
                    .filter(|bet| bet.payout.is_none() == void)
                    .map(|bet| bet.fraction),
            )
        };
        let risk = exposure(false);
        let divisor = (risk + exposure(true)).max(1.);
        // Compute total risk once, so a fully allocated loss leaves exactly zero.
        let staked = self.balance * (risk / divisor);
        let mut payout = 0.;
        for ticket in self.pending.drain(..) {
            let stake = self.balance * (ticket.fraction / divisor);
            cfg.validate_stake(stake, self.balance)?;
            if let Some(price) = ticket.payout {
                if stake == 0. && ticket.fraction > 0. {
                    return Err(DomainError::InvalidParams("backtest stake underflow"));
                }
                if stake > 0. {
                    self.bets += 1;
                    payout += stake * price;
                }
            }
        }
        if staked > 0. {
            let group = Flow {
                staked,
                profit: payout - staked,
            };
            self.total.add(group);
            self.groups.push(group);
            let next = (self.balance - staked) + payout;
            if !next.is_finite() || !self.total.profit.is_finite() || !self.total.staked.is_finite()
            {
                return Err(DomainError::InvalidParams("non-finite backtest settlement"));
            }
            self.balance = next;
            self.peak = self.peak.max(self.balance);
            self.drawdown = self.drawdown.max((self.peak - self.balance) / self.peak);
        }
        Ok(())
    }

    pub fn staked(&self) -> f64 {
        self.total.staked
    }

    pub fn profit(&self) -> f64 {
        self.total.profit
    }

    pub fn roi(&self) -> Option<f64> {
        (self.bets > 0).then(|| self.total.roi())
    }

    /// Paired percentile bootstrap on realized (stake, profit) settlement blocks.
    pub fn interval(&self, mut seed: u64) -> Option<[f64; 2]> {
        const SAMPLES: usize = 2000;
        let n = self.groups.len();
        if n < 2 {
            return None;
        }
        // A very large settlement can appear n times in a resample. A common
        // power-of-two scale preserves the ratio and avoids overflowing sums.
        let limit = f64::MAX / (2. * n as f64);
        let scaled: Vec<_>;
        let blocks = if self
            .groups
            .iter()
            .any(|g| g.staked > limit || g.profit.abs() > limit)
        {
            let scale = 0.5 / n.next_power_of_two() as f64;
            scaled = self
                .groups
                .iter()
                .map(|g| Flow {
                    staked: g.staked * scale,
                    profit: g.profit * scale,
                })
                .collect();
            &scaled
        } else {
            &self.groups
        };
        let mut samples = Vec::with_capacity(SAMPLES);
        for _ in 0..SAMPLES {
            let mut sample = Flow::default();
            for _ in 0..n {
                // SplitMix64 with a multiply-high mapping into [0, n).
                seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                let mut x = seed;
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                x ^= x >> 31;
                let index = ((u128::from(x) * n as u128) >> 64) as usize;
                sample.add(blocks[index]);
            }
            samples.push(sample.roi());
        }
        samples.sort_unstable_by(f64::total_cmp);
        Some([samples[SAMPLES / 40], samples[SAMPLES - 1 - SAMPLES / 40]])
    }
}

pub(super) struct Summary {
    pub games: u64,
    pub predicted: u64,
    pub void_draws: u64,
    pub model: Scores,
    pub model_with_odds: Scores,
    pub market: Scores,
    pub ledger: Ledger,
}

impl Summary {
    pub fn new(initial: f64) -> Self {
        Self {
            games: 0,
            predicted: 0,
            void_draws: 0,
            model: Scores::default(),
            model_with_odds: Scores::default(),
            market: Scores::default(),
            ledger: Ledger::new(initial),
        }
    }
}
