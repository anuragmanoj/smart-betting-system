//! Proper scores and virtual bankroll accounting at settlement boundaries.

use std::collections::BTreeMap;

use crate::{DomainError, Outcome, OutcomeProbs, SimConfig};

#[derive(Default)]
pub(super) struct Scores {
    pub games: u64,
    pub log_loss: f64,
    pub brier: f64,
}

impl Scores {
    pub fn record(&mut self, probs: OutcomeProbs, outcome: Outcome) -> f64 {
        let p = probs.as_array();
        self.games += 1;
        let loss = -p[outcome.index()].max(1e-12).ln();
        self.log_loss += loss;
        for (i, value) in p.iter().enumerate() {
            let target = if i == outcome.index() { 1. } else { 0. };
            self.brier += (value - target).powi(2);
        }
        loss
    }
}

#[derive(Clone, Copy)]
pub(super) struct Ticket {
    pub fraction: f64,
    pub available: i64,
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

struct OpenBet {
    group: usize,
    stake: f64,
    payout: Option<f64>,
}

pub(super) struct Ledger {
    pub bets: u64,
    pub drawdown: f64,
    balance: f64,
    reserved: f64,
    open: BTreeMap<i64, Vec<OpenBet>>,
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
            reserved: 0.,
            open: BTreeMap::new(),
            peak: initial,
            total: Flow::default(),
            groups: Vec::new(),
            pending: Vec::new(),
        }
    }

    pub fn place(&mut self, cfg: &SimConfig, delayed: bool) -> Result<(), DomainError> {
        if self.pending.is_empty() || self.balance == 0. {
            self.pending.clear();
            return Ok(());
        }
        // A future push also ties up cash. Preserve the immediate ledger's
        // separate sums for risk and refunds when there is no delay.
        let (risk, exposure) = if delayed {
            let all = sum_fractions(self.pending.iter().map(|t| t.fraction));
            (all, all)
        } else {
            let fractions = |void| {
                sum_fractions(
                    self.pending
                        .iter()
                        .filter(|t| t.payout.is_none() == void)
                        .map(|t| t.fraction),
                )
            };
            let risk = fractions(false);
            (risk, risk + fractions(true))
        };
        let divisor = exposure.max(1.);
        // Debit once so a fully allocated group leaves exactly zero free.
        let staked = self.balance * (risk / divisor);
        let mut payout = 0.;
        for ticket in self.pending.drain(..) {
            let stake = self.balance * (ticket.fraction / divisor);
            cfg.validate_stake(stake, self.balance)?;
            if stake == 0. {
                if ticket.fraction > 0. && (delayed || ticket.payout.is_some()) {
                    return Err(DomainError::InvalidParams("backtest stake underflow"));
                }
                continue;
            }
            if delayed {
                self.open
                    .entry(ticket.available)
                    .or_default()
                    .push(OpenBet {
                        group: self.groups.len(),
                        stake,
                        payout: ticket.payout,
                    });
            } else if let Some(price) = ticket.payout {
                self.bets += 1;
                payout += stake * price;
            }
        }
        if staked > 0. {
            self.balance -= staked;
            if delayed {
                self.reserved += staked;
                self.groups.push(Flow::default());
            } else {
                let group = Flow {
                    staked,
                    profit: payout - staked,
                };
                self.total.add(group);
                self.groups.push(group);
                self.balance += payout;
                self.mark_equity()?;
            }
        }
        Ok(())
    }

    pub fn release(&mut self, now: i64) -> Result<(), DomainError> {
        // Mixed date-only and timed games can settle in a different order from placement.
        while self
            .open
            .first_key_value()
            .is_some_and(|(&time, _)| time <= now)
        {
            let (_, bets) = self.open.pop_first().unwrap();
            for bet in bets {
                self.reserved -= bet.stake;
                let Some(price) = bet.payout else {
                    self.balance += bet.stake;
                    continue;
                };
                let payout = bet.stake * price;
                self.balance += payout;
                self.bets += 1;
                let flow = Flow {
                    staked: bet.stake,
                    profit: payout - bet.stake,
                };
                self.groups[bet.group].add(flow);
                self.total.add(flow);
            }
            if self.open.is_empty() {
                self.reserved = 0.;
            }
            self.mark_equity()?;
        }
        Ok(())
    }

    fn mark_equity(&mut self) -> Result<(), DomainError> {
        let equity = self.balance + self.reserved;
        if !equity.is_finite() || !self.total.profit.is_finite() || !self.total.staked.is_finite() {
            return Err(DomainError::InvalidParams("non-finite backtest settlement"));
        }
        self.peak = self.peak.max(equity);
        self.drawdown = self.drawdown.max((self.peak - equity) / self.peak);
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
    pub fn interval(&self, seed: u64) -> Option<[f64; 2]> {
        // A group containing only refunds has no realized stake.
        let blocks: Vec<_> = self
            .groups
            .iter()
            .copied()
            .filter(|g| g.staked > 0.)
            .collect();
        (blocks.len() >= 2).then(|| interval(&blocks, seed))
    }
}

fn interval(groups: &[Flow], mut seed: u64) -> [f64; 2] {
    const SAMPLES: usize = 2000;
    let n = groups.len();
    // A very large settlement can appear n times in a resample. A common
    // power-of-two scale preserves the ratio and avoids overflowing sums.
    let limit = f64::MAX / (2. * n as f64);
    let scaled: Vec<_>;
    let blocks = if groups
        .iter()
        .any(|g| g.staked > limit || g.profit.abs() > limit)
    {
        let scale = 0.5 / n.next_power_of_two() as f64;
        scaled = groups
            .iter()
            .map(|g| Flow {
                staked: g.staked * scale,
                profit: g.profit * scale,
            })
            .collect();
        &scaled
    } else {
        groups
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
    [samples[SAMPLES / 40], samples[SAMPLES - 1 - SAMPLES / 40]]
}

// One unit of weight per observation, sampled in whole UTC days.
#[derive(Default)]
pub(super) struct Daily {
    pub count: u64,
    sum: f64,
    last: Option<u64>,
    blocks: Vec<Flow>,
}

impl Daily {
    pub fn add(&mut self, day: u64, value: f64) {
        if self.last != Some(day) {
            self.blocks.push(Flow::default());
            self.last = Some(day);
        }
        self.blocks.last_mut().unwrap().add(Flow {
            staked: 1.,
            profit: value,
        });
        self.count += 1;
        self.sum += value;
    }

    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }

    pub fn interval(&self, seed: u64) -> Option<[f64; 2]> {
        match self.blocks.len() {
            0 => None,
            1 => Some([self.blocks[0].roi(); 2]),
            _ => Some(interval(&self.blocks, seed)),
        }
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
    pub recalibrated: Scores,
    pub blend: Scores,
    pub comparisons: [Daily; 3],
    pub flat: Daily,
    pub closing: Daily,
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
            recalibrated: Scores::default(),
            blend: Scores::default(),
            comparisons: Default::default(),
            flat: Daily::default(),
            closing: Daily::default(),
        }
    }

    pub fn record(
        &mut self,
        day: u64,
        p: OutcomeProbs,
        result: Outcome,
        market: Option<OutcomeProbs>,
        pooled: Option<(OutcomeProbs, OutcomeProbs)>,
    ) {
        let model = self.model.record(p, result);
        if let Some(fair) = market {
            self.model_with_odds.record(p, result);
            let baseline = self.market.record(fair, result);
            if let Some((alone, mix)) = pooled {
                let recalibrated = self.recalibrated.record(alone, result);
                let blend = self.blend.record(mix, result);
                self.comparisons[0].add(day, model - baseline);
                self.comparisons[1].add(day, blend - baseline);
                self.comparisons[2].add(day, blend - recalibrated);
            }
        }
    }
}
