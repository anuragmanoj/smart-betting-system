//! Market overround devigging, fractional Kelly sizing, and virtual bankroll simulation.

use crate::domain::{DomainError, MarketOdds, Outcome, OutcomeProbs, SimConfig};

/// Method used to strip bookmaker overround from 1X2 decimal odds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevigMethod {
    #[default]
    Multiplicative,
    Shin,
}

impl DevigMethod {
    /// Parse devigging method name (`"multiplicative"` or `"shin"`).
    pub fn parse(raw: &str) -> Result<Self, DomainError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "multiplicative" | "mult" | "proportional" => Ok(Self::Multiplicative),
            "shin" => Ok(Self::Shin),
            other => Err(DomainError::InvalidOutcome(format!("devig:{other}"))),
        }
    }

    /// Return the canonical serialized name.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Multiplicative => "multiplicative",
            Self::Shin => "shin",
        }
    }
}

/// Remove bookmaker overround via multiplicative normalization `p_k = (1/o_k) / sum(1/o_j)`.
pub fn devig_multiplicative(odds: &MarketOdds) -> Result<OutcomeProbs, DomainError> {
    odds.validate()?;
    let inv = [1.0 / odds.home, 1.0 / odds.draw, 1.0 / odds.away];
    let sum = inv[0] + inv[1] + inv[2];
    let probs = OutcomeProbs::from_array([inv[0] / sum, inv[1] / sum, inv[2] / sum]);
    probs.validate(1e-9)?;
    Ok(probs)
}

/// Remove bookmaker overround via Shin's insider-trading proportion `z` solver.
///
/// Uses a rationalized numerator so evaluation remains numerically stable as `z -> 1`.
/// Returns `(fair_probabilities, z)`. For zero or negative overround (`sum(1/o) <= 1`),
/// falls back to multiplicative normalization with `z = 0.0`.
pub fn devig_shin(odds: &MarketOdds) -> Result<(OutcomeProbs, f64), DomainError> {
    odds.validate()?;
    let pi = [1.0 / odds.home, 1.0 / odds.draw, 1.0 / odds.away];
    let sum_pi = pi[0] + pi[1] + pi[2];
    if sum_pi <= 1.0 + 1e-12 {
        let probs = devig_multiplicative(odds)?;
        return Ok((probs, 0.0));
    }

    let u = [
        (pi[0] * pi[0]) / sum_pi,
        (pi[1] * pi[1]) / sum_pi,
        (pi[2] * pi[2]) / sum_pi,
    ];
    let eval_probs = |z: f64| -> [f64; 3] {
        let four_one_minus_z = 4.0 * (1.0 - z);
        [
            2.0 * u[0] / ((z * z + four_one_minus_z * u[0]).sqrt() + z),
            2.0 * u[1] / ((z * z + four_one_minus_z * u[1]).sqrt() + z),
            2.0 * u[2] / ((z * z + four_one_minus_z * u[2]).sqrt() + z),
        ]
    };

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let p = eval_probs(mid);
        let diff = (p[0] + p[1] + p[2]) - 1.0;
        if diff > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-14 {
            break;
        }
    }

    let z = 0.5 * (lo + hi);
    let raw = eval_probs(z);
    let total = raw[0] + raw[1] + raw[2];
    let probs = OutcomeProbs::from_array([raw[0] / total, raw[1] / total, raw[2] / total]);
    probs.validate(1e-9)?;
    Ok((probs, z))
}

/// Devig 1X2 decimal odds using the requested method.
pub fn devig_odds(odds: &MarketOdds, method: DevigMethod) -> Result<OutcomeProbs, DomainError> {
    match method {
        DevigMethod::Multiplicative => devig_multiplicative(odds),
        DevigMethod::Shin => Ok(devig_shin(odds)?.0),
    }
}

/// Compute capped fractional Kelly bankroll fraction for a single outcome.
///
/// Returns `0.0` when odds `<= 1.0`, probability is non-positive, edge is non-positive,
/// or inputs are non-finite.
pub fn kelly_fraction_single(
    prob: f64,
    decimal_odds: f64,
    config: &SimConfig,
) -> Result<f64, DomainError> {
    config.validate()?;
    if !prob.is_finite()
        || !decimal_odds.is_finite()
        || prob <= 0.0
        || prob > 1.0
        || decimal_odds <= 1.0
    {
        return Ok(0.0);
    }
    let b = decimal_odds - 1.0;
    let raw = (prob * decimal_odds - 1.0) / b;
    if !raw.is_finite() || raw <= 0.0 {
        return Ok(0.0);
    }
    Ok((config.kelly_fraction * raw).min(config.max_stake_pct))
}

/// Compute fractional Kelly fractions for `[home, draw, away]`, guaranteeing
/// each entry is in `[0.0, max_stake_pct]` and `sum(f_k) <= max_stake_pct`.
pub fn kelly_fractions_1x2(
    probs: &OutcomeProbs,
    odds: &MarketOdds,
    config: &SimConfig,
) -> Result<[f64; 3], DomainError> {
    config.validate()?;
    probs.validate(1e-6)?;
    odds.validate()?;

    let p = probs.as_array();
    let o = odds.as_array();
    let mut fracs = [
        kelly_fraction_single(p[0], o[0], config)?,
        kelly_fraction_single(p[1], o[1], config)?,
        kelly_fraction_single(p[2], o[2], config)?,
    ];
    let total = fracs[0] + fracs[1] + fracs[2];
    if total > config.max_stake_pct {
        let scale = config.max_stake_pct / total;
        for f in &mut fracs {
            *f *= scale;
        }
    }
    Ok(fracs)
}

/// Input event for sequential virtual bankroll simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimEvent {
    pub model_probs: OutcomeProbs,
    pub odds: MarketOdds,
    pub outcome: Outcome,
    pub devig: DevigMethod,
}

/// Per-event ledger record emitted by the virtual bankroll simulator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimStep {
    pub index: usize,
    pub fair_probs: OutcomeProbs,
    pub stake_fracs: [f64; 3],
    pub total_stake: f64,
    pub pnl: f64,
    pub bankroll_after: f64,
}

/// Aggregate summary metrics for a virtual bankroll simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct SimSummary {
    pub initial_bankroll: f64,
    pub final_bankroll: f64,
    pub total_staked: f64,
    pub net_profit: f64,
    pub roi: f64,
    pub max_drawdown: f64,
    pub bets_placed: usize,
    pub brier_score: f64,
    pub log_loss: f64,
    pub steps: Vec<SimStep>,
}

/// Simulate sequential virtual wagering under strict fractional Kelly and bankroll caps.
pub fn simulate_bankroll(
    events: &[SimEvent],
    config: &SimConfig,
) -> Result<SimSummary, DomainError> {
    config.validate()?;
    let mut bankroll = config.initial_bankroll;
    let mut peak = bankroll;
    let mut max_drawdown = 0.0_f64;
    let mut total_staked = 0.0_f64;
    let mut bets_placed = 0_usize;
    let mut brier_sum = 0.0_f64;
    let mut log_loss_sum = 0.0_f64;
    let mut steps = Vec::with_capacity(events.len());

    for (index, event) in events.iter().enumerate() {
        event.model_probs.validate(1e-6)?;
        let fair_probs = devig_odds(&event.odds, event.devig)?;
        let stake_fracs = if bankroll > 0.0 {
            kelly_fractions_1x2(&event.model_probs, &event.odds, config)?
        } else {
            [0.0; 3]
        };

        let max_stake = bankroll * config.max_stake_pct;
        let mut stakes = [
            (bankroll * stake_fracs[0]).clamp(0.0, max_stake),
            (bankroll * stake_fracs[1]).clamp(0.0, max_stake),
            (bankroll * stake_fracs[2]).clamp(0.0, max_stake),
        ];
        let mut event_stake = stakes[0] + stakes[1] + stakes[2];
        if event_stake > max_stake && event_stake > 0.0 {
            let scale = max_stake / event_stake;
            for s in &mut stakes {
                *s *= scale;
            }
            event_stake = stakes[0] + stakes[1] + stakes[2];
        }
        config.validate_stake(event_stake, bankroll)?;

        let out_idx = event.outcome.index();
        let odds_arr = event.odds.as_array();
        let payout = stakes[out_idx] * odds_arr[out_idx];
        let pnl = payout - event_stake;
        if !payout.is_finite() || !pnl.is_finite() {
            return Err(DomainError::InvalidBankroll(bankroll));
        }
        let placed = stakes.iter().filter(|&&s| s > 0.0).count();
        if placed > 0 {
            bets_placed += placed;
            total_staked += event_stake;
            if !total_staked.is_finite() {
                return Err(DomainError::InvalidStake(total_staked));
            }
        }
        let next_bankroll = bankroll + pnl;
        if !next_bankroll.is_finite() {
            return Err(DomainError::InvalidBankroll(next_bankroll));
        }
        bankroll = next_bankroll.max(0.0);
        if bankroll > peak {
            peak = bankroll;
        }
        if peak > 0.0 {
            let dd = (peak - bankroll) / peak;
            if dd > max_drawdown {
                max_drawdown = dd;
            }
        }

        let mp = event.model_probs.as_array();
        let mut brier = 0.0;
        for (k, &pk) in mp.iter().enumerate() {
            let target = if k == out_idx { 1.0 } else { 0.0 };
            brier += (pk - target) * (pk - target);
        }
        brier_sum += brier;
        log_loss_sum -= mp[out_idx].max(1e-12).ln();

        steps.push(SimStep {
            index,
            fair_probs,
            stake_fracs,
            total_stake: event_stake,
            pnl,
            bankroll_after: bankroll,
        });
    }

    let net_profit = bankroll - config.initial_bankroll;
    let roi = if total_staked > 0.0 {
        net_profit / total_staked
    } else {
        0.0
    };
    let n = events.len();
    let brier_score = if n > 0 { brier_sum / n as f64 } else { 0.0 };
    let log_loss = if n > 0 { log_loss_sum / n as f64 } else { 0.0 };
    if !net_profit.is_finite()
        || !roi.is_finite()
        || !brier_score.is_finite()
        || !log_loss.is_finite()
    {
        return Err(DomainError::InvalidParams(
            "non-finite simulation summary metric",
        ));
    }

    Ok(SimSummary {
        initial_bankroll: config.initial_bankroll,
        final_bankroll: bankroll,
        total_staked,
        net_profit,
        roi,
        max_drawdown,
        bets_placed,
        brier_score,
        log_loss,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplicative_and_shin_devig_behave_as_expected() {
        // Favorite-heavy market with ~5% overround.
        let odds = MarketOdds {
            home: 1.50,
            draw: 4.50,
            away: 7.50,
        };
        let pm = devig_multiplicative(&odds).unwrap();
        let (ps, z) = devig_shin(&odds).unwrap();
        assert!(pm.validate(1e-9).is_ok());
        assert!(ps.validate(1e-9).is_ok());
        assert!(z > 0.0 && z < 0.2);
        // Shin removes relatively more margin from the longshot than multiplicative.
        assert!(ps.away < pm.away);
        assert!(ps.home > pm.home);
    }

    #[test]
    fn shin_handles_zero_and_negative_overround() {
        let fair = MarketOdds {
            home: 2.0,
            draw: 4.0,
            away: 4.0,
        };
        let (pf, zf) = devig_shin(&fair).unwrap();
        assert_eq!(zf, 0.0);
        assert!((pf.home - 0.5).abs() < 1e-12);

        let arb = MarketOdds {
            home: 2.5,
            draw: 4.5,
            away: 4.5,
        };
        let (pa, za) = devig_shin(&arb).unwrap();
        assert_eq!(za, 0.0);
        assert!(pa.validate(1e-9).is_ok());
    }

    #[test]
    fn kelly_enforces_caps_and_zeroes_non_positive_edge() {
        let cfg = SimConfig::virtual_default(1000.0);
        // Negative EV -> 0
        assert_eq!(kelly_fraction_single(0.4, 2.0, &cfg).unwrap(), 0.0);
        // Invalid odds -> 0
        assert_eq!(kelly_fraction_single(0.8, 1.0, &cfg).unwrap(), 0.0);
        assert_eq!(kelly_fraction_single(0.8, 0.9, &cfg).unwrap(), 0.0);
        // Huge edge capped at max_stake_pct
        assert_eq!(
            kelly_fraction_single(0.95, 3.0, &cfg).unwrap(),
            cfg.max_stake_pct
        );

        // Arbitrage odds where multiple selections have positive edge: combined sum <= max_stake_pct
        let arb_odds = MarketOdds {
            home: 4.0,
            draw: 4.0,
            away: 4.0,
        };
        let p = OutcomeProbs {
            home: 0.4,
            draw: 0.35,
            away: 0.25,
        };
        let fracs = kelly_fractions_1x2(&p, &arb_odds, &cfg).unwrap();
        assert!(fracs.iter().sum::<f64>() <= cfg.max_stake_pct + 1e-12);
    }

    #[test]
    fn bankroll_simulator_tracks_drawdown_and_respects_caps() {
        let cfg = SimConfig {
            max_stake_pct: 0.10,
            kelly_fraction: 0.5,
            ..SimConfig::virtual_default(500.0)
        };
        let events = vec![
            SimEvent {
                model_probs: OutcomeProbs {
                    home: 0.6,
                    draw: 0.2,
                    away: 0.2,
                },
                odds: MarketOdds {
                    home: 2.1,
                    draw: 3.6,
                    away: 3.9,
                },
                outcome: Outcome::Away,
                devig: DevigMethod::Shin,
            },
            SimEvent {
                model_probs: OutcomeProbs {
                    home: 0.55,
                    draw: 0.25,
                    away: 0.20,
                },
                odds: MarketOdds {
                    home: 2.2,
                    draw: 3.5,
                    away: 3.8,
                },
                outcome: Outcome::Home,
                devig: DevigMethod::Multiplicative,
            },
        ];
        let summary = simulate_bankroll(&events, &cfg).unwrap();
        assert_eq!(summary.steps.len(), 2);
        assert!(summary.max_drawdown > 0.0 && summary.max_drawdown < 1.0);
        assert!(summary.final_bankroll > 0.0);
        assert!(summary.steps[0].total_stake <= 500.0 * 0.10 + 1e-12);
        assert!(summary.brier_score > 0.0 && summary.log_loss > 0.0);
    }

    #[test]
    fn simulator_counts_multiple_bets_and_rejects_overflow() {
        let cfg = SimConfig::virtual_default(1000.0);
        let two_bet_event = vec![SimEvent {
            model_probs: OutcomeProbs {
                home: 0.4,
                draw: 0.35,
                away: 0.25,
            },
            odds: MarketOdds {
                home: 4.0,
                draw: 4.0,
                away: 3.0,
            },
            outcome: Outcome::Home,
            devig: DevigMethod::Multiplicative,
        }];
        let summary = simulate_bankroll(&two_bet_event, &cfg).unwrap();
        assert_eq!(summary.bets_placed, 2);

        let huge_cfg = SimConfig::virtual_default(1e305);
        let huge_event = vec![SimEvent {
            model_probs: OutcomeProbs {
                home: 0.8,
                draw: 0.1,
                away: 0.1,
            },
            odds: MarketOdds {
                home: 1e10,
                draw: 5.0,
                away: 5.0,
            },
            outcome: Outcome::Home,
            devig: DevigMethod::Multiplicative,
        }];
        assert!(simulate_bankroll(&huge_event, &huge_cfg).is_err());
    }
}
