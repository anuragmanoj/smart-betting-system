//! Market overround devigging, fractional Kelly sizing, and virtual bankroll simulation.

use crate::domain::{DomainError, MarketOdds, OutcomeProbs};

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
