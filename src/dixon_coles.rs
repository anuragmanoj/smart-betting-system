//! Time-decayed Dixon-Coles (1997) bivariate Poisson MLE and 1X2 prediction engine.

use crate::domain::{DixonColesParams, DomainError, Fixture, Match, OutcomeProbs, MAX_RHO_ABS};

/// Minimum allowed value for the low-score dependence factor `tau`.
pub const MIN_TAU: f64 = 1e-12;

/// Default maximum goal count per team for 1X2 grid integration (`0..=10`).
pub const DEFAULT_MAX_GOALS: usize = 10;

/// Safe upper bound on indexed team count to prevent accidental OOM.
pub const MAX_TEAMS: usize = 1024;

/// Strictly interior bound for `rho` inside `(-0.99, 0.99)`.
const RHO_FIT_BOUND: f64 = MAX_RHO_ABS - 1e-6;

/// Lower and upper bounds on linear goal-rate predictors to prevent `exp` overflow.
const ETA_MIN: f64 = -8.0;
const ETA_MAX: f64 = 6.0;

/// Configuration for Dixon-Coles MLE optimization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitConfig {
    /// Exponential time-decay rate per day (`>= 0.0`).
    pub xi: f64,
    /// L2 ridge regularization weight on `attack`, `defense`, and `rho` (`>= 0.0`).
    pub l2_reg: f64,
    /// Maximum number of L-BFGS iterations (`>= 1`).
    pub max_iter: usize,
    /// Stopping tolerance on the projected gradient infinity norm (`> 0.0`).
    pub tol: f64,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            xi: 0.0018,
            l2_reg: 1e-4,
            max_iter: 200,
            tol: 1e-8,
        }
    }
}

impl FitConfig {
    /// Validate finite non-negative decay/regularization and positive tolerances.
    pub fn validate(&self) -> Result<(), DomainError> {
        if !self.xi.is_finite() || self.xi < 0.0 {
            return Err(DomainError::InvalidParams("xi must be finite and >= 0.0"));
        }
        if !self.l2_reg.is_finite() || self.l2_reg < 0.0 {
            return Err(DomainError::InvalidParams(
                "l2_reg must be finite and >= 0.0",
            ));
        }
        if self.max_iter == 0 {
            return Err(DomainError::InvalidParams("max_iter must be >= 1"));
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(DomainError::InvalidParams("tol must be finite and > 0.0"));
        }
        Ok(())
    }
}

/// Output summary from fitting a Dixon-Coles model.
#[derive(Debug, Clone, PartialEq)]
pub struct FitResult {
    pub params: DixonColesParams,
    pub log_likelihood: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Compute the Dixon-Coles low-score dependence correction clamped to `>= MIN_TAU`.
#[must_use]
pub fn tau_correction(x: u8, y: u8, lambda: f64, mu: f64, rho: f64) -> f64 {
    let raw = match (x, y) {
        (0, 0) => 1.0 - lambda * mu * rho,
        (1, 0) => 1.0 + mu * rho,
        (0, 1) => 1.0 + lambda * rho,
        (1, 1) => 1.0 - rho,
        _ => 1.0,
    };
    if raw.is_finite() && raw > MIN_TAU {
        raw
    } else {
        MIN_TAU
    }
}

/// Compute `ln(k!)` exactly by direct summation.
#[must_use]
pub fn log_factorial(k: u8) -> f64 {
    let mut acc = 0.0;
    for i in 2..=u32::from(k) {
        acc += f64::from(i).ln();
    }
    acc
}

/// Evaluate regularized negative log-likelihood and its gradient with respect to
/// packed vector `x = [attack[0..n], defense[0..n], home_adv, rho]`.
#[must_use]
pub fn neg_log_likelihood_and_grad(
    x: &[f64],
    matches: &[Match],
    n_teams: usize,
    xi: f64,
    l2_reg: f64,
    grad: &mut [f64],
) -> f64 {
    grad.fill(0.0);
    let home_adv = x[2 * n_teams];
    let rho = x[2 * n_teams + 1];
    let mut nll = 0.0;

    for m in matches {
        let i = m.home.0 as usize;
        let j = m.away.0 as usize;
        let w = (-xi * m.days_ago).exp();

        let raw_eh = x[i] + x[n_teams + j] + home_adv;
        let raw_ea = x[j] + x[n_teams + i];
        let eh = raw_eh.clamp(ETA_MIN, ETA_MAX);
        let ea = raw_ea.clamp(ETA_MIN, ETA_MAX);
        let lam = eh.exp();
        let mu = ea.exp();

        let hx = f64::from(m.home_goals);
        let ay = f64::from(m.away_goals);
        let pois_ll = hx * eh - lam - log_factorial(m.home_goals) + ay * ea - mu
            - log_factorial(m.away_goals);

        let (raw_tau, dtau_dh, dtau_da, dtau_dr) = match (m.home_goals, m.away_goals) {
            (0, 0) => {
                let t = 1.0 - lam * mu * rho;
                if t > MIN_TAU {
                    let s = -(lam * mu * rho) / t;
                    (t, s, s, -(lam * mu) / t)
                } else {
                    (MIN_TAU, 0.0, 0.0, 0.0)
                }
            }
            (1, 0) => {
                let t = 1.0 + mu * rho;
                if t > MIN_TAU {
                    (t, 0.0, (mu * rho) / t, mu / t)
                } else {
                    (MIN_TAU, 0.0, 0.0, 0.0)
                }
            }
            (0, 1) => {
                let t = 1.0 + lam * rho;
                if t > MIN_TAU {
                    (t, (lam * rho) / t, 0.0, lam / t)
                } else {
                    (MIN_TAU, 0.0, 0.0, 0.0)
                }
            }
            (1, 1) => {
                let t = 1.0 - rho;
                if t > MIN_TAU {
                    (t, 0.0, 0.0, -1.0 / t)
                } else {
                    (MIN_TAU, 0.0, 0.0, 0.0)
                }
            }
            _ => (1.0, 0.0, 0.0, 0.0),
        };

        nll -= w * (pois_ll + raw_tau.ln());

        let g_h = if (ETA_MIN..=ETA_MAX).contains(&raw_eh) {
            -w * (hx - lam + dtau_dh)
        } else {
            0.0
        };
        let g_a = if (ETA_MIN..=ETA_MAX).contains(&raw_ea) {
            -w * (ay - mu + dtau_da)
        } else {
            0.0
        };

        grad[i] += g_h;
        grad[n_teams + j] += g_h;
        grad[2 * n_teams] += g_h;

        grad[j] += g_a;
        grad[n_teams + i] += g_a;

        grad[2 * n_teams + 1] -= w * dtau_dr;
    }

    if l2_reg > 0.0 {
        for k in 0..(2 * n_teams) {
            nll += 0.5 * l2_reg * x[k] * x[k];
            grad[k] += l2_reg * x[k];
        }
        nll += 0.5 * l2_reg * rho * rho;
        grad[2 * n_teams + 1] += l2_reg * rho;
    }

    nll
}

/// Compute unregularized time-decayed log-likelihood for fitted parameters.
pub fn log_likelihood(
    params: &DixonColesParams,
    matches: &[Match],
    xi: f64,
) -> Result<f64, DomainError> {
    params.validate()?;
    if !xi.is_finite() || xi < 0.0 {
        return Err(DomainError::InvalidParams("xi must be finite and >= 0.0"));
    }
    let n = params.attack.len();
    for m in matches {
        m.validate()?;
        if m.home.0 as usize >= n || m.away.0 as usize >= n {
            return Err(DomainError::InvalidParams(
                "match team id exceeds parameter vector length",
            ));
        }
    }
    let mut packed = Vec::with_capacity(2 * n + 2);
    packed.extend_from_slice(&params.attack);
    packed.extend_from_slice(&params.defense);
    packed.push(params.home_adv);
    packed.push(params.rho);
    let mut unused_grad = vec![0.0; 2 * n + 2];
    Ok(-neg_log_likelihood_and_grad(
        &packed,
        matches,
        n,
        xi,
        0.0,
        &mut unused_grad,
    ))
}
