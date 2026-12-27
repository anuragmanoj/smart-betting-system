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
        let pois_ll = hx * eh - lam - log_factorial(m.home_goals) + ay * ea
            - mu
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn project_grad_rho(x: &[f64], g: &mut [f64], rho_idx: usize) {
    let rho = x[rho_idx];
    if (rho <= -RHO_FIT_BOUND && g[rho_idx] > 0.0) || (rho >= RHO_FIT_BOUND && g[rho_idx] < 0.0) {
        g[rho_idx] = 0.0;
    }
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// Compute two-loop L-BFGS search direction `d = -H_k g_k`.
fn lbfgs_direction(
    g: &[f64],
    s_hist: &[Vec<f64>],
    y_hist: &[Vec<f64>],
    rho_hist: &[f64],
) -> Vec<f64> {
    let m = s_hist.len();
    let mut q = g.to_vec();
    if m == 0 {
        for v in &mut q {
            *v = -*v;
        }
        return q;
    }

    let mut alphas = vec![0.0; m];
    for i in (0..m).rev() {
        let a = rho_hist[i] * dot(&s_hist[i], &q);
        alphas[i] = a;
        for (qk, &yk) in q.iter_mut().zip(y_hist[i].iter()) {
            *qk -= a * yk;
        }
    }

    let last = m - 1;
    let yy = dot(&y_hist[last], &y_hist[last]);
    let sy = dot(&s_hist[last], &y_hist[last]);
    let gamma = if yy > 1e-18 && sy > 0.0 { sy / yy } else { 1.0 };
    for qk in &mut q {
        *qk *= gamma;
    }

    for i in 0..m {
        let beta = rho_hist[i] * dot(&y_hist[i], &q);
        let diff = alphas[i] - beta;
        for (qk, &sk) in q.iter_mut().zip(s_hist[i].iter()) {
            *qk += sk * diff;
        }
    }

    for qk in &mut q {
        *qk = -*qk;
    }
    q
}

/// Fit Dixon-Coles parameters via deterministic L-BFGS with Armijo backtracking.
pub fn fit_dixon_coles(matches: &[Match], config: FitConfig) -> Result<FitResult, DomainError> {
    config.validate()?;
    if matches.is_empty() {
        return Err(DomainError::InvalidParams(
            "cannot fit model on empty match list",
        ));
    }

    let mut max_team_id = 0_usize;
    for m in matches {
        m.validate()?;
        max_team_id = max_team_id.max(m.home.0 as usize).max(m.away.0 as usize);
    }
    let n_teams = max_team_id + 1;
    if n_teams > MAX_TEAMS {
        return Err(DomainError::InvalidParams(
            "team count exceeds safety cap MAX_TEAMS",
        ));
    }

    let dim = 2 * n_teams + 2;
    let rho_idx = 2 * n_teams + 1;
    let mem = 8_usize;

    let mut x = vec![0.0; dim];
    let mut grad = vec![0.0; dim];
    let mut trial_x = vec![0.0; dim];
    let mut trial_g = vec![0.0; dim];

    let mut f =
        neg_log_likelihood_and_grad(&x, matches, n_teams, config.xi, config.l2_reg, &mut grad);
    let mut proj_g = grad.clone();
    project_grad_rho(&x, &mut proj_g, rho_idx);

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(mem);

    let mut converged = false;
    let mut iterations = 0_usize;

    for iter in 1..=config.max_iter {
        if inf_norm(&proj_g) <= config.tol {
            converged = true;
            break;
        }
        iterations = iter;

        let mut dir = lbfgs_direction(&proj_g, &s_hist, &y_hist, &rho_hist);
        if (x[rho_idx] <= -RHO_FIT_BOUND && dir[rho_idx] < 0.0)
            || (x[rho_idx] >= RHO_FIT_BOUND && dir[rho_idx] > 0.0)
        {
            dir[rho_idx] = 0.0;
        }
        let mut gtd = dot(&proj_g, &dir);
        if !gtd.is_finite() || gtd >= -1e-16 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            dir = proj_g.iter().map(|v| -*v).collect();
            gtd = dot(&proj_g, &dir);
        }

        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut f_new = f;
        let mut retried_sd = false;

        loop {
            for _ in 0..32 {
                for k in 0..dim {
                    trial_x[k] = x[k] + step * dir[k];
                }
                trial_x[rho_idx] = trial_x[rho_idx].clamp(-RHO_FIT_BOUND, RHO_FIT_BOUND);

                let cand_f = neg_log_likelihood_and_grad(
                    &trial_x,
                    matches,
                    n_teams,
                    config.xi,
                    config.l2_reg,
                    &mut trial_g,
                );

                // Actual directional progress accounting for projection of rho.
                let actual_gtd: f64 = (0..dim).map(|k| grad[k] * (trial_x[k] - x[k])).sum();
                let armijo_rhs = if actual_gtd < 0.0 {
                    f + 1e-4 * actual_gtd
                } else {
                    f + 1e-4 * step * gtd
                };

                if cand_f.is_finite() && cand_f <= armijo_rhs {
                    f_new = cand_f;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if accepted || retried_sd || s_hist.is_empty() {
                break;
            }
            retried_sd = true;
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            dir = proj_g.iter().map(|v| -*v).collect();
            gtd = dot(&proj_g, &dir);
            step = 1.0;
        }

        if !accepted {
            // Stop cleanly if line search cannot improve objective further.
            converged = inf_norm(&proj_g) <= config.tol * 100.0;
            break;
        }

        let mut trial_proj_g = trial_g.clone();
        project_grad_rho(&trial_x, &mut trial_proj_g, rho_idx);
        let s: Vec<f64> = (0..dim).map(|k| trial_x[k] - x[k]).collect();
        let y: Vec<f64> = (0..dim).map(|k| trial_proj_g[k] - proj_g[k]).collect();
        let sy = dot(&s, &y);
        if sy.is_finite() && sy > 1e-12 {
            if s_hist.len() == mem {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }

        x.copy_from_slice(&trial_x);
        grad.copy_from_slice(&trial_g);
        proj_g.copy_from_slice(&trial_proj_g);
        f = f_new;

        if inf_norm(&proj_g) <= config.tol {
            converged = true;
            break;
        }
    }

    // Enforce identifiability sum(attack) = 0 without altering lambda or mu.
    let mut attack = x[..n_teams].to_vec();
    let mut defense = x[n_teams..2 * n_teams].to_vec();
    let mean_attack = attack.iter().sum::<f64>() / (n_teams as f64);
    for a in &mut attack {
        *a -= mean_attack;
    }
    for d in &mut defense {
        *d += mean_attack;
    }

    let params = DixonColesParams {
        attack,
        defense,
        home_adv: x[2 * n_teams],
        rho: x[rho_idx].clamp(-RHO_FIT_BOUND, RHO_FIT_BOUND),
    };
    params.validate()?;
    let ll = log_likelihood(&params, matches, config.xi)?;

    Ok(FitResult {
        params,
        log_likelihood: ll,
        iterations,
        converged,
    })
}

fn team_strengths(params: &DixonColesParams, team_id: u32) -> (f64, f64) {
    let idx = team_id as usize;
    if idx < params.attack.len() {
        (params.attack[idx], params.defense[idx])
    } else {
        let len = params.attack.len() as f64;
        let mean_att = params.attack.iter().sum::<f64>() / len;
        let mean_def = params.defense.iter().sum::<f64>() / len;
        (mean_att, mean_def)
    }
}

/// Compute expected `(lambda, mu)` goals for a fixture, falling back to league mean for unseen teams.
pub fn expected_goals(
    params: &DixonColesParams,
    fixture: Fixture,
) -> Result<(f64, f64), DomainError> {
    params.validate()?;
    if fixture.home == fixture.away {
        return Err(DomainError::SameTeamMatch(fixture.home.0));
    }
    let (att_h, def_h) = team_strengths(params, fixture.home.0);
    let (att_a, def_a) = team_strengths(params, fixture.away.0);
    let eh = (att_h + def_a + params.home_adv).clamp(ETA_MIN, ETA_MAX);
    let ea = (att_a + def_h).clamp(ETA_MIN, ETA_MAX);
    Ok((eh.exp(), ea.exp()))
}

/// Compute normalized `(max_goals + 1) x (max_goals + 1)` scoreline probability matrix.
pub fn predict_score_matrix(
    params: &DixonColesParams,
    fixture: Fixture,
    max_goals: usize,
) -> Result<Vec<Vec<f64>>, DomainError> {
    if max_goals == 0 || max_goals > 30 {
        return Err(DomainError::InvalidParams("max_goals must be in 1..=30"));
    }
    let (lam, mu) = expected_goals(params, fixture)?;
    let size = max_goals + 1;
    let mut px = Vec::with_capacity(size);
    let mut py = Vec::with_capacity(size);
    let exp_lam = (-lam).exp();
    let exp_mu = (-mu).exp();
    let mut lam_pow = 1.0_f64;
    let mut mu_pow = 1.0_f64;
    let mut fact = 1.0_f64;
    for g in 0..=max_goals {
        if g > 0 {
            lam_pow *= lam;
            mu_pow *= mu;
            fact *= g as f64;
        }
        px.push(exp_lam * lam_pow / fact);
        py.push(exp_mu * mu_pow / fact);
    }

    let mut matrix = vec![vec![0.0; size]; size];
    let mut total = 0.0;
    for (x, &px_val) in px.iter().enumerate() {
        let xu = u8::try_from(x).unwrap_or(u8::MAX);
        for (y, &py_val) in py.iter().enumerate() {
            let yu = u8::try_from(y).unwrap_or(u8::MAX);
            let tau = tau_correction(xu, yu, lam, mu, params.rho);
            let cell = tau * px_val * py_val;
            matrix[x][y] = cell;
            total += cell;
        }
    }

    if !total.is_finite() || total <= 0.0 {
        return Err(DomainError::InvalidParams(
            "degenerate score probability matrix",
        ));
    }
    for row in &mut matrix {
        for cell in row {
            *cell /= total;
        }
    }
    Ok(matrix)
}

/// Predict normalized 1X2 outcome probabilities over goal grid `0..=max_goals`.
pub fn predict_1x2(
    params: &DixonColesParams,
    fixture: Fixture,
    max_goals: usize,
) -> Result<OutcomeProbs, DomainError> {
    let matrix = predict_score_matrix(params, fixture, max_goals)?;
    let mut p_home = 0.0;
    let mut p_draw = 0.0;
    let mut p_away = 0.0;
    for (x, row) in matrix.iter().enumerate() {
        for (y, &val) in row.iter().enumerate() {
            if x > y {
                p_home += val;
            } else if x == y {
                p_draw += val;
            } else {
                p_away += val;
            }
        }
    }
    let probs = OutcomeProbs {
        home: p_home,
        draw: p_draw,
        away: p_away,
    };
    probs.validate(1e-9)?;
    Ok(probs)
}

/// Predict 1X2 probabilities for a batch of fixtures.
pub fn predict_fixtures(
    params: &DixonColesParams,
    fixtures: &[Fixture],
    max_goals: usize,
) -> Result<Vec<OutcomeProbs>, DomainError> {
    let mut out = Vec::with_capacity(fixtures.len());
    for &fixture in fixtures {
        out.push(predict_1x2(params, fixture, max_goals)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::TeamId;

    fn sample_matches() -> Vec<Match> {
        let mut out = Vec::new();
        let scores = [
            (0, 1, 2, 0),
            (1, 0, 1, 1),
            (0, 2, 3, 1),
            (2, 0, 0, 2),
            (1, 2, 2, 1),
            (2, 1, 1, 2),
            (0, 3, 2, 1),
            (3, 0, 0, 0),
            (1, 3, 1, 0),
            (3, 1, 1, 2),
            (2, 3, 2, 0),
            (3, 2, 1, 1),
        ];
        for round in 0..4 {
            for (idx, &(h, a, hg, ag)) in scores.iter().enumerate() {
                // Include high-scoring and draw variety across rounds.
                let (hg_r, ag_r) = match (round, idx % 4) {
                    (1, 0) => (hg + 1, ag),
                    (2, 1) => (hg, ag + 1),
                    (3, 2) => (1, 0),
                    (3, 3) => (0, 1),
                    _ => (hg, ag),
                };
                out.push(Match {
                    home: TeamId(h),
                    away: TeamId(a),
                    home_goals: hg_r,
                    away_goals: ag_r,
                    days_ago: ((round * 12 + idx) as f64) * 5.0,
                });
            }
        }
        out
    }

    #[test]
    fn tau_clamps_non_positive_values() {
        assert_eq!(tau_correction(0, 0, 5.0, 5.0, 0.5), MIN_TAU);
        assert_eq!(tau_correction(1, 0, 1.5, 2.0, -0.8), MIN_TAU);
        assert_eq!(tau_correction(2, 1, 1.5, 1.2, 0.9), 1.0);
    }

    #[test]
    fn analytical_gradient_matches_finite_differences() {
        let matches = sample_matches();
        let n = 4;
        let x = vec![0.3, -0.1, 0.15, -0.35, -0.2, 0.1, 0.05, 0.25, 0.22, -0.08];
        let mut grad = vec![0.0; x.len()];
        let _ = neg_log_likelihood_and_grad(&x, &matches, n, 0.002, 1e-3, &mut grad);

        let eps = 1e-6;
        let mut unused = vec![0.0; x.len()];
        for k in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += eps;
            xm[k] -= eps;
            let fp = neg_log_likelihood_and_grad(&xp, &matches, n, 0.002, 1e-3, &mut unused);
            let fm = neg_log_likelihood_and_grad(&xm, &matches, n, 0.002, 1e-3, &mut unused);
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (grad[k] - fd).abs() < 1e-5,
                "grad mismatch at {k}: analytic={} numeric={fd}",
                grad[k]
            );
        }
    }

    #[test]
    fn fit_converges_and_enforces_identifiability() {
        let matches = sample_matches();
        let res = fit_dixon_coles(&matches, FitConfig::default()).unwrap();
        assert!(
            res.converged,
            "iter={} rho={} ll={}",
            res.iterations, res.params.rho, res.log_likelihood
        );
        let mean_att = res.params.attack.iter().sum::<f64>() / res.params.attack.len() as f64;
        assert!(mean_att.abs() < 1e-12);
        assert!(res.params.rho.abs() < MAX_RHO_ABS);
        assert!(res.params.attack[0] > res.params.attack[3]);
    }

    #[test]
    fn predict_handles_unseen_team_and_zero_goal_history() {
        let zeros = vec![
            Match {
                home: TeamId(0),
                away: TeamId(1),
                home_goals: 0,
                away_goals: 0,
                days_ago: 0.0,
            },
            Match {
                home: TeamId(1),
                away: TeamId(0),
                home_goals: 0,
                away_goals: 0,
                days_ago: 7.0,
            },
        ];
        let res = fit_dixon_coles(
            &zeros,
            FitConfig {
                l2_reg: 1e-2,
                ..FitConfig::default()
            },
        )
        .unwrap();
        let p = predict_1x2(
            &res.params,
            Fixture {
                home: TeamId(99),
                away: TeamId(100),
            },
            DEFAULT_MAX_GOALS,
        )
        .unwrap();
        assert!(p.validate(1e-9).is_ok());
        assert!(p.draw > p.home);
    }
}
