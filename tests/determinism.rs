//! Determinism, boundary, and invariant integration tests.

use smart_betting_system::dixon_coles::{
    fit_dixon_coles, predict_1x2, predict_score_matrix, tau_correction, FitConfig,
    DEFAULT_MAX_GOALS, MIN_TAU,
};
use smart_betting_system::domain::{
    ExecutionMode, Fixture, MarketOdds, Match, Outcome, OutcomeProbs, SimConfig, TeamId,
    MAX_RHO_ABS,
};
use smart_betting_system::kelly::{
    devig_multiplicative, devig_shin, kelly_fraction_single, kelly_fractions_1x2,
    simulate_bankroll, DevigMethod, SimEvent,
};

fn build_league_matches(n_teams: u32, n_matches: usize) -> Vec<Match> {
    let mut seed = 0x5EED_2026_u64;
    let mut next_u = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as f64) / ((1_u64 << 31) as f64)
    };
    let mut matches = Vec::with_capacity(n_matches);
    for idx in 0..n_matches {
        let home = (idx as u32) % n_teams;
        let away = (home + 1 + ((idx as u32 / n_teams) % (n_teams - 1))) % n_teams;
        let att_diff = ((n_teams as f64 - 1.0) * 0.5 - home as f64) * 0.08
            - ((n_teams as f64 - 1.0) * 0.5 - away as f64) * 0.08;
        let lam = (att_diff + 0.25).exp();
        let mu = (-att_diff).exp();
        let draw_pois = |rate: f64, rng: &mut dyn FnMut() -> f64| -> u8 {
            let limit = (-rate).exp();
            let mut k = 0_u8;
            let mut p = 1.0_f64;
            loop {
                p *= rng().max(1e-12);
                if p <= limit || k >= 8 {
                    return k;
                }
                k += 1;
            }
        };
        matches.push(Match {
            home: TeamId(home),
            away: TeamId(away),
            home_goals: draw_pois(lam, &mut next_u),
            away_goals: draw_pois(mu, &mut next_u),
            days_ago: ((n_matches - idx) as f64) * 0.5,
        });
    }
    matches
}

#[test]
fn tau_clamp_and_score_matrix_normalization() {
    assert_eq!(tau_correction(0, 0, 10.0, 10.0, 0.9), MIN_TAU);
    assert_eq!(tau_correction(1, 0, 1.0, 5.0, -0.9), MIN_TAU);
    assert_eq!(tau_correction(0, 1, 5.0, 1.0, -0.9), MIN_TAU);
    assert_eq!(tau_correction(1, 1, 1.0, 1.0, 0.9999999999999), MIN_TAU);
    assert_eq!(tau_correction(3, 2, 2.0, 1.5, -0.2), 1.0);

    let matches = build_league_matches(6, 180);
    let fit = fit_dixon_coles(&matches, FitConfig::default()).unwrap();
    let matrix = predict_score_matrix(
        &fit.params,
        Fixture {
            home: TeamId(0),
            away: TeamId(5),
        },
        DEFAULT_MAX_GOALS,
    )
    .unwrap();
    let sum: f64 = matrix.iter().flatten().sum();
    assert!((sum - 1.0).abs() < 1e-12);
    assert!(matrix.iter().flatten().all(|&p| p.is_finite() && p >= 0.0));
}

#[test]
fn bit_exact_repeatability_across_fit_predict_and_simulate() {
    let matches = build_league_matches(8, 240);
    let cfg_fit = FitConfig::default();
    let fit_a = fit_dixon_coles(&matches, cfg_fit).unwrap();
    let fit_b = fit_dixon_coles(&matches, cfg_fit).unwrap();
    assert_eq!(fit_a.iterations, fit_b.iterations);
    assert_eq!(fit_a.converged, fit_b.converged);
    assert_eq!(
        fit_a.log_likelihood.to_bits(),
        fit_b.log_likelihood.to_bits()
    );
    assert_eq!(
        fit_a.params.home_adv.to_bits(),
        fit_b.params.home_adv.to_bits()
    );
    assert_eq!(fit_a.params.rho.to_bits(), fit_b.params.rho.to_bits());
    assert_eq!(fit_a.params.attack.len(), fit_b.params.attack.len());
    for (&a, &b) in fit_a.params.attack.iter().zip(&fit_b.params.attack) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (&a, &b) in fit_a.params.defense.iter().zip(&fit_b.params.defense) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(fit_a.params.rho.abs() < MAX_RHO_ABS);

    let fixture = Fixture {
        home: TeamId(0),
        away: TeamId(7),
    };
    let p_a = predict_1x2(&fit_a.params, fixture, DEFAULT_MAX_GOALS).unwrap();
    let p_b = predict_1x2(&fit_b.params, fixture, DEFAULT_MAX_GOALS).unwrap();
    assert_eq!(p_a.home.to_bits(), p_b.home.to_bits());
    assert_eq!(p_a.draw.to_bits(), p_b.draw.to_bits());
    assert_eq!(p_a.away.to_bits(), p_b.away.to_bits());

    let unseen = predict_1x2(
        &fit_a.params,
        Fixture {
            home: TeamId(42),
            away: TeamId(43),
        },
        DEFAULT_MAX_GOALS,
    )
    .unwrap();
    assert!(unseen.validate(1e-9).is_ok());

    let sim_cfg = SimConfig {
        mode: ExecutionMode::VirtualOnly,
        kelly_fraction: 0.25,
        max_stake_pct: 0.05,
        initial_bankroll: 1000.0,
    };
    let events = vec![SimEvent {
        model_probs: p_a,
        odds: MarketOdds {
            home: 2.15,
            draw: 3.45,
            away: 3.70,
        },
        outcome: Outcome::Home,
        devig: DevigMethod::Shin,
    }];
    let sim_a = simulate_bankroll(&events, &sim_cfg).unwrap();
    let sim_b = simulate_bankroll(&events, &sim_cfg).unwrap();
    assert_eq!(
        sim_a.final_bankroll.to_bits(),
        sim_b.final_bankroll.to_bits()
    );
}

#[test]
fn devig_zero_overround_and_shin_monotonicity() {
    let fair = MarketOdds {
        home: 2.5,
        draw: 3.3333333333333335,
        away: 3.3333333333333335,
    };
    let pm = devig_multiplicative(&fair).unwrap();
    let (ps, z) = devig_shin(&fair).unwrap();
    assert_eq!(z, 0.0);
    assert!((pm.home - ps.home).abs() < 1e-12);

    // Tightening odds increases overround and Shin's estimated z.
    let low_vig = MarketOdds {
        home: 1.96,
        draw: 3.55,
        away: 4.30,
    };
    let high_vig = MarketOdds {
        home: 1.80,
        draw: 3.25,
        away: 3.90,
    };
    let (_, z_low) = devig_shin(&low_vig).unwrap();
    let (_, z_high) = devig_shin(&high_vig).unwrap();
    assert!(z_high > z_low);
}

#[test]
fn kelly_edge_cases_and_max_stake_cap() {
    let cfg = SimConfig::virtual_default(2000.0);
    assert_eq!(kelly_fraction_single(0.0, 2.5, &cfg).unwrap(), 0.0);
    assert_eq!(kelly_fraction_single(f64::NAN, 2.5, &cfg).unwrap(), 0.0);
    assert_eq!(kelly_fraction_single(0.7, 1.0, &cfg).unwrap(), 0.0);
    assert_eq!(kelly_fraction_single(0.5, 2.0, &cfg).unwrap(), 0.0);

    let odds = MarketOdds {
        home: 5.0,
        draw: 5.0,
        away: 5.0,
    };
    let probs = OutcomeProbs {
        home: 0.4,
        draw: 0.35,
        away: 0.25,
    };
    let fracs = kelly_fractions_1x2(&probs, &odds, &cfg).unwrap();
    let sum: f64 = fracs.iter().sum();
    assert!(fracs.iter().all(|&f| f > 0.0 && f <= cfg.max_stake_pct));
    assert!((sum - cfg.max_stake_pct).abs() < 1e-12);
}
