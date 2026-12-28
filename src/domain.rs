//! Core domain types and simulation-only safety invariants.

use std::fmt;

/// Maximum fraction of bankroll allowed on any single fixture or combined event.
pub const MAX_ALLOWED_STAKE_PCT: f64 = 0.25;

/// Strict open-interval bound on Dixon-Coles low-score correlation parameter `rho`.
pub const MAX_RHO_ABS: f64 = 0.99;

/// Safe upper bound on indexed team count to prevent accidental OOM.
pub const MAX_TEAMS: usize = 1024;

/// Identifier for a team indexed within a league model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TeamId(pub u32);

/// Completed historical match with recency offset in days.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    pub home: TeamId,
    pub away: TeamId,
    pub home_goals: u8,
    pub away_goals: u8,
    pub days_ago: f64,
}

/// Upcoming fixture pairing for 1X2 probability inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fixture {
    pub home: TeamId,
    pub away: TeamId,
}

/// Decimal 1X2 market odds (each must be strictly greater than `1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketOdds {
    pub home: f64,
    pub draw: f64,
    pub away: f64,
}

impl MarketOdds {
    /// Return odds in `[home, draw, away]` order.
    #[must_use]
    pub fn as_array(&self) -> [f64; 3] {
        [self.home, self.draw, self.away]
    }
}

/// Discrete 1X2 match outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Outcome {
    Home,
    Draw,
    Away,
}

impl Outcome {
    /// Parse canonical outcome name (`"home"`, `"draw"`, `"away"`).
    pub fn parse(raw: &str) -> Result<Self, DomainError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "home" | "h" | "1" => Ok(Self::Home),
            "draw" | "d" | "x" => Ok(Self::Draw),
            "away" | "a" | "2" => Ok(Self::Away),
            other => Err(DomainError::InvalidOutcome(other.to_owned())),
        }
    }

    /// Return the canonical string representation.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::Draw => "draw",
            Self::Away => "away",
        }
    }

    /// Return index in `[home, draw, away]` arrays.
    #[must_use]
    pub fn index(&self) -> usize {
        match self {
            Self::Home => 0,
            Self::Draw => 1,
            Self::Away => 2,
        }
    }
}

/// Normalized 1X2 outcome probabilities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutcomeProbs {
    pub home: f64,
    pub draw: f64,
    pub away: f64,
}

impl OutcomeProbs {
    /// Return probabilities in `[home, draw, away]` order.
    #[must_use]
    pub fn as_array(&self) -> [f64; 3] {
        [self.home, self.draw, self.away]
    }

    /// Construct from `[home, draw, away]`.
    #[must_use]
    pub fn from_array(p: [f64; 3]) -> Self {
        Self {
            home: p[0],
            draw: p[1],
            away: p[2],
        }
    }
}

/// Fitted Dixon-Coles bivariate Poisson model parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct DixonColesParams {
    pub attack: Vec<f64>,
    pub defense: Vec<f64>,
    pub home_adv: f64,
    pub rho: f64,
}

/// Execution mode locked exclusively to virtual simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionMode {
    #[default]
    VirtualOnly,
}

impl ExecutionMode {
    /// Parse an execution mode string, rejecting any live or real-money mode.
    pub fn parse(raw: &str) -> Result<Self, SimulationOnlyError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "virtual" | "virtual_only" | "virtualonly" | "sim" | "simulation" => {
                Ok(Self::VirtualOnly)
            }
            other => Err(SimulationOnlyError {
                requested_mode: other.to_owned(),
            }),
        }
    }

    /// Return the canonical serialized name.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::VirtualOnly => "virtual_only",
        }
    }
}

/// Configuration for fractional Kelly virtual bankroll simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimConfig {
    pub mode: ExecutionMode,
    pub kelly_fraction: f64,
    pub max_stake_pct: f64,
    pub initial_bankroll: f64,
}

/// Typed error returned whenever a non-virtual or real-money mode is requested.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationOnlyError {
    pub requested_mode: String,
}

impl fmt::Display for SimulationOnlyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "simulation-only engine rejected mode '{}' (only 'virtual_only' is permitted)",
            self.requested_mode
        )
    }
}

impl std::error::Error for SimulationOnlyError {}

/// Errors produced by domain invariant validation.
#[derive(Debug, Clone, PartialEq)]
pub enum DomainError {
    SimulationOnly(SimulationOnlyError),
    InvalidOdds(&'static str, f64),
    InvalidProbability(&'static str, f64),
    ProbabilitySumMismatch(f64),
    InvalidTolerance(f64),
    InvalidKellyFraction(f64),
    InvalidMaxStakePct(f64),
    InvalidBankroll(f64),
    InvalidStake(f64),
    InvalidDaysAgo(f64),
    SameTeamMatch(u32),
    InvalidParams(&'static str),
    InvalidOutcome(String),
}

impl From<SimulationOnlyError> for DomainError {
    fn from(err: SimulationOnlyError) -> Self {
        Self::SimulationOnly(err)
    }
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SimulationOnly(err) => write!(f, "{err}"),
            Self::InvalidOdds(label, val) => {
                write!(
                    f,
                    "invalid decimal odds for {label}: {val} (must be finite and > 1.0)"
                )
            }
            Self::InvalidProbability(label, val) => {
                write!(
                    f,
                    "invalid probability for {label}: {val} (must be in [0.0, 1.0])"
                )
            }
            Self::ProbabilitySumMismatch(sum) => {
                write!(f, "probabilities must sum to 1.0 (got {sum})")
            }
            Self::InvalidTolerance(tol) => {
                write!(f, "tolerance must be finite and >= 0.0, got {tol}")
            }
            Self::InvalidKellyFraction(val) => {
                write!(
                    f,
                    "kelly_fraction must be finite and in (0.0, 1.0], got {val}"
                )
            }
            Self::InvalidMaxStakePct(val) => {
                write!(
                    f,
                    "max_stake_pct must be finite and in (0.0, {MAX_ALLOWED_STAKE_PCT}], got {val}"
                )
            }
            Self::InvalidBankroll(val) => {
                write!(f, "initial_bankroll must be finite and > 0.0, got {val}")
            }
            Self::InvalidStake(val) => {
                write!(
                    f,
                    "stake must be finite and within [0.0, bankroll * max_stake_pct], got {val}"
                )
            }
            Self::InvalidDaysAgo(val) => {
                write!(f, "days_ago must be finite and >= 0.0, got {val}")
            }
            Self::SameTeamMatch(id) => {
                write!(f, "match home and away teams must differ (team id {id})")
            }
            Self::InvalidParams(msg) => write!(f, "invalid model parameters: {msg}"),
            Self::InvalidOutcome(raw) => write!(f, "invalid outcome: '{raw}'"),
        }
    }
}

impl std::error::Error for DomainError {}

impl Match {
    /// Validate that teams differ and `days_ago` is finite and non-negative.
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.home == self.away {
            return Err(DomainError::SameTeamMatch(self.home.0));
        }
        if !self.days_ago.is_finite() || self.days_ago < 0.0 {
            return Err(DomainError::InvalidDaysAgo(self.days_ago));
        }
        Ok(())
    }
}

impl MarketOdds {
    /// Validate that all decimal odds are finite and strictly greater than `1.0`.
    pub fn validate(&self) -> Result<(), DomainError> {
        for (label, val) in [
            ("home", self.home),
            ("draw", self.draw),
            ("away", self.away),
        ] {
            if !val.is_finite() || val <= 1.0 {
                return Err(DomainError::InvalidOdds(label, val));
            }
        }
        Ok(())
    }

    /// Return the implied bookmaker overround `sum(1 / odds_k)`.
    pub fn overround(&self) -> Result<f64, DomainError> {
        self.validate()?;
        Ok(1.0 / self.home + 1.0 / self.draw + 1.0 / self.away)
    }
}

impl OutcomeProbs {
    /// Validate finite probabilities in `[0.0, 1.0]` summing to `1.0` within `tol`.
    pub fn validate(&self, tol: f64) -> Result<(), DomainError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(DomainError::InvalidTolerance(tol));
        }
        for (label, val) in [
            ("home", self.home),
            ("draw", self.draw),
            ("away", self.away),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(DomainError::InvalidProbability(label, val));
            }
        }
        let sum = self.home + self.draw + self.away;
        if (sum - 1.0).abs() > tol {
            return Err(DomainError::ProbabilitySumMismatch(sum));
        }
        Ok(())
    }
}

impl DixonColesParams {
    /// Validate finite parameter vectors of matching non-empty length and bounded `rho`.
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.attack.is_empty() || self.attack.len() != self.defense.len() {
            return Err(DomainError::InvalidParams(
                "attack and defense vectors must be non-empty and equal length",
            ));
        }
        if self.attack.len() > MAX_TEAMS {
            return Err(DomainError::InvalidParams(
                "team count exceeds safety cap MAX_TEAMS",
            ));
        }
        if self.attack.iter().any(|v| !v.is_finite()) || self.defense.iter().any(|v| !v.is_finite())
        {
            return Err(DomainError::InvalidParams(
                "attack and defense entries must be finite",
            ));
        }
        if !self.home_adv.is_finite() {
            return Err(DomainError::InvalidParams("home_adv must be finite"));
        }
        if !self.rho.is_finite() || self.rho.abs() >= MAX_RHO_ABS {
            return Err(DomainError::InvalidParams(
                "rho must be finite and strictly inside (-0.99, 0.99)",
            ));
        }
        Ok(())
    }
}

impl SimConfig {
    /// Construct a default conservative virtual-only simulation configuration.
    #[must_use]
    pub fn virtual_default(initial_bankroll: f64) -> Self {
        Self {
            mode: ExecutionMode::VirtualOnly,
            kelly_fraction: 0.25,
            max_stake_pct: 0.05,
            initial_bankroll,
        }
    }

    /// Enforce simulation-only mode and hard Kelly/bankroll caps.
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.mode != ExecutionMode::VirtualOnly {
            return Err(DomainError::SimulationOnly(SimulationOnlyError {
                requested_mode: self.mode.as_str().to_owned(),
            }));
        }
        if !self.kelly_fraction.is_finite()
            || self.kelly_fraction <= 0.0
            || self.kelly_fraction > 1.0
        {
            return Err(DomainError::InvalidKellyFraction(self.kelly_fraction));
        }
        if !self.max_stake_pct.is_finite()
            || self.max_stake_pct <= 0.0
            || self.max_stake_pct > MAX_ALLOWED_STAKE_PCT
        {
            return Err(DomainError::InvalidMaxStakePct(self.max_stake_pct));
        }
        if !self.initial_bankroll.is_finite() || self.initial_bankroll <= 0.0 {
            return Err(DomainError::InvalidBankroll(self.initial_bankroll));
        }
        Ok(())
    }

    /// Verify a proposed absolute stake against the current virtual bankroll cap.
    pub fn validate_stake(&self, stake: f64, bankroll: f64) -> Result<(), DomainError> {
        self.validate()?;
        if !bankroll.is_finite() || bankroll < 0.0 {
            return Err(DomainError::InvalidBankroll(bankroll));
        }
        let max_stake = bankroll * self.max_stake_pct;
        let limit = if bankroll == 0.0 {
            0.0
        } else {
            max_stake * (1.0 + 1e-12)
        };
        if !stake.is_finite() || stake < 0.0 || stake > limit {
            return Err(DomainError::InvalidStake(stake));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_mode_rejects_live_modes() {
        assert_eq!(
            ExecutionMode::parse("virtual_only"),
            Ok(ExecutionMode::VirtualOnly)
        );
        assert_eq!(
            ExecutionMode::parse("VIRTUAL"),
            Ok(ExecutionMode::VirtualOnly)
        );
        for bad in ["live", "real", "real_money", "broker", ""] {
            let err = ExecutionMode::parse(bad).unwrap_err();
            assert!(err.to_string().contains("simulation-only"));
        }
    }

    #[test]
    fn sim_config_enforces_hard_caps() {
        let ok = SimConfig::virtual_default(1000.0);
        assert!(ok.validate().is_ok());
        assert!(ok.validate_stake(50.0, 1000.0).is_ok());
        assert!(ok.validate_stake(50.01, 1000.0).is_err());
        assert!(ok.validate_stake(-1.0, 1000.0).is_err());
        assert!(ok.validate_stake(f64::NAN, 1000.0).is_err());

        for bad_k in [0.0, -0.1, 1.01, f64::INFINITY, f64::NAN] {
            let cfg = SimConfig {
                kelly_fraction: bad_k,
                ..ok
            };
            assert!(cfg.validate().is_err());
        }
        for bad_max in [0.0, -0.05, 0.2501, 0.5, f64::NAN] {
            let cfg = SimConfig {
                max_stake_pct: bad_max,
                ..ok
            };
            assert!(cfg.validate().is_err());
        }
        for bad_bank in [0.0, -100.0, f64::INFINITY, f64::NAN] {
            let cfg = SimConfig {
                initial_bankroll: bad_bank,
                ..ok
            };
            assert!(cfg.validate().is_err());
        }
    }

    #[test]
    fn odds_probs_and_match_validation() {
        let odds = MarketOdds {
            home: 2.1,
            draw: 3.4,
            away: 3.8,
        };
        assert!(odds.validate().is_ok());
        assert!(odds.overround().unwrap() > 1.0);
        assert!(MarketOdds {
            home: 1.0,
            draw: 3.0,
            away: 3.0
        }
        .validate()
        .is_err());
        assert!(MarketOdds {
            home: f64::NAN,
            draw: 3.0,
            away: 3.0
        }
        .validate()
        .is_err());

        let m = Match {
            home: TeamId(0),
            away: TeamId(1),
            home_goals: 2,
            away_goals: 1,
            days_ago: 14.0,
        };
        assert!(m.validate().is_ok());
        assert!(Match {
            away: TeamId(0),
            ..m
        }
        .validate()
        .is_err());
        assert!(Match {
            days_ago: -1.0,
            ..m
        }
        .validate()
        .is_err());

        let p = OutcomeProbs {
            home: 0.5,
            draw: 0.25,
            away: 0.25,
        };
        assert!(p.validate(1e-9).is_ok());
        assert!(OutcomeProbs {
            home: 0.5,
            draw: 0.5,
            away: 0.2
        }
        .validate(1e-6)
        .is_err());
        let zeros = OutcomeProbs {
            home: 0.0,
            draw: 0.0,
            away: 0.0,
        };
        for bad_tol in [f64::NAN, f64::INFINITY, -1e-6] {
            assert_eq!(
                zeros.validate(bad_tol).unwrap_err().to_string(),
                format!("tolerance must be finite and >= 0.0, got {bad_tol}")
            );
            assert!(p.validate(bad_tol).is_err());
        }
    }
}
