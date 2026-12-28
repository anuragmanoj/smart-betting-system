//! Simulation-only sports forecasting and walk-forward evaluation.
//!
//! All execution is strictly virtual (`ExecutionMode::VirtualOnly`) with no
//! network, broker, or payment dependencies.

#![forbid(unsafe_code)]

pub mod backtest;
pub mod dixon_coles;
pub mod domain;
pub mod json_io;
pub mod kelly;

pub use backtest::Sport;
pub use dixon_coles::{
    FitConfig, FitResult, DEFAULT_MAX_GOALS, MAX_FIT_ITER, MAX_GOALS, MAX_TEAMS, MIN_TAU,
};
pub use domain::{
    DixonColesParams, DomainError, ExecutionMode, Fixture, MarketOdds, Match, Outcome,
    OutcomeProbs, SimConfig, SimulationOnlyError, TeamId, MAX_ALLOWED_STAKE_PCT, MAX_RHO_ABS,
};
pub use json_io::{
    parse_json, parse_json_within, JsonError, JsonValue, MAX_BACKTEST_BYTES, MAX_BACKTEST_NODES,
    MAX_DECODE_ITEMS, MAX_JSON_BYTES, MAX_JSON_DEPTH, MAX_JSON_NODES,
};
pub use kelly::{DevigMethod, SimEvent, SimStep, SimSummary};
