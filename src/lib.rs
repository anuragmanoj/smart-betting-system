//! Clean-room, simulation-only Dixon-Coles football probability engine.
//!
//! All execution is strictly virtual (`ExecutionMode::VirtualOnly`) with no
//! network, broker, or payment dependencies.

#![forbid(unsafe_code)]

pub mod domain;

pub use domain::{
    DixonColesParams, DomainError, ExecutionMode, Fixture, MarketOdds, Match, Outcome,
    OutcomeProbs, SimConfig, SimulationOnlyError, TeamId, MAX_ALLOWED_STAKE_PCT,
    MAX_RHO_ABS,
};
