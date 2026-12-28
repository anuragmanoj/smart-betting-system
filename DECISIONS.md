# Architectural Decisions

## ADR-001: Zero-Dependency Rust 2021 Core
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Implement all domain validation, Dixon-Coles MLE fitting, devigging, fractional Kelly sizing, and JSON CLI serialization using Rust 2021 standard library only (`[dependencies]` empty, `#![forbid(unsafe_code)]`).
- **Rationale:** Eliminates supply-chain risk, guarantees zero hidden network or broker dependencies, keeps compile times fast, and produces a portable single binary.
- **Alternatives considered:** `serde` + `ndarray` + `argmin` crates (rejected to keep the crate self-contained and auditable with zero transitive dependencies).

## ADR-002: Simulation-Only Execution Guard
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Restrict `ExecutionMode` to `VirtualOnly`. Any attempt to parse or deserialize live/real-money modes fails with `SimulationOnlyError`, and all bankroll guards reject non-finite values, `kelly_fraction` outside `(0.0, 1.0]`, and `max_stake_pct` outside `(0.0, 0.25]`.
- **Rationale:** The system is strictly an educational and research simulation engine; enforcing the boundary in the type system and validator prevents accidental misuse.
- **Alternatives considered:** Runtime feature flag for external execution (rejected permanently).

## ADR-003: Dixon-Coles Bivariate Poisson with Analytical L-BFGS
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Fit time-decayed Dixon-Coles parameters (`attack`, `defense`, `home_adv`, `rho`) via analytical-gradient L-BFGS with Armijo backtracking, `sum(attack) = 0` projection, `tau >= 1e-12` clamping, `rho` bounded to `(-0.99, 0.99)`, and a tiny configurable L2 ridge penalty (`1e-4` default).
- **Rationale:** Provides fast, deterministic convergence across sparse and dense fixture sets while maintaining close numerical parity with a pure-Python reference implementation.
- **Alternatives considered:** Nelder-Mead or numerical finite-difference optimization (rejected as too slow and less accurate).

## ADR-004: Stdin/Stdout JSON CLI & Python Adapter
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Expose `fit`, `predict`, and `simulate` subcommands communicating via JSON on stdin/stdout using a custom bounded-depth parser/serializer (`src/json_io.rs`), paired with a thin stdlib Python subprocess wrapper.
- **Rationale:** Keeps all I/O strictly local with no sockets or servers while making benchmarking and notebook integration straightforward.
- **Alternatives considered:** HTTP daemon or C FFI bindings (rejected for attack surface and packaging complexity).

## ADR-005: Exact Unsigned Integer Tokens & Infeasible Tau Trial Rejection
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Preserve exact unsigned integer JSON tokens via `JsonValue::UInt(u64)` (rejecting `>= 2^53` float tokens in `as_u64()`), enforce `MAX_JSON_DEPTH` on both parse and serialize paths, validate all four low-score `tau` factors strictly above `MIN_TAU` during MLE line search while retaining `MIN_TAU` clamping on public `tau_correction`, and guard all bankroll simulator output metrics with `is_finite()`.
- **Rationale:** Closes subtle boundary rounding, stack-recursion, and MLE-bias edge cases surfaced during code review without introducing external dependencies.
- **Alternatives considered:** Relying solely on `f64` tokens in JSON or clamping negative `tau` silently inside MLE (rejected because `u64::MAX` rounds upward in `f64` and silent clamping biases likelihood gradients).

## ADR-006: v0.2 Adversarial Bounds & Strict Resource Caps
- **Status:** Accepted
- **Date:** 2026-12-28
- **Summary:** Enforce explicit upper bounds across all untrusted inputs (`MAX_GOALS = 30` eagerly in `predict_fixtures` and CLI `run_predict`, `MAX_FIT_ITER = 10_000`, `MAX_TEAMS = 1024` in `DixonColesParams::validate()`, `MAX_JSON_BYTES = 32 MiB` in `parse_json`, `MAX_DECODE_ITEMS = 100_000` in array decoders, `MAX_JSON_DEPTH = 64` on empty containers, and exact zero-stake enforcement when `bankroll == 0.0`).
- **Rationale:** Prevents CPU/memory DoS on malformed or hostile JSON inputs (including empty fixture lists with oversized `max_goals` and deeply nested empty arrays) and closes floating-point tolerance bypasses at zero bankroll.
- **Alternatives considered:** Deferring validation until inner loops (rejected because empty batches bypassed parameter and grid-size checks).
