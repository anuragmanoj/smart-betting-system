# Security Policy

## Scope & Safety Invariants

`smart-betting-system` is a **simulation-only** Dixon-Coles football probability and fractional Kelly bankroll modeling engine:

- **Zero unsafe code:** `#![forbid(unsafe_code)]` is enforced on both library and binary crates.
- **Zero external crate dependencies:** `[dependencies]` is empty; there are no network, broker, payment, or live-execution libraries.
- **Virtual-only execution:** `ExecutionMode` only permits `VirtualOnly`; any non-virtual mode string fails closed with `SimulationOnlyError`.
- **Resource & DoS bounds:**
  - `MAX_JSON_BYTES = 32 MiB` on stdin and `parse_json`
  - `MAX_JSON_NODES = 1_500_000` cumulative parsed JSON value nodes
  - `MAX_BACKTEST_BYTES = 512 MiB` and `MAX_BACKTEST_NODES = 16_000_000` for the `backtest` command alone, because several seasons of tennis need about 200 MB. Such a file takes about 2 GB of memory
  - `MAX_JSON_DEPTH = 64` on both JSON parse (including empty containers) and serialize paths
  - `MAX_DECODE_ITEMS = 100_000` on decoded match, fixture, and simulation event arrays
  - `MAX_TEAMS = 1024` on fitted and decoded team vectors
  - `MAX_GOALS = 30` (`1..=30`) on 1X2 scoreline grid integration
  - `MAX_FIT_ITER = 10_000` (`1..=10_000`) on L-BFGS iterations
  - `MAX_ALLOWED_STAKE_PCT = 0.25` and strict zero-stake enforcement when virtual bankroll is `0.0`

## Reporting a Vulnerability

Please report security issues privately by opening a GitHub Security Advisory on `anuragmanoj/smart-betting-system` rather than a public issue. Include:

1. A minimal reproducing JSON payload or Rust test case.
2. Expected vs. observed behavior (panic, OOM, unbounded loop, or invariant violation).
3. Rust toolchain version (`rustc --version`).

Confirmed security defects are prioritized for a prompt patch release with regression coverage in `tests/adversarial.rs`.
