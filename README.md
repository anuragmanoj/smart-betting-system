# smart-betting-system

> **Disclaimer — Simulation & Research Only:** This repository is strictly a virtual/paper-trading mathematical simulation engine for statistical modeling research. It contains **no** network clients, **no** bookmaker integrations, **no** payment or wallet code, and **no** real-money execution path. Live/real-money modes are rejected at parse and validation time with `SimulationOnlyError`. Do not treat synthetic simulations as financial or wagering advice.

Zero-dependency Rust 2021 (`#![forbid(unsafe_code)]`, empty `[dependencies]`) implementation of:
- **Dixon-Coles (1997)** time-decayed bivariate Poisson MLE with analytical gradients, projected L-BFGS optimization, `sum(attack) = 0` identifiability, infeasible low-score `tau` rejection, and `0..=10` 1X2 probability inference with unseen-team league-mean fallback.
- **Multiplicative & Shin devigging** (rationalized bisection solver for insider-trading proportion `z`, graceful fallback on zero/negative overround).
- **Fractional Kelly criterion** with hard runtime guards (`0 < kelly_fraction <= 1.0`, `0 < max_stake_pct <= 0.25`, `0 <= stake <= bankroll * max_stake_pct`, combined multi-selection cap, finite-value checks).
- **Local stdin/stdout JSON CLI** (`fit`, `predict`, `simulate`) using a custom bounded-depth JSON codec (`MAX_JSON_DEPTH = 64`, exact `u64` tokens, strict UTF-16/hex escape validation) plus a thin stdlib Python subprocess wrapper.

## Layout

```text
src/
  lib.rs            # Public API exports (#![forbid(unsafe_code)])
  domain.rs         # TeamId, Match, MarketOdds, ExecutionMode::VirtualOnly, validation
  dixon_coles.rs    # Time-decayed MLE, projected L-BFGS, tau correction, 1X2 prediction
  kelly.rs          # Multiplicative/Shin devigging, fractional Kelly, bankroll simulator
  json_io.rs        # Bounded-depth zero-dependency JSON codec and typed schema helpers
  main.rs           # Stdin/stdout CLI: fit, predict, simulate
python/
  smart_betting_adapter.py  # Thin stdlib subprocess wrapper
tests/
  determinism.rs    # Determinism, tau bounds, devig monotonicity, Kelly edge cases
  cli_smoke.rs      # End-to-end CLI round-trip and safety-rejection tests
benchmarks/
  bench.py          # Pure-Python baseline vs Rust subprocess benchmark harness
  results/          # Measured JSON and Markdown reports
contracts/
  CONTRACT.json     # Verification contract and performance targets
```

## CLI Usage

Build the release binary:

```bash
cargo build --release
```

Subcommands accept JSON on `stdin` and write JSON to `stdout`:

- `smart-betting-system fit` — `{ "matches": [...], "config": { "xi", "l2_reg", "max_iter", "tol" } }`
- `smart-betting-system predict` — `{ "params": {...}, "fixtures": [{"home": 0, "away": 1}], "max_goals": 10 }`
- `smart-betting-system simulate` — `{ "config": { "mode": "virtual_only", "kelly_fraction", "max_stake_pct", "initial_bankroll" }, "events": [...] }`

## Verified Benchmark Summary

Fixed synthetic workload (`20` teams, `1,000` historical matches MLE fit, `500` fixture 1X2 predictions, `500` virtual Kelly simulation events) on `macOS-27.2.1-arm64-arm-64bit`, Python `3.12.7` (see [benchmarks/results/README.md](benchmarks/results/README.md)):

| Stage | Python (ms) | Rust Subprocess (ms) | Rust In-Engine (ms) |
| --- | ---: | ---: | ---: |
| fit | 4122.541 | 69.477 | 64.083 |
| predict | 11.838 | 5.224 | 0.304 |
| simulate | 4.768 | 7.772 | 0.185 |
| **total** | **4139.147** | **82.474** | **64.572** |

- **End-to-end subprocess speedup:** `50.19x`
- **In-engine compute speedup:** `64.10x`
- **Max 1X2 probability diff:** `4.556e-10` (target `<= 1e-6`)
- **Log-likelihood diff:** `6.821e-13`

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
python3 benchmarks/bench.py --verify
```

## License

MIT — see [LICENSE](LICENSE).
