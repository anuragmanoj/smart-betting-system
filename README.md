# smart-betting-system

> **Disclaimer — Simulation & Research Only:** This project is strictly a virtual/paper-trading mathematical simulation engine for statistical modeling research. It contains **no** network clients, **no** bookmaker integrations, **no** wallet or payment handling, and **no** real-money execution path. Live/real-money modes are rejected at parse and validation time with `SimulationOnlyError`. Do not rely on synthetic simulations as financial or wagering advice.

Zero-dependency Rust 2021 implementation of:
- **Dixon-Coles (1997)** time-decayed bivariate Poisson MLE with analytical gradients and L-BFGS optimization.
- **Multiplicative & Shin** market overround devigging.
- **Fractional Kelly** stake sizing with hard bankroll caps (`0 < kelly_fraction <= 1.0`, `0 < max_stake_pct <= 0.25`).
- **Local stdin/stdout JSON CLI** (`fit`, `predict`, `simulate`) plus a thin stdlib Python adapter.

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
python3 benchmarks/bench.py --verify
```

## License

MIT — see [LICENSE](LICENSE).
