# Benchmark Results

- **Platform:** `macOS-27.2.1-arm64-arm-64bit`
- **Python:** `3.12.7`
- **Workload:** 1,000 matches (20 teams) MLE fit + 500 fixture 1X2 predictions + 500 virtual Kelly simulation events

| Stage | Python (ms) | Rust Subprocess (ms) | Rust In-Engine (ms) |
| --- | ---: | ---: | ---: |
| fit | 4122.541 | 69.477 | 64.083 |
| predict | 11.838 | 5.224 | 0.304 |
| simulate | 4.768 | 7.772 | 0.185 |
| **total** | **4139.147** | **82.474** | **64.572** |

- **End-to-end subprocess speedup:** **50.19x**
- **In-engine compute speedup:** **64.10x**
- **Fit throughput (matches/s):** Python `242.6` | Rust subprocess `14393.2` | Rust in-engine `15604.8`
- **Max 1X2 probability diff:** `4.556e-10` (limit `1e-6`)
- **Log-likelihood diff:** `6.821e-13`
- **Final bankroll diff:** `9.564e-08`
