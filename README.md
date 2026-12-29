# smart-betting-system

> **Disclaimer — Simulation & Research Only:** The Rust engine is strictly a virtual/paper-trading mathematical simulation engine for statistical modeling research. The engine contains **no** network clients, and the repository has **no** bookmaker integrations, **no** payment or wallet code, and **no** real-money execution path. Live/real-money modes are rejected at parse and validation time with `SimulationOnlyError`. Do not treat synthetic simulations as financial or wagering advice.

Zero-dependency Rust 2021 (`#![forbid(unsafe_code)]`, empty `[dependencies]`) implementation of:
- **Dixon-Coles (1997)** time-decayed bivariate Poisson MLE with analytical gradients, projected L-BFGS optimization, `sum(attack) = 0` identifiability, infeasible low-score `tau` rejection, and `0..=10` 1X2 probability inference with unseen-team league-mean fallback.
- **Multiplicative & Shin devigging** (rationalized bisection solver for insider-trading proportion `z`, graceful fallback on zero/negative overround).
- **Fractional Kelly criterion** with hard runtime guards (`0 < kelly_fraction <= 1.0`, `0 < max_stake_pct <= 0.25`, `0 <= stake <= bankroll * max_stake_pct`, combined multi-selection cap, finite-value checks).
- **Seven-sport walk-forward backtests** with online Elo or [ratings that know their own uncertainty](#ratings-that-know-their-own-uncertainty), a blend with the market price, virtual settlement, matched market scores and seeded intervals.
- **Local stdin/stdout JSON CLI** (`fit`, `predict`, `simulate`, `backtest`) using a custom bounded-depth JSON codec (`MAX_JSON_DEPTH = 64`, exact `u64` tokens, strict UTF-16/hex escape validation) plus a thin stdlib Python subprocess wrapper.

## Layout

```text
src/
  lib.rs            # Public API exports (#![forbid(unsafe_code)])
  domain.rs         # TeamId, Match, MarketOdds, ExecutionMode::VirtualOnly, validation
  dixon_coles.rs    # Time-decayed MLE, projected L-BFGS, tau correction, 1X2 prediction
  kelly.rs          # Multiplicative/Shin devigging, fractional Kelly, bankroll simulator
  json_io.rs        # Bounded-depth zero-dependency JSON codec and typed schema helpers
  backtest.rs       # Walk-forward scheduling and virtual selection
  backtest/         # Rating models, market blend, shared game format, scoring and settlement
  main.rs           # Stdin/stdout CLI for all four commands
examples/
  tune.rs           # Searches the settings in src/backtest/tuned.json
feeds/              # Optional downloader for results, prices and headlines
research/           # Data sets, plain Python reference model, the hidden test and its results
python/
  smart_betting_adapter.py  # Thin stdlib subprocess wrapper
tests/
  determinism.rs    # Determinism, tau bounds, devig monotonicity, Kelly edge cases
  cli_smoke.rs      # End-to-end CLI round-trip and safety-rejection tests
  backtest.rs       # Chronology, model, matched scores, virtual ledger and guard tests
  adversarial.rs    # Hostile and malformed input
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
- `smart-betting-system backtest` — `{"games":[...],"config":{...}}` (config is optional)

## Walk-forward backtest

Pass a games file directly on stdin (512 MiB maximum). This synthetic example has one priced result and one unpriced result.

```sh
cargo run --quiet --release -- backtest <<'JSON'
{
  "games": [
    {"sport":"basketball","league":"Example","source":"sample","event_id":"g1",
     "start_utc":"2025-01-01T19:00:00Z","home":"A","away":"B","neutral":true,
     "home_score":90,"away_score":95,"result":"away",
     "odds_home":3.0,"odds_draw":null,"odds_away":1.5,"odds_kind":"closing"},
    {"sport":"basketball","league":"Example","source":"sample","event_id":"g2",
     "start_utc":"2025-01-03T00:00:00Z","time_known":false,"home":"B","away":"A","neutral":false,
     "home_score":88,"away_score":86,"result":"home",
     "odds_home":null,"odds_draw":null,"odds_away":null,"odds_kind":null}
  ],
  "config": {
    "mode":"virtual_only","initial_bankroll":1000,"warmup_games":0,"min_edge":0,
    "kelly_fraction":0.25,"max_stake_pct":0.05,"margin_scaling":false,
    "season_gap_days":90,"season_regression":0.25,"bootstrap_seed":42,
    "include_predictions":false
  }
}
JSON
```

The example shows the basic options with their defaults. It yields two predictions, one matched market and one lost virtual stake of 50. Set `include_predictions` to true to audit the chronological `predictions` array by `source`, `event_id` and `probs` (home, draw, away).

### Data and timing

- Use distinct participant names, a stable league and a unique string `event_id` within each `source`. Remove duplicate coverage across sources before combining files. For tennis, assign A/B independently of the result and set `neutral` to true.
- Supply UTC starts as `YYYY-MM-DDTHH:MM:SSZ`. For date-only data use midnight and `time_known: false`. The default is true. Rows sort by start, event ID and source. Equal starts form one group. A date-only game counts from midnight, so its forecast uses only what was known by then.
- A result reaches ratings, warm-up counts and the bank once it is known: `result_lag_hours` after the start, or after the end of the day for a date-only game. The data has no finish times. With the default delay of 0 an earlier start counts as settled, which overlapping games can violate, so set a delay before interpreting returns.
- `result` is authoritative (`home`, `draw`, `away` or `null`). A null result, such as a walkover, counts only in `games`, and its bet holds the stake until the release time. Scores can be null. Ratings and the `warmup_games` counter are separate per sport and league. A game below the required count trains the model without scoring or staking.
- Supply decimal odds greater than 1 or null. Use `odds_kind` of `opening`, `closing`, `unknown` or null. This label cannot verify when a quote was available. Filter for comparable pre-start quotes before interpreting returns.

### Rating assumptions

`fit` and `predict` still use Dixon-Coles for soccer. The backtest uses online Elo for all seven sports to avoid fitting the full history again at each start. These are **untuned starting values**.

| Sport | K | Home points | Margin unit |
| --- | ---: | ---: | ---: |
| soccer | 20 | 60 | 1 |
| basketball | 20 | 65 | 10 |
| american_football | 32 | 55 | 7 |
| ice_hockey | 16 | 35 | 2 |
| baseball | 8 | 25 | 3 |
| tennis | 24 | 0 | 1 |
| cricket | 20 | 40 | 30 |

Ratings start equal. For home minus away rating plus home points (zero bonus when neutral), use `p = 1 / (1 + 10^(-difference / 400))`. Two-way probabilities are `[p, 0, 1-p]`. Soccer uses Davidson weights `[p, (2/3) × sqrt(p × (1-p)), 1-p]` normalized to sum to one. Equal neutral teams have a 25% draw probability.

After the group, add `K × (actual − expected)` to the home rating and subtract it from the away rating. Draws count half in both actual and expected scores. With `margin_scaling`, a decisive result with both scores multiplies K by `min(2, 1 + 0.5 × ln(1 + absolute_margin / unit))`. Leave it off for incomparable score units. After at least `season_gap_days` UTC calendar days without a result, each participant loses `season_regression` of its deviation from the starting rating before prediction. Set the fraction to zero to disable regression.

### Reading the report

Each entry of `by_sport` runs with its own starting bankroll. `overall` replays all sports together with one shared bankroll, so its monetary totals can differ from the sum of the independent runs.

- `games` counts input rows. `predicted` counts non-null results after warm-up. Soccer draws are scored and settled as a third outcome. Two-way ties (`void_draws`) update Elo and return any reserved stake, with no binary score, bet count or turnover.
- `model` scores every eligible forecast, including unpriced games. **Compare `model_with_odds` against `market`** on exactly the same complete markets, including games with no bet. Soccer requires all three prices. Other sports require home and away with no draw price. Market probabilities are normalized reciprocal odds.
- Each score block gives its own `games`, mean `log_loss` (natural log, probability floor `1e-12`) and mean `brier_score` (sum of squared errors over outcomes per game). Lower is better.
- Select at most one outcome per complete market: the highest positive `probability × decimal_odds − 1`, if it lies between `min_edge` (0.02 means 2% expected net return per unit) and `max_edge`. Fractional Kelly sizes each stake against the balance that is free at that moment. The per-game cap cannot exceed 25%. If requests exceed the balance, shrink all proportionally. A stake stays reserved until its result is known.
- `bets`, `staked` and `profit` count settled virtual exposure. `roi` is profit divided by stakes. `max_drawdown` is the largest fractional fall from a prior balance peak, including the initial balance. Empty counts are zero and unavailable measurements are null.
- `roi_ci95` is the 2.5th and 97.5th percentile interval from 2,000 seeded resamples of whole betting groups with replacement. Each resample divides summed profit by summed stake. Fewer than two betting groups give null. This describes realized stakes under independent groups. It does not refit ratings, replay compounding or account for serial dependence and parameter selection. Keep a separate holdout for evaluation.

### Ratings that know their own uncertainty

`"model": "ratings"` replaces Elo with one model for all sports. Each team, starting quarterback or pitcher, and player on a surface has a strength **and** a measure of how sure we are of it. A result moves the uncertain ones most. Once a game is over, its last price before the start serves as a second clue to how strong both sides are. A game's own price never reaches its own rating forecast. The model learns from the winning margin, so supply scores: a win without them counts as a level game, or hardly more.

| Option | Default | Meaning |
| --- | --- | --- |
| `model` | `"elo"` | `"ratings"` switches to the model above, with the settings in `src/backtest/tuned.json` |
| `ratings` | tuned | Change single settings: `{"tennis": {"noise": 0.6}}` |
| `score_from` | first game | First UTC date that counts. Earlier games only teach. |
| `levels` | all | Competition levels that count, such as `["itf"]` (the `level` field of a game). All others still teach. |
| `result_lag_hours` | 0 | Hours after the start before a result may be used |
| `report_blend` | false | Also score a blend of model and market |
| `bet_with` | `"model"` | `"blend"`, or `"market"` for the recalibrated market alone |
| `bet_at` | `"close"` | `"open"` uses `open_home`/`open_draw`/`open_away`, `"best"` uses `best_*` |
| `max_edge` | none | Skip offers that look too good to be true. They are often mistakes in the data. |

The report then adds:

- `recalibrated`: the market's own forecast, stretched or shrunk to fit earlier games. `blend` adds the ratings to it. Both are refitted on fixed dates, 30 days apart, from results known by then.
- `comparisons`: mean log loss of one forecast minus the other, with a 95% interval from whole UTC days. **`blend_vs_recalibrated` below zero is what the ratings add.** `blend_vs_market` also includes the gain from correcting prices that are generally too sure or not sure enough.
- `flat`: the same bets with one unit each, so a few large stakes cannot decide the result. `days` counts the different days behind the interval.
- `closing_value`: with `bet_at: "open"`, the bet's price against the margin-free closing price. Only rows with `odds_kind: "closing"` count.

`odds_kind: "fair"` marks prices without a bookmaker's margin. They score the market and never fund a bet.

Development tools, not part of the engine:

- `cargo run --release --example tune -- <sport> <games.json> <out.json> [level,level] [--all]` searches the settings.
- `python3 research/parity.py <games.json>` compares the engine with a plain Python version of the same model.
- `python3 research/evaluate.py --data DIR --out FILE --rehearse` runs the test described in [ADR-013](DECISIONS.md) on the tuning years.

## Real-Data Backtest

The optional [`feeds`](feeds/README.md) package downloads results and odds in the format the `backtest` command reads. It is separate from the engine, which stays offline. It also fetches news headlines, which no model uses yet. The only news the ratings see is who starts as quarterback or pitcher.

First run at revision `aec4e3f`, with settings chosen before looking at results (quarter Kelly, 2% stake cap, 3% minimum edge, 100-game warm-up per league):

| Sport | Bets | ROI | 95% interval | Log loss: model | Log loss: market |
| --- | ---: | ---: | --- | ---: | ---: |
| American football | 554 | -9.9% | -22.3% to 3.4% | 0.639 | 0.604 |
| Baseball | 1,646 | -1.1% | -6.6% to 4.7% | 0.683 | 0.677 |
| Basketball | 1,008 | -7.8% | -18.6% to 2.5% | 0.621 | 0.582 |
| Ice hockey | 937 | -8.6% | -17.4% to 0.4% | 0.673 | 0.654 |
| Soccer | 6,665 | -14.4% | -27.2% to -2.6% | 1.029 | 0.982 |
| Tennis | 3,965 | -7.9% | -14.6% to -1.1% | 0.658 | 0.594 |

The market forecast better than the model in every sport, so this Elo baseline has no demonstrated edge. Cricket had results but no free odds. Odds covered one season, except American football with three. Later corrections to the timing change these numbers slightly.

### Hidden test

Model, settings and betting rules were frozen in revision `ce37abb`. They were then scored once, on seasons no new model had seen. [ADR-013](DECISIONS.md) holds the rules, [hidden_test.json](research/results/hidden_test.json) all numbers. Lower log loss is better. The last column shows what the ratings add to the market price, in thousandths of log loss with a 95% interval. Below zero helps. Bold results still hold after Holm's correction for making 12 comparisons at once.

| Test | Price | Seasons | Priced games | Log loss: ratings | Log loss: market | Added by the ratings |
| --- | --- | --- | ---: | ---: | ---: | --- |
| NFL | closing | 2016-2026 | 2,984 | 0.623 | 0.609 | +0.03 (-0.11 to +0.18) |
| NBA | closing | 2011-2026 | 11,810 | 0.602 | 0.588 | +0.02 (-0.10 to +0.15) |
| NHL | closing | 2011-2016 | 5,633 | 0.675 | 0.672 | +0.01 (-0.01 to +0.03) |
| MLB | closing | 2012-2016 | 12,136 | 0.679 | 0.676 | +0.02 (-0.02 to +0.06) |
| Soccer | closing | 2011-2015 | 32,678 | 1.016 | 1.009 | +0.02 (-0.00 to +0.03) |
| Cricket | closing | 2020-2026 | 638 | 0.680 | 0.670 | -0.04 (-0.20 to +0.12) |
| Tennis main tour | closing | 2024-2026 | 19,882 | 0.595 | 0.590 | -0.07 (-0.19 to +0.06) |
| Tennis main tour | opening | 2024-2026 | 20,835 | 0.595 | 0.592 | **-0.51 (-0.76 to -0.26)** |
| Tennis Challenger | closing | 2024-2026 | 52,748 | 0.596 | 0.591 | -0.11 (-0.23 to +0.02) |
| Tennis Challenger | opening | 2024-2026 | 54,912 | 0.597 | 0.593 | **-0.45 (-0.69 to -0.23)** |
| Tennis ITF | closing | 2024-2026 | 41,446 | 0.567 | 0.559 | -0.25 (-0.50 to -0.02) |
| Tennis ITF | opening | 2024-2026 | 44,237 | 0.566 | 0.558 | **-0.58 (-0.89 to -0.26)** |

| Virtual bets of one unit | Bets | Return | 95% interval |
| --- | ---: | ---: | --- |
| Tennis at opening prices, results known after 36 hours (the main question) | 2,361 | +1.3% | -2.1% to +4.7% |
| The same after 5 hours | 3,747 | +0.5% | -2.4% to +3.2% |
| The same after 84 hours | 1,586 | +2.6% | -1.2% to +6.4% |
| Soccer at the best of many prices | 17,893 | -0.4% | -2.3% to +1.6% |

- **There is no evidence that this makes money.** The main interval includes zero. Measured against the fair closing price, the bets were worth +0.4% on the main tour, -1.5% on the Challenger tour and -3.8% on the ITF tour. A lasting edge usually shows a clear plus there.
- The new ratings forecast better than Elo in all nine tests. In tennis they add a little to opening prices. No gain could be shown at closing prices or in the other six sports.
- In the last practice year the same rules returned +9.1% on 532 bets (`evaluate.py --rehearse`). That is how much better a model can look on seasons it was built with.
- Real bets would probably do worse: the archived opening prices carry no time stamp, and bookmakers accept only small stakes on lower tennis events.

### College football, and why no prices were bought

[ADR-014](DECISIONS.md) fixed this test before it was run, once, at revision `2575c0f`. The settings come from the seasons 2001-2015. [college_test.json](research/results/college_test.json) holds all numbers. As above, the last column is in thousandths of log loss.

| Price | Seasons | Priced games | Log loss: ratings | Log loss: market | Added by the ratings (thousandths) |
| --- | --- | ---: | ---: | ---: | --- |
| closing | 2016-2025 | 7,153 | 0.530 | 0.509 | +0.00 (-0.38 to +0.36) |
| opening | 2016-2019 | 3,364 | 0.482 | 0.471 | +0.01 (-0.55 to +0.57) |

- The ratings add nothing to the bookmaker's price. At opening prices they found 6 bets, which lost 21%. Too few to mean anything.
- The gate for a paid month of historical prices needed a gain at opening prices and at least 100 bets with a positive return. Both failed, so nothing was bought. [`feeds.old_prices`](feeds/README.md) can download such prices if a later model passes. Its tests use made-up answers. The vendor's published sample was read with it once by hand. It has never fetched a real price.
- The ratings still forecast much better than Elo: 0.499 against 0.575 on 8,635 games.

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
ruff check .
python3 -m pytest -q
python3 benchmarks/bench.py --verify
```

## License

MIT — see [LICENSE](LICENSE).
