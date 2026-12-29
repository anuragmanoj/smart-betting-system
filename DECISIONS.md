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

## ADR-007: Grouped walk-forward evaluation for seven sports
- **Status:** Accepted. ADR-012 replaces the rules on when results are known.
- **Date:** 2026-12-27
- **Summary:** Replay shared-format game rows locally with independent sport and league Elo histories. Use Davidson draw weights for soccer backtests and retain Dixon-Coles for soccer fitting and prediction. Freeze all predictions and stake requests at each UTC start, or across the date if any time is unknown. Settle each group once with the existing virtual-only Kelly guards. Reject duplicate JSON keys so a later field cannot silently replace a mode or limit. The `backtest` command alone may read 512 MiB and 16,000,000 JSON values, because several seasons of tennis need about 200 MB. Of the other limits in ADR-006, only the nesting depth applies to it. The number of games and teams is limited by the 16,000,000 values alone.
- **Rationale:** Repeated full-history fits grow expensive as the history expands. Online updates require one pass after sorting and can learn from outcomes without scores. Separating all-game and price-matched accuracy prevents missing odds from biasing the model versus market comparison. Each sport has a standalone bankroll, while the overall run shares capital across sports. Paired settlement-group resampling preserves simultaneous exposure and stake weights. Earlier starts are assumed settled because finish times are unavailable.
- **Alternatives considered:** Refit Dixon-Coles before every soccer group (repeated optimization), process ties in file order (leaks results and reuses winnings), discard all unpriced rows (loses training and accuracy data), or bootstrap individual returns (breaks same-time groups and ignores stake size).

## ADR-008: Optional data feeds kept outside the engine
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Keep downloads in a separate standard-library Python package, `feeds/`. It writes the games file that `backtest` reads, allows only listed HTTPS hosts, and never places bets.
- **Rationale:** Real results and odds are needed to test the models, while the Rust engine keeps its zero-dependency, offline guarantee.
- **Alternatives considered:** A network client in the Rust crate (breaks ADR-001), or committing datasets (repository size and redistribution terms).

## ADR-009: Uncertainty-aware ratings and a walk-forward market baseline
- **Status:** Accepted
- **Date:** 2026-12-28
- **Summary:** Use one margin-based rating model across the seven sports for evaluation. Keep Elo as the default for existing reports. Fit the blend and a market-only recalibration separately for each sport using earlier results available by midnight UTC, in prediction order. With a result delay, reserve virtual stakes until settlement and size new bets from the free balance. Keep the settings search outside the shipped binary and reserve the check years for comparison.
- **Rationale:** Fixed Elo updates treat a new starter and a well-observed team alike. Tracking uncertainty lets a result move the less certain strengths more, including after long breaks. A blend can improve on quoted probabilities simply by adjusting market confidence. Comparing paired log losses against a market recalibrated on the same history isolates the extra information from the ratings. Whole-day resampling keeps related results together. Fair prices provide a benchmark only. All stakes remain virtual.
- **Alternatives considered:** Keep separate Elo rules for each sport (no uncertainty per strength), compare only against the raw market (confounds calibration with model contribution), or fit weights on the full history (leaks future outcomes).

## ADR-010: Past prices and recent play teach the ratings
- **Status:** Accepted
- **Date:** 2026-12-28
- **Summary:** Once a game is over, its closing price joins its result as a second look at the same margin. Both are weighed by how sure they are and move the ratings once. In tennis, a player who has played recently gets a small edge that fades. A game's own price never reaches its own rating forecast.
  - **Search:** `examples/tune.rs` picks the numbers on the tuning years and scores priced games where a sport has them. A part joins only if it improves the fit by more than the Bayesian information criterion charges for an extra setting. The result is `src/backtest/tuned.json`, with separate sets for the Challenger and ITF tours.
  - **Blend:** Each weight is pulled towards "trust the market" with a prior spread of 0.05, so a small sample cannot move it far.
- **Rationale:** On the last tuning years, held back from the search, past prices clearly cut the log loss in baseball, soccer and tennis. The gain was less certain in basketball and hockey, and American football did not change. More than 50 other ideas were tried on single sports (rest, travel, home edges, playoffs, a goals model and more). Two passed every check: recent play in tennis, and a compressed score margin in tennis. The search already offers the second one and gave it no weight.
- **Alternatives considered:** Applying price and result one after the other (counts the result too much, because the ratings do not store how two players' errors move together), choosing settings by the score of the blend (the search then inflates the model to escape the pull), or a weaker pull (no better on any sport, and more false bets in American football).

## ADR-011: Margin-free prices score forecasts and never fund bets
- **Status:** Accepted
- **Date:** 2026-12-28
- **Summary:** Mark prices without a bookmaker's margin with `odds_kind: "fair"`. The engine scores the market with them and refuses to stake on them.
- **Rationale:** Free long price histories for basketball, hockey and baseball exist only in this form. Nobody offers such prices, so a simulated profit on them would be fiction.
- **Alternatives considered:** Adding an assumed margin (the return would then depend on the assumption), or leaving three sports without a market comparison.

## ADR-012: One rule decides when a result is known
- **Status:** Accepted
- **Date:** 2026-12-28
- **Summary:** Ratings, blend, virtual bank and the settings search all learn a result at the same moment: `result_lag_hours` after the game began. A game known only by its date may have begun at any time of that day, so its wait starts when the day ends. Results are learned in the order they become known. Blend weights are refitted on fixed dates, 30 days apart. A void game ties up its stake like any other, because nobody knows beforehand that it will be void. Date, teams and tournament decide which rows are the same game, never the score alone: a meeting listed twice on one day counts once, and a tennis match moved to the next day at the same tournament counts only on its new date.
- **Rationale:** A review before the hidden test found ways for a forecast or a stake to depend on something not known yet. Date-only results, about four in ten ITF matches, came out at the next midnight even with a 36-hour delay. A tie could move the date of a refit. Dropping void games from the data changed what other games could use. Repeats were first found by their identical score, which would also delete a genuine rematch that happened to end the same way.
- **Alternatives considered:** Freezing the whole day when one start time is unknown (a later cancellation then changes earlier forecasts), learning strictly in order of start (one unknown time holds back every later result), or refitting as soon as enough scored games are in (their outcome decides the date).

## ADR-013: Hidden test fixed before it is run
- **Status:** Accepted
- **Date:** 2026-12-28
- **Summary:** Every sport has a fixed first test day (`SCORE_FROM` in `research/datasets.py`). Model, settings and betting rules come from earlier games only, are committed, and are then scored once by `research/evaluate.py`. There are nine tests: six sports, and tennis split into main tour, Challenger and ITF.
  - **Question 1, forecast:** Is the log loss of the blend (ratings plus market) below that of the market? Asked for each test at the latest price, and for the three tennis tests at the opening price as well: at most 12 comparisons.
  - **Question 2, own information:** The same against a market that was only recalibrated. This separates what the ratings know from a general bias in the prices.
  - **Question 3, money:** What do flat one-unit virtual bets return on the three tennis tests together, at opening prices and an expected gain of 1% to 5%? Only an interval above zero supports the claim that this could make money.
  - **Statistics:** 95% intervals resample whole UTC days, and fewer than 20 days get none. Holm's method corrects the p-values of questions 1 and 2, each across its own comparisons.
  - **Timing:** The delay is five hours, or 36 hours for opening prices, because those quotes carry no time stamp. Runs at 5 and 84 hours show how much this matters.
  - **Suspect prices:** Some archived tennis prices belong to the other player. No bet is placed above an expected gain of 5%, and questions 1 and 2 are repeated without games where ratings and price differ by more than a factor of 20 in the odds.
  - **Also reported, never as proof:** the new ratings against the first Elo model, results by year, bets at other prices, the virtual bank, and the opening price against the closing price.
- **Known limits:** The first backtest already showed totals for 2023-2025, and the quality of the prices was checked on whole files, test years included. No new model was scored on a test game before the run. The 1% floor was the best of four on the 2022-2023 tennis bets, so their return there flatters it. The 5% ceiling lowers that return: above it the closing price moved towards the bet only half of the time, against 78% for expected gains of 1% to 2%. Question 3 finds only large edges: in trials with a planted edge, one season with a return of 9% still left an interval that included zero, so "not shown" does not mean "no edge". A quote may have been posted before a result the model used. Bookmakers accept only small stakes on lower tennis events, so a return there would not grow with the bank. Cricket ignores the exchange's commission. Betting soccer at the best of many prices repeats a published idea on largely the same data (Kaunitz, Zhong and Kreiner, arXiv:1710.02824), so it is a replication and not new evidence.
- **Outcome:** Run once on 2026-12-28 at revision `ce37abb`. The full tables are in the README.
  - **Question 1:** Yes for the Challenger and ITF tours at both prices (corrected p below 0.01). Not shown in the other eight comparisons.
  - **Question 2:** Yes for all three tennis tests at opening prices (corrected p of 0.01 or less). Not shown at closing prices or in any other sport.
  - **Question 3:** Not shown. 2,361 bets returned +1.3% (-2.1% to +4.7%), after +9.1% on 532 bets in the last practice year (`--rehearse`). The Challenger and ITF bets also got worse prices than the fair closing price on average.
  - **Next model:** These games are used up. A new model needs games played after this run to be tested fairly.
  - **Later fixes:** The engine was changed again after the run. On the tuning and test files of all seven sports, old and new engine give the same reports, byte for byte.
- **Rationale:** Choosing a model on the games that score it makes luck look like skill. Questions announced in advance, one run and a correction for several tries keep the answer honest, including when the answer is that the market wins.
- **Alternatives considered:** Cross-validation over all seasons (leaks later knowledge into earlier forecasts), or one pooled return as the only measure (far noisier than log loss, so a real edge or loss could stay invisible).

## ADR-014: College football, and what must be true before prices are bought
- **Status:** Accepted
- **Date:** 2026-12-29
- **Summary:** College football gets its own rating settings and its own locked test, fixed here before it is run. The data is `cfbfastr`: results since 2001, and one bookmaker's opening (2012-2019) and closing prices. Settings come from the seasons 2001-2015. The games from 2016-08-01 to the 2025 season are scored once with `research/evaluate.py`. Rules, statistics and timing are those of ADR-013.
  - **Question 1, forecast:** Is the log loss of the blend below that of the market, at the closing and at the opening price (36 hours)?
  - **Question 2, own information:** The same against the recalibrated market. Holm's method corrects each question across the two prices.
  - **Question 3, money:** What do flat one-unit virtual bets return at the opening price, at an expected gain of 1% to 5%?
  - **Gate for paid prices:** A paid month of historical prices is worth its cost only if question 2 holds at the opening price (corrected p below 0.05) and question 3 rests on at least 100 bets with a return above zero. If either fails, nothing is bought. Passing would justify the purchase, not prove a profit.
- **Known limits:** In the last practice seasons (2014-2015) the blend placed a single bet at opening prices, so question 3 will probably stay open and the gate will probably fail. Before this was written, one idea without ratings (bet where another bookmaker pays more than Pinnacle's margin-free price) was tried on every season to 2020, test seasons included, and lost. No rating was scored on a test game. The archive does not say when its opening and closing prices were taken.
- **Outcome:** Run once on 2026-12-29 at revision `2575c0f`. The tables are in the README.
  - **Questions 1 and 2:** Not shown at either price. The ratings change the log loss of the recalibrated market by less than 0.0001 (-0.0004 to +0.0004 at closing, -0.0006 to +0.0006 at opening prices).
  - **Question 3:** Open. 6 bets, return -21%.
  - **Gate:** Failed on both parts. No prices were bought.
- **Rationale:** More prices cannot help a model that finds no bets at the prices already here. College football has many teams and few experts, so free prices of that sport are the cheapest place to look for an edge first.
- **Alternatives considered:** Buying first and testing afterwards (pays for an answer that free data can give), or scoring the NBA, NHL and MLB again (ADR-013 has used those games up).
