# Sports Data & News Feeds (`feeds`)

Optional Python 3 standard-library package for downloading historical sports results, decimal odds where openly licensed datasets include them, and public RSS sports news headlines across seven sports:

- `soccer`
- `basketball` (`nba`)
- `american_football` (`nfl`)
- `ice_hockey` (`nhl`)
- `baseball` (`mlb`)
- `tennis` (`atp`, `wta`)
- `cricket` (`ipl`, `odi`)

The Rust simulation and pricing engine stays strictly offline. This package runs separately, writes normalized JSON files, and uses zero third-party Python dependencies.

## CLI Usage

```bash
# List verified adapters, excluded leads, and public RSS feeds
python3 -m feeds list

# Fetch historical results (and odds when available) for a sport and season range
python3 -m feeds fetch --sport nfl --seasons 2023-2025 --out nfl_games.json
python3 -m feeds fetch --sport tennis --seasons 2023-2025 --source pinnacle --out tennis_games.json

# Fetch public RSS headlines (titles, links, UTC timestamps, and simple tags only)
python3 -m feeds news --sport nba --out nba_news.json
```

### Optional Keyed Odds API

Current prices of upcoming games from The Odds API (`--source the_odds_api`) are supported strictly via the `THE_ODDS_API_KEY` environment variable:

```bash
THE_ODDS_API_KEY="..." python3 -m feeds fetch --sport cricket --source the_odds_api --out cricket_odds.json
```

Past prices of the same vendor need a paid plan. `plan` shows the cost without using the network, and `fetch` stops at the limit you set for that run, as long as an answer costs the documented 10 credits. It ends at once if one costs more:

```bash
python3 -m feeds.old_prices plan --sport nfl --from 2025-09-01 --to 2025-09-30 --at 16:00,23:00
```

Answers are kept in `feeds/cache/old_prices/`, without the key, so nothing is paid for twice. They are the vendor's data: never commit or share them.

Current prices: games already in play are left out, and `--seasons` does not apply. It covers the Premier League, NBA, NFL, NHL, MLB, the French Open (men), the IPL and international T20 cricket. Keys are never accepted on the command line, printed in errors or logs, or written to disk.

## Shared Game Format

Each `fetch` output file has the structure `{"games": [...]}` sorted by `(start_utc, event_id)`:

- `sport`: `"soccer" | "basketball" | "american_football" | "ice_hockey" | "baseball" | "tennis" | "cricket"`
- `league`: competition name
- `event_id`: unique identifier within `source`
- `start_utc`: `"YYYY-MM-DDTHH:MM:SSZ"` (date-only sources use `"T00:00:00Z"` and include `"time_known": false`)
- `home`, `away`: team or player names (for `tennis`, `neutral` is always `true` and player A/B ordering is derived from a deterministic pre-match SHA-256 hash over `(start_utc, league, sorted_players)` so ordering never leaks the match winner)
- `neutral`: boolean
- `home_score`, `away_score`: numeric final score or `null` when unplayed / no-result
- `result`: `"home" | "away" | "draw" | null`
- `odds_home`, `odds_draw`, `odds_away`: decimal odds `> 1.0` or `null`
- `odds_kind`: `"closing" | "opening" | "unknown" | "fair" | null`. `"fair"` marks a price without the bookmaker's margin. It can score a forecast, but nobody offers it, so it must never fund a bet.
- `source`: adapter identifier

Optional facts, present only when a source has them:

- Known before the start: `local_date`, `stage` (`"regular"` or `"playoff"`), `venue`, `home_lead` and `away_lead` (starting quarterback or pitcher), `pool` (leagues whose teams share one rating scale), `tier`, `level` and `surface` (tennis)
- Known afterwards: `home_games`, `away_games` (tennis)
- Extra prices: `open_home`, `open_draw`, `open_away`, `best_home`, `best_draw`, `best_away`

Which rows count:

- A void game, such as a walkover, keeps its row with a null result. Nobody knows beforehand that a game will be void.
- Where two sides cannot meet twice in a day, a meeting listed twice on one date counts once. A tennis match moved to the next day at the same tournament counts only on its new date.
- Two sources are joined by date, teams and final score, which tells the games of a doubleheader apart. If they name different winners, or it is unclear which game a price belongs to, the game stays without a price.

`feeds.history` joins priced seasons to older results and gives each franchise one name across moves. `research.datasets` uses it to build the test files.

## News Format & Pre-Game Helper

Each `news` output file has the structure `{"news": [...]}` containing headline metadata only (`title`, `link`, `published_utc`, `sport`, `source`, `tags`); article bodies (`<description>`, `<content:encoded>`, `<summary>`) are discarded. Simple tags (`injury`, `suspension`, `transfer`, `weather`, `lineup`, `coaching`) are matched on the headline text.

To attach news to games in Python without lookahead leakage:

```python
from feeds import attach_news_before_game, attach_news_to_games

pre_game_headlines = attach_news_before_game(game, news_items)
enriched_games = attach_news_to_games(games, news_items, require_participant_match=True)
```

Only items matching `game["sport"]` with `published_utc` strictly earlier than `game["start_utc"]` are attached.

## Verified Data Sources & Attribution

| Adapter (`source`) | Sport | Seasons used | Prices | Licence |
|---|---|---|---|---|
| `nflverse` | `american_football` | 1999-2026 | closing | [CC-BY-4.0](https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md) |
| `openfootball` | `soccer` | 18 leagues, recent seasons | none | [CC0-1.0](https://raw.githubusercontent.com/openfootball/football.json/master/LICENSE.md) |
| `hoopr_nba` | `basketball` | 2003-2026 | none | [CC-BY-4.0](https://github.com/sportsdataverse/hoopR-nba-data/blob/main/LICENSE.md) |
| `neil_paine_nhl` | `ice_hockey` | 2006-2016 | none | [MIT](https://github.com/Neil-Paine-1/NHL-Player-And-Team-Ratings/blob/master/LICENSE.txt) |
| `retrosheet` | `baseball` | 2004-2016 | none | [Retrosheet notice](https://www.retrosheet.org/notice.txt) |
| `cricsheet` | `cricket` | 2002-2026 | none | [ODC-BY-1.0](https://cricsheet.org/licensing/) |
| `bigfour` | `basketball`, `ice_hockey`, `baseball` | 2005-2016 | fair | [CC0-1.0 repository](https://github.com/bigfour/competitiveness/blob/master/LICENSE), see caution |
| `bet_better` | `basketball` | 2021-2026 | fair | [CC-BY-4.0 as declared](https://huggingface.co/datasets/edushinka/closing-odds-vs-results-14-leagues), see caution |
| `beat_the_bookie` | `soccer` | 2005-2015 | closing: average and best of many bookmakers | [CC-BY-SA-4.0 as declared](https://www.kaggle.com/datasets/austro/beat-the-bookie-worldwide-football-dataset), see caution |
| `valuebetennis` | `tennis` | 2021-2026 | opening and closing | [CC-BY-4.0](https://www.valuebetennis.com/donnees.htm) |
| `betfair_cricket` | `cricket` (Big Bash) | 2020-2026 | exchange, before commission | [no explicit licence](https://betfair-datascientists.github.io/data/dataListing/), see caution |
| `pinnacle` | six sports | 2024-2025 | opening and closing | [CC-BY-4.0 as declared](https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license), see caution |
| `challenger_tennis` | `tennis` | 2025, to February | closing | [MIT as declared](https://github.com/minmaxxxer/challenger-tennis-odds/blob/main/LICENSE), see caution |
| `cfbfastr` | `american_football` (college) | 2001-2025 | opening 2012-2019, closing 2006-2025 | [CC-BY-4.0 as declared](https://github.com/sportsdataverse/cfbfastR-data/blob/main/LICENSE), see caution |
| `the_odds_api` | all seven, few leagues | upcoming games | live | [The Odds API terms](https://the-odds-api.com/terms/), needs a key |

### Required Source Notices

- **Retrosheet (`retrosheet`):** The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
- **Cricsheet (`cricsheet`):** Match data provided by Cricsheet (https://cricsheet.org/) under the Open Data Commons Attribution License (ODC-BY 1.0).
- **CC-BY-4.0 Sources (`nflverse`, `cfbfastr`, `hoopr_nba`, `valuebetennis`, `bet_better`, `pinnacle`):** Data provided by `nflverse/nflverse-data`, `sportsdataverse/cfbfastR-data`, `sportsdataverse/hoopR-nba-data`, `www.valuebetennis.com`, `edushinka/closing-odds-vs-results-14-leagues`, and `minmaxxxer/pinnacle-historical-odds` under Creative Commons Attribution 4.0 International; transformed into the shared JSON game format.

### Public RSS Feeds Used

- **BBC Sport RSS (`bbc_sport_rss`):** Covers all 7 sports (`https://www.bbc.co.uk/news/10628494`, personal/non-commercial reader use).
- **The Guardian Sport RSS (`guardian_sport_rss`):** Covers all 7 sports (`https://www.theguardian.com/help/feeds`, personal/non-commercial aggregator use).
- **ESPN RSS (`espn_rss`):** Covers `soccer`, `basketball`, `american_football`, `ice_hockey`, and `baseball` (`https://www.espn.com/espn/news/story?page=rssinfo`, unmodified headlines with attribution and direct `espn.com` article links).

### Source Caution

Several price files were collected from sites with their own terms, so the declared licence may not cover the prices themselves. Use all of these for private, non-commercial research, and do not redistribute them:

- `bigfour`: study data whose notes point to personal, non-commercial terms for the prices.
- `beat_the_bookie`: collected from odds portals. The 2010-11 season is almost missing for the major leagues.
- `bet_better`: built from The Odds API, whose own terms apply.
- `cfbfastr`: the prices were collected from many bookmakers and odds sites. Only one bookmaker per game is used.
- `betfair_cricket`: published for modelling with a disclaimer and no licence.
- `pinnacle` and `challenger_tennis`: one author's repositories. Match IDs refer to Flashscore, whose terms forbid extraction. Use them only as a cross-check.

Downloaded files stay in `feeds/cache/`, which git ignores.

### Leads Checked and Excluded

- **`football-data.co.uk` (`soccer`):** Excluded. `https://football-data.co.uk/data.php` states that data is for private individuals only and explicitly forbids automated bots/scrapers and commercial or data-training products, with no open redistribution licence.
- **`tennis-data.co.uk` (`tennis`):** Excluded. Automated HTTPS requests to `https://www.tennis-data.co.uk/alldata.php` return `HTTP 403 Forbidden`, and no automated-access licence is published.
- **`nflverse/nfldata` (`american_football`):** Excluded in favour of `nflverse/nflverse-data`. `nflverse/nfldata` has no `LICENSE` file in its repository root, whereas `nflverse/nflverse-data` publishes `schedules/games.csv` under `CC-BY-4.0`.
- **`moneypuck.com` (`ice_hockey`):** Excluded in favour of `neil_paine_nhl` (MIT) and `pinnacle` (CC-BY-4.0) because `https://moneypuck.com/data.htm` restricts free use to non-commercial / ad-hoc journalistic use and blocks unapproved scraping.
- **`flancast90/sportsbookreview-scraper` (`basketball`):** Excluded because the MIT licence covers the scraper, not the scraped prices, and the site's terms bar automated copying.
- **`minmaxxxer/atp-wta-matches-with-odds` (`tennis`):** Excluded because it was collected from Flashscore, whose terms forbid extraction.
- **`Tennismylife/TML-Database` (`tennis`):** Excluded because the repository publishes no licence file and moved active updates off GitHub.

## HTTP Client & Untrusted Content Safeguards

- **HTTPS only & strict host allowlist:** Rejects `http://`, `file://`, embedded URL credentials, and any host or HTTP redirect outside `DEFAULT_ALLOWED_HOSTS`.
- **Bounded transfers & polite rate limiting:** Enforces a per-response byte ceiling (default 64 MiB), request timeout (default 25s), generic User-Agent (`smart-betting-feeds/0.1`), atomic on-disk cache (`feeds/cache/`, ignored by git), and per-host minimum request delay (default 0.5s).
- **Untrusted archive & XML parsing:** Never invokes `eval`, `exec`, or `pickle`. ZIP archives are read strictly in memory without disk extraction, rejecting path traversal (`..`, leading `/`), symlinks, decompression bombs, and members compressed with anything but deflate. XML feeds are size-capped and scanned to reject `<!DOCTYPE` and `<!ENTITY` declarations prior to parsing.

## Running Offline Tests

```bash
python3 -m unittest discover -s feeds/tests
```
