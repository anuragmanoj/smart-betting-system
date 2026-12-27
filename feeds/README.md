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

Live or upcoming market prices from The Odds API (`--source the_odds_api`) are supported strictly via the `THE_ODDS_API_KEY` environment variable:

```bash
THE_ODDS_API_KEY="..." python3 -m feeds fetch --sport cricket --source the_odds_api --out cricket_odds.json
```

Keys are never accepted on the command line, never printed in errors or logs, and responses fetched with keyed URLs are never written to the disk cache.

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
- `odds_kind`: `"closing" | "opening" | "unknown" | null`
- `source`: adapter identifier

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

| Adapter (`source`) | Sport(s) | Verified Rows (`2023-2025`) | Rows With Odds | Licence | Licence / Terms URL |
|---|---|---:|---:|---|---|
| `nflverse` | `american_football` | 855 | 855 | CC-BY-4.0 | https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md |
| `openfootball` | `soccer` | 5,256 | 0 | CC0-1.0 | https://raw.githubusercontent.com/openfootball/football.json/master/LICENSE.md |
| `hoopr_nba` | `basketball` | 3,965 | 0 | CC-BY-4.0 | https://github.com/sportsdataverse/hoopR-nba-data/blob/main/LICENSE.md |
| `neil_paine_nhl` | `ice_hockey` | 4,103 | 0 | MIT | https://github.com/Neil-Paine-1/NHL-Player-And-Team-Ratings/blob/master/LICENSE.txt |
| `retrosheet` | `baseball` | 7,289 | 0 | Retrosheet Attribution Notice | https://www.retrosheet.org/notice.txt |
| `cricsheet` | `cricket` | 825 | 0 | ODC-BY-1.0 | https://cricsheet.org/licensing/ |
| `pinnacle` | `tennis` | 4,698 | 4,697 | CC-BY-4.0 (data) / MIT (code) | https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license |
| `challenger_tennis` | `tennis` | 900 | 891 | MIT | https://github.com/minmaxxxer/challenger-tennis-odds/blob/main/LICENSE |
| `pinnacle` | `soccer` | 10,243 | 10,243 | CC-BY-4.0 (data) / MIT (code) | https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license |
| `pinnacle` | `basketball` | 1,321 | 1,321 | CC-BY-4.0 (data) / MIT (code) | https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license |
| `pinnacle` | `american_football` | 285 | 285 | CC-BY-4.0 (data) / MIT (code) | https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license |
| `pinnacle` | `ice_hockey` | 1,396 | 1,396 | CC-BY-4.0 (data) / MIT (code) | https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license |
| `pinnacle` | `baseball` | 2,458 | 2,458 | CC-BY-4.0 (data) / MIT (code) | https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license |
| `the_odds_api` | All 7 sports (optional) | env-keyed | env-keyed | The Odds API Terms (`THE_ODDS_API_KEY`) | https://the-odds-api.com/terms/ |

### Required Source Notices

- **Retrosheet (`retrosheet`):** The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
- **Cricsheet (`cricsheet`):** Match data provided by Cricsheet (https://cricsheet.org/) under the Open Data Commons Attribution License (ODC-BY 1.0).
- **CC-BY-4.0 Sources (`nflverse`, `hoopr_nba`, `pinnacle`):** Data provided by `nflverse/nflverse-data`, `sportsdataverse/hoopR-nba-data`, and `minmaxxxer/pinnacle-historical-odds` under Creative Commons Attribution 4.0 International; transformed into the shared JSON game format.

### Public RSS Feeds Used

- **BBC Sport RSS (`bbc_sport_rss`):** Covers all 7 sports (`https://www.bbc.co.uk/news/10628494`, personal/non-commercial reader use).
- **The Guardian Sport RSS (`guardian_sport_rss`):** Covers all 7 sports (`https://www.theguardian.com/help/feeds`, personal/non-commercial aggregator use).
- **ESPN RSS (`espn_rss`):** Covers `soccer`, `basketball`, `american_football`, `ice_hockey`, and `baseball` (`https://www.espn.com/espn/news/story?page=rssinfo`, unmodified headlines with attribution and direct `espn.com` article links).

### Source Caution

`pinnacle` and `challenger_tennis` come from one author's recently created repositories. The author declares the licences above, and match IDs refer to Flashscore, so the right to relicense the original prices is not independently confirmed. Use them for private research, and check the rights before publishing or redistributing the data.

### Leads Checked and Excluded

- **`football-data.co.uk` (`soccer`):** Excluded. `https://football-data.co.uk/data.php` states that data is for private individuals only and explicitly forbids automated bots/scrapers and commercial or data-training products, with no open redistribution licence.
- **`tennis-data.co.uk` (`tennis`):** Excluded. Automated HTTPS requests to `https://www.tennis-data.co.uk/alldata.php` return `HTTP 403 Forbidden`, and no automated-access licence is published.
- **`nflverse/nfldata` (`american_football`):** Excluded in favour of `nflverse/nflverse-data`. `nflverse/nfldata` has no `LICENSE` file in its repository root, whereas `nflverse/nflverse-data` publishes `schedules/games.csv` under `CC-BY-4.0`.
- **`moneypuck.com` (`ice_hockey`):** Excluded in favour of `neil_paine_nhl` (MIT) and `pinnacle` (CC-BY-4.0) because `https://moneypuck.com/data.htm` restricts free use to non-commercial / ad-hoc journalistic use and blocks unapproved scraping.
- **`Tennismylife/TML-Database` (`tennis`):** Excluded because the repository publishes no licence file and moved active updates off GitHub.

## HTTP Client & Untrusted Content Safeguards

- **HTTPS only & strict host allowlist:** Rejects `http://`, `file://`, embedded URL credentials, and any host or HTTP redirect outside `DEFAULT_ALLOWED_HOSTS`.
- **Bounded transfers & polite rate limiting:** Enforces a per-response byte ceiling (default 64 MiB), request timeout (default 25s), generic User-Agent (`smart-betting-feeds/0.1`), atomic on-disk cache (`feeds/cache/`, ignored by git), and per-host minimum request delay (default 0.5s).
- **Untrusted archive & XML parsing:** Never invokes `eval`, `exec`, or `pickle`. ZIP archives are read strictly in memory without disk extraction, rejecting path traversal (`..`, leading `/`), symlinks, and decompression bombs. XML feeds are size-capped and scanned to reject `<!DOCTYPE` and `<!ENTITY` declarations prior to parsing.

## Running Offline Tests

```bash
python3 -m unittest discover -s feeds/tests
```
