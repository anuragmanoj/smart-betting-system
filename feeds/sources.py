"""Verified sports data adapters and excluded-source documentation."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import re
import stat
import urllib.parse
import zipfile
from dataclasses import dataclass
from typing import Any, Callable
from zoneinfo import ZoneInfo

from . import archives
from .http_client import (
    HttpClient,
    HttpClientError,
    ResponseTooLargeError,
    UnsafeContentError,
    safe_iter_zip_members,
)
from .schema import (
    american_to_decimal,
    compute_result_from_scores,
    format_utc_datetime,
    make_game,
    normalize_iso_utc,
    normalize_sport,
    order_tennis_match,
    parse_decimal_odds,
    parse_score,
    sort_and_validate_games,
)


@dataclass(frozen=True)
class SourceAdapter:
    name: str
    sports: tuple[str, ...]
    includes_odds: bool
    licence: str
    licence_url: str
    data_url: str
    description: str
    fetch_fn: Callable[[HttpClient, str, set[int]], list[dict[str, Any]]]
    requires_env_key: str | None = None


@dataclass(frozen=True)
class ExcludedLead:
    name: str
    sport: str
    url: str
    terms_url: str
    reason: str


EXCLUDED_LEADS: tuple[ExcludedLead, ...] = (
    ExcludedLead(
        name="football-data.co.uk",
        sport="soccer",
        url="https://football-data.co.uk/",
        terms_url="https://football-data.co.uk/data.php",
        reason="Terms state data is for private individuals only and explicitly forbid automated bots/scrapers/AI and commercial or data-training products; no open redistribution licence.",
    ),
    ExcludedLead(
        name="tennis-data.co.uk",
        sport="tennis",
        url="https://www.tennis-data.co.uk/alldata.php",
        terms_url="https://www.tennis-data.co.uk/alldata.php",
        reason="Server returns HTTP 403 Forbidden to non-spoofed automated HTTPS clients; no open licence permitting automated retrieval.",
    ),
    ExcludedLead(
        name="nflverse/nfldata",
        sport="american_football",
        url="https://github.com/nflverse/nfldata",
        terms_url="https://github.com/nflverse/nfldata",
        reason="Repository root publishes no LICENSE file (unclear redistribution terms); replaced by official nflverse/nflverse-data schedules release under CC-BY-4.0.",
    ),
    ExcludedLead(
        name="moneypuck.com",
        sport="ice_hockey",
        url="https://moneypuck.com/data.htm",
        terms_url="https://moneypuck.com/data.htm",
        reason="Restricted to non-commercial and ad-hoc journalistic use and blocks unapproved scraping; replaced by MIT-licensed Neil-Paine-1 NHL dataset and CC-BY-4.0 Pinnacle dataset.",
    ),
    ExcludedLead(
        name="flancast90/sportsbookreview-scraper",
        sport="basketball",
        url="https://github.com/flancast90/sportsbookreview-scraper",
        terms_url="https://www.sportsbookreview.com/",
        reason="The MIT licence covers the scraper, not the scraped prices, and the site's terms bar automated copying.",
    ),
    ExcludedLead(
        name="minmaxxxer/atp-wta-matches-with-odds",
        sport="tennis",
        url="https://huggingface.co/datasets/minmaxxxer/atp-wta-matches-with-odds",
        terms_url="https://www.flashscore.com/terms-of-use/",
        reason="Collected from Flashscore, whose terms forbid extraction. The pinnacle source has the same uploader, so use it only as a private cross-check.",
    ),
    ExcludedLead(
        name="Tennismylife/TML-Database",
        sport="tennis",
        url="https://github.com/Tennismylife/TML-Database",
        terms_url="https://github.com/Tennismylife/TML-Database/blob/master/README.md",
        reason="No open-source licence file in repository and updated dataset moved off GitHub.",
    ),
)

_ET_ZONE = ZoneInfo("America/New_York")

# code, stable league name (as in the priced data), time zone, country, tier
_OPENFOOTBALL_LEAGUES: tuple[tuple[str, str, str, str, int], ...] = (
    ("en.1", "Premier League", "Europe/London", "England", 1),
    ("en.2", "EFL Championship", "Europe/London", "England", 2),
    ("en.3", "EFL League One", "Europe/London", "England", 3),
    ("es.1", "LaLiga", "Europe/Madrid", "Spain", 1),
    ("es.2", "LaLiga 2", "Europe/Madrid", "Spain", 2),
    ("de.1", "Bundesliga", "Europe/Berlin", "Germany", 1),
    ("de.2", "2. Bundesliga", "Europe/Berlin", "Germany", 2),
    ("it.1", "Serie A", "Europe/Rome", "Italy", 1),
    ("it.2", "Serie B", "Europe/Rome", "Italy", 2),
    ("fr.1", "Ligue 1", "Europe/Paris", "France", 1),
    ("fr.2", "Ligue 2", "Europe/Paris", "France", 2),
    ("nl.1", "Eredivisie", "Europe/Amsterdam", "Netherlands", 1),
    ("pt.1", "Primeira Liga (Liga Portugal)", "Europe/Lisbon", "Portugal", 1),
    ("be.1", "Belgian Pro League (Jupiler)", "Europe/Brussels", "Belgium", 1),
    ("at.1", "Austrian Bundesliga", "Europe/Vienna", "Austria", 1),
    ("gr.1", "Greek Super League", "Europe/Athens", "Greece", 1),
    ("sco.1", "Scottish Premiership", "Europe/London", "Scotland", 1),
    ("tr.1", "Turkish Super Lig", "Europe/Istanbul", "Turkey", 1),
)

SOCCER_POOLS: dict[str, tuple[str, int]] = {
    name: (country, tier) for _, name, _, country, tier in _OPENFOOTBALL_LEAGUES
}

_CRICSHEET_ARCHIVES: tuple[tuple[str, str], ...] = (
    ("IPL", "https://cricsheet.org/downloads/ipl_json.zip"),
    ("ODI", "https://cricsheet.org/downloads/odis_json.zip"),
    ("BBL", "https://cricsheet.org/downloads/bbl_json.zip"),
    ("BBL", "https://cricsheet.org/downloads/wbb_json.zip"),
)

_PINNACLE_SPORT_MAP: dict[str, str] = {
    "soccer": "soccer",
    "basketball": "basketball",
    "american football": "american_football",
    "ice hockey": "ice_hockey",
    "baseball": "baseball",
    "tennis": "tennis",
}

_ODDS_API_SPORT_KEYS: dict[str, tuple[tuple[str, str], ...]] = {
    "soccer": (("soccer_epl", "English Premier League"),),
    "basketball": (("basketball_nba", "NBA"),),
    "american_football": (("americanfootball_nfl", "NFL"),),
    "ice_hockey": (("icehockey_nhl", "NHL"),),
    "baseball": (("baseball_mlb", "MLB"),),
    "tennis": (("tennis_atp_french_open", "ATP Tour"),),
    "cricket": (("cricket_ipl", "IPL"), ("cricket_international_t20", "International T20")),
}


# ---------------------------------------------------------------------------
# 1. NFL — nflverse/nflverse-data schedules/games.csv (CC-BY-4.0, with odds)
# ---------------------------------------------------------------------------


def parse_nflverse_csv(csv_text: str, seasons: set[int]) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    games: list[dict[str, Any]] = []
    for row in reader:
        season_raw = (row.get("season") or "").strip()
        if not season_raw.isdigit() or int(season_raw) not in seasons:
            continue
        game_id = (row.get("game_id") or "").strip()
        gameday = (row.get("gameday") or "").strip()
        home = (row.get("home_team") or "").strip()
        away = (row.get("away_team") or "").strip()
        if not game_id or not gameday or not home or not away:
            continue

        gametime = (row.get("gametime") or "").strip()
        time_known = False
        start_utc = f"{gameday}T00:00:00Z"
        if gametime and re.match(r"^\d{1,2}:\d{2}$", gametime):
            try:
                naive = dt.datetime.strptime(f"{gameday} {gametime}", "%Y-%m-%d %H:%M")
                aware_et = naive.replace(tzinfo=_ET_ZONE)
                start_utc = format_utc_datetime(aware_et)
                time_known = True
            except ValueError:
                start_utc = f"{gameday}T00:00:00Z"
                time_known = False

        home_score = parse_score(row.get("home_score"))
        away_score = parse_score(row.get("away_score"))
        result = compute_result_from_scores(home_score, away_score, allow_draw=True)

        odds_home = american_to_decimal(row.get("home_moneyline"))
        odds_away = american_to_decimal(row.get("away_moneyline"))
        if odds_home is None or odds_away is None:
            odds_home = None
            odds_away = None
        odds_kind = "unknown" if odds_home is not None else None

        neutral = (row.get("location") or "").strip().lower() == "neutral"
        games.append(
            make_game(
                sport="american_football",
                league="NFL",
                event_id=game_id,
                start_utc=start_utc,
                home=home,
                away=away,
                neutral=neutral,
                home_score=home_score,
                away_score=away_score,
                result=result,
                odds_home=odds_home,
                odds_draw=None,
                odds_away=odds_away,
                odds_kind=odds_kind,
                source="nflverse",
                time_known=time_known,
                context={
                    "local_date": gameday,
                    "stage": "regular" if (row.get("game_type") or "REG").strip() == "REG" else "playoff",
                    "venue": row.get("stadium_id"),
                    "home_lead": row.get("home_qb_id"),
                    "away_lead": row.get("away_qb_id"),
                },
            )
        )
    return sort_and_validate_games(games)


def fetch_nflverse(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport != "american_football":
        raise ValueError(f"nflverse only supports american_football, got {sport!r}")
    url = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
    text = client.get_text(url)
    return parse_nflverse_csv(text, seasons)


# ---------------------------------------------------------------------------
# 2. Soccer — openfootball/football.json (CC0-1.0, multi-season results)
# ---------------------------------------------------------------------------


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def parse_openfootball_league_json(
    payload_text: str,
    *,
    season_slug: str,
    league_code: str,
    league_name: str,
    tz_name: str,
) -> list[dict[str, Any]]:
    # The name inside the file changes between seasons, so the caller's name is used.
    doc = json.loads(payload_text)
    if not isinstance(doc, dict):
        raise UnsafeContentError("Expected JSON object in openfootball file")
    pool, tier = SOCCER_POOLS.get(league_name, (None, None))
    matches = doc.get("matches")
    if not isinstance(matches, list):
        return []

    local_tz = ZoneInfo(tz_name)
    games: list[dict[str, Any]] = []
    id_counts: dict[str, int] = {}
    for item in matches:
        if not isinstance(item, dict):
            continue
        date_str = str(item.get("date") or "").strip()
        home = str(item.get("team1") or "").strip()
        away = str(item.get("team2") or "").strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str) or not home or not away:
            continue

        time_str = str(item.get("time") or "").strip()
        time_known = False
        start_utc = f"{date_str}T00:00:00Z"
        if time_str and re.match(r"^\d{1,2}:\d{2}$", time_str):
            try:
                naive = dt.datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
                start_utc = format_utc_datetime(naive.replace(tzinfo=local_tz))
                time_known = True
            except ValueError:
                start_utc = f"{date_str}T00:00:00Z"
                time_known = False

        score_obj = item.get("score")
        home_score: int | float | None = None
        away_score: int | float | None = None
        if isinstance(score_obj, dict):
            ft = score_obj.get("ft")
            if isinstance(ft, list) and len(ft) == 2:
                home_score = parse_score(ft[0])
                away_score = parse_score(ft[1])
        if home_score is None or away_score is None:
            home_score = None
            away_score = None
        result = compute_result_from_scores(home_score, away_score, allow_draw=True)

        base_id = f"{season_slug}_{league_code}_{date_str}_{_slugify(home)}_{_slugify(away)}"
        seq = id_counts.get(base_id, 0) + 1
        id_counts[base_id] = seq
        event_id = base_id if seq == 1 else f"{base_id}_{seq}"

        games.append(
            make_game(
                sport="soccer",
                league=league_name,
                event_id=event_id,
                start_utc=start_utc,
                home=home,
                away=away,
                neutral=False,
                home_score=home_score,
                away_score=away_score,
                result=result,
                source="openfootball",
                time_known=time_known,
                context={"local_date": date_str, "pool": pool, "tier": tier},
            )
        )
    return games


def fetch_openfootball(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport != "soccer":
        raise ValueError(f"openfootball only supports soccer, got {sport!r}")
    games: list[dict[str, Any]] = []
    for yr in sorted(seasons):
        season_slug = f"{yr}-{str(yr + 1)[-2:]}"
        for code, league_name, tz_name, _, _ in _OPENFOOTBALL_LEAGUES:
            url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{season_slug}/{code}.json"
            try:
                text = client.get_text(url)
            except HttpClientError as exc:
                if "HTTP 404" in str(exc):
                    continue
                raise
            games.extend(
                parse_openfootball_league_json(
                    text,
                    season_slug=season_slug,
                    league_code=code,
                    league_name=league_name,
                    tz_name=tz_name,
                )
            )
    return sort_and_validate_games(games)


# ---------------------------------------------------------------------------
# 3. NBA — sportsdataverse/hoopR-nba-data schedules CSV (CC-BY-4.0)
# ---------------------------------------------------------------------------


def parse_hoopr_nba_csv(csv_text: str, seasons: set[int]) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    games: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in reader:
        season_raw = (row.get("season") or "").strip()
        if not season_raw.isdigit() or int(season_raw) not in seasons:
            continue
        event_id = (row.get("game_id") or row.get("id") or "").strip()
        home = (row.get("home_display_name") or row.get("home_name") or "").strip()
        away = (row.get("away_display_name") or row.get("away_name") or "").strip()
        if not event_id or event_id in seen_ids or not home or not away:
            continue
        if home.upper() == "TBD" or away.upper() == "TBD":
            continue
        if (row.get("type_abbreviation") or "").strip().upper() == "ALLSTAR":
            continue

        raw_ts = (row.get("start_date") or row.get("date") or "").strip()
        if not raw_ts:
            continue
        time_valid = (row.get("time_valid") or "true").strip().lower() != "false"
        if time_valid:
            start_utc, time_known = normalize_iso_utc(raw_ts)
        else:
            date_part = raw_ts[:10]
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_part):
                continue
            start_utc = f"{date_part}T00:00:00Z"
            time_known = False

        completed = (row.get("status_type_completed") or "").strip().lower() == "true"
        home_score = parse_score(row.get("home_score")) if completed else None
        away_score = parse_score(row.get("away_score")) if completed else None
        if home_score is None or away_score is None:
            home_score = None
            away_score = None
        result = compute_result_from_scores(home_score, away_score, allow_draw=False)
        neutral = (row.get("neutral_site") or "").strip().lower() == "true"

        seen_ids.add(event_id)
        games.append(
            make_game(
                sport="basketball",
                league="NBA",
                event_id=event_id,
                start_utc=start_utc,
                home=home,
                away=away,
                neutral=neutral,
                home_score=home_score,
                away_score=away_score,
                result=result,
                source="hoopr_nba",
                time_known=time_known,
                context={
                    "local_date": (row.get("game_date") or "").strip()[:10],
                    "stage": "regular" if (row.get("season_type") or "2").strip() == "2" else "playoff",
                },
            )
        )
    return sort_and_validate_games(games)


def fetch_hoopr_nba(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport != "basketball":
        raise ValueError(f"hoopr_nba only supports basketball, got {sport!r}")
    url = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/schedules/nba_games_in_data_repo.csv"
    text = client.get_text(url)
    return parse_hoopr_nba_csv(text, seasons)


# ---------------------------------------------------------------------------
# 4. NHL — Neil-Paine-1/NHL-Player-And-Team-Ratings nhl_elo.csv (MIT)
# ---------------------------------------------------------------------------


def parse_neil_paine_nhl_csv(csv_text: str, seasons: set[int]) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    games: list[dict[str, Any]] = []
    id_counts: dict[str, int] = {}
    for row in reader:
        # Each game has one row per team. At a neutral site neither row is marked as
        # home, so the designated home side is read from the end of the game id.
        listed_home = (row.get("game_ID") or "").strip()[9:] == (row.get("team1") or "").strip()
        neutral = (row.get("neutral") or "").strip() == "1"
        if (row.get("is_home") or "").strip() != "1" and not (neutral and listed_home):
            continue
        season_raw = (row.get("season") or "").strip()
        if not season_raw.isdigit() or int(season_raw) not in seasons:
            continue
        base_id = (row.get("game_ID") or "").strip()
        date_str = (row.get("date") or "").strip()
        home = (row.get("name1") or "").strip()
        away = (row.get("name2") or "").strip()
        if not base_id or not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str) or not home or not away:
            continue

        seq = id_counts.get(base_id, 0) + 1
        id_counts[base_id] = seq
        event_id = base_id if seq == 1 else f"{base_id}_{seq}"

        home_score = parse_score(row.get("score1"))
        away_score = parse_score(row.get("score2"))
        if home_score is None or away_score is None:
            home_score = None
            away_score = None
        result = compute_result_from_scores(home_score, away_score, allow_draw=True)

        games.append(
            make_game(
                sport="ice_hockey",
                league="NHL",
                event_id=event_id,
                start_utc=f"{date_str}T00:00:00Z",
                home=home,
                away=away,
                neutral=neutral,
                home_score=home_score,
                away_score=away_score,
                result=result,
                source="neil_paine_nhl",
                time_known=False,
                context={
                    "local_date": date_str,
                    "stage": "playoff" if (row.get("playoff") or "").strip() == "1" else "regular",
                },
            )
        )
    return sort_and_validate_games(games)


def fetch_neil_paine_nhl(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport != "ice_hockey":
        raise ValueError(f"neil_paine_nhl only supports ice_hockey, got {sport!r}")
    url = "https://raw.githubusercontent.com/Neil-Paine-1/NHL-Player-And-Team-Ratings/master/nhl_elo.csv"
    text = client.get_text(url)
    return parse_neil_paine_nhl_csv(text, seasons)


# ---------------------------------------------------------------------------
# 5. MLB — Retrosheet Game Logs gl{year}.zip (Retrosheet attribution notice)
# ---------------------------------------------------------------------------


def parse_retrosheet_gamelog_text(text: str, seasons: set[int] | None = None) -> list[dict[str, Any]]:
    reader = csv.reader(io.StringIO(text))
    games: list[dict[str, Any]] = []
    id_counts: dict[str, int] = {}
    for row in reader:
        if len(row) < 11:
            continue
        raw_date = row[0].strip()
        if not re.match(r"^\d{8}$", raw_date):
            continue
        year = int(raw_date[:4])
        if seasons is not None and year not in seasons:
            continue
        date_iso = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
        game_num = row[1].strip() or "0"
        away = row[3].strip()
        home = row[6].strip()
        if not home or not away:
            continue

        away_score = parse_score(row[9])
        home_score = parse_score(row[10])
        if home_score is None or away_score is None:
            home_score = None
            away_score = None
        result = compute_result_from_scores(home_score, away_score, allow_draw=True)

        base_id = f"{raw_date}_{home}_{away}_{game_num}"
        seq = id_counts.get(base_id, 0) + 1
        id_counts[base_id] = seq
        event_id = base_id if seq == 1 else f"{base_id}_{seq}"

        games.append(
            make_game(
                sport="baseball",
                league="MLB",
                event_id=event_id,
                start_utc=f"{date_iso}T00:00:00Z",
                home=home,
                away=away,
                neutral=False,
                home_score=home_score,
                away_score=away_score,
                result=result,
                source="retrosheet",
                time_known=False,
                context={
                    "local_date": date_iso,
                    "stage": "regular",
                    "away_lead": row[101] if len(row) > 104 else None,
                    "home_lead": row[103] if len(row) > 104 else None,
                },
            )
        )
    return sort_and_validate_games(games)


def fetch_retrosheet(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport != "baseball":
        raise ValueError(f"retrosheet only supports baseball, got {sport!r}")
    all_games: list[dict[str, Any]] = []
    for yr in sorted(seasons):
        url = f"https://www.retrosheet.org/gamelogs/gl{yr}.zip"
        try:
            archive = client.get_bytes(url)
        except HttpClientError as exc:
            if "HTTP 404" in str(exc):
                continue
            raise
        for _, member_bytes in safe_iter_zip_members(archive, suffix_filter=".txt"):
            txt = member_bytes.decode("utf-8", errors="replace")
            all_games.extend(parse_retrosheet_gamelog_text(txt, seasons={yr}))
    return sort_and_validate_games(all_games)


# ---------------------------------------------------------------------------
# 6. Cricket — Cricsheet JSON match archives (ODC-BY-1.0)
# ---------------------------------------------------------------------------


def parse_cricsheet_match_json(
    json_bytes: bytes,
    *,
    match_id: str,
    default_league: str,
    seasons: set[int] | None = None,
) -> dict[str, Any] | None:
    doc = json.loads(json_bytes.decode("utf-8"))
    if not isinstance(doc, dict):
        return None
    info = doc.get("info")
    if not isinstance(info, dict):
        return None
    dates = info.get("dates")
    if not isinstance(dates, list) or not dates:
        return None
    first_date = str(dates[0]).strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", first_date):
        return None
    if seasons is not None and int(first_date[:4]) not in seasons:
        return None

    teams = info.get("teams")
    if not isinstance(teams, list) or len(teams) != 2:
        return None
    home = str(teams[0]).strip()
    away = str(teams[1]).strip()
    if not home or not away:
        return None

    # Men's and women's sides share a name, and a tour lasts only a few games,
    # so the competition is the format plus the gender, never the tour name.
    gender = str(info.get("gender") or "").strip().lower()
    league = f"{default_league} women" if gender == "female" else default_league

    innings = doc.get("innings")
    runs_by_team: dict[str, int] = {home: 0, away: 0}
    has_innings = False
    if isinstance(innings, list) and innings:
        for inn in innings:
            if not isinstance(inn, dict) or inn.get("super_over"):
                continue
            team_name = str(inn.get("team") or "").strip()
            if team_name not in runs_by_team:
                continue
            overs = inn.get("overs")
            if not isinstance(overs, list):
                continue
            has_innings = True
            for over in overs:
                if not isinstance(over, dict):
                    continue
                for delivery in over.get("deliveries") or []:
                    if isinstance(delivery, dict):
                        runs_obj = delivery.get("runs")
                        if isinstance(runs_obj, dict):
                            total_val = runs_obj.get("total", 0)
                            if isinstance(total_val, int) and not isinstance(total_val, bool):
                                runs_by_team[team_name] += total_val

    outcome = info.get("outcome") if isinstance(info.get("outcome"), dict) else {}
    winner = str(outcome.get("winner") or outcome.get("eliminator") or "").strip()
    outcome_res = str(outcome.get("result") or "").strip().lower()

    result: str | None
    if winner == home:
        result = "home"
    elif winner == away:
        result = "away"
    elif outcome_res in {"tie", "draw"}:
        result = "draw"
    else:
        result = None

    if not has_innings or outcome_res == "no result":
        home_score: int | None = None if outcome_res == "no result" and not has_innings else (runs_by_team[home] if has_innings else None)
        away_score: int | None = None if outcome_res == "no result" and not has_innings else (runs_by_team[away] if has_innings else None)
    else:
        home_score = runs_by_team[home]
        away_score = runs_by_team[away]

    neutral = bool(info.get("neutral_venue", False))
    return make_game(
        sport="cricket",
        league=league,
        event_id=match_id,
        start_utc=f"{first_date}T00:00:00Z",
        home=home,
        away=away,
        neutral=neutral,
        home_score=home_score,
        away_score=away_score,
        result=result,
        source="cricsheet",
        time_known=False,
        context={"local_date": first_date, "venue": str(info.get("venue") or "").split(",")[0]},
    )


def parse_cricsheet_zip(
    archive_bytes: bytes,
    *,
    default_league: str,
    seasons: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Safely parse a Cricsheet JSON zip archive, pre-filtering by README.txt index when present."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise UnsafeContentError(f"Invalid Cricsheet ZIP archive: {exc}") from None

    max_members = 8000
    max_member_bytes = 16 * 1024 * 1024
    max_total_bytes = 1024 * 1024 * 1024

    games: list[dict[str, Any]] = []
    with zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise UnsafeContentError(f"ZIP archive has too many entries ({len(infos)} > {max_members})")

        info_by_name: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            norm = info.filename.replace("\\", "/")
            parts = [p for p in norm.split("/") if p]
            if norm.startswith("/") or ":" in norm or ".." in parts:
                raise UnsafeContentError(f"Unsafe path in ZIP archive: {info.filename!r}")
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if unix_mode and stat.S_ISLNK(unix_mode):
                raise UnsafeContentError(f"Symlink entry rejected in ZIP archive: {info.filename!r}")
            if not info.is_dir():
                info_by_name[norm] = info

        candidate_ids: set[str] | None = None
        if seasons is not None and "README.txt" in info_by_name:
            readme_info = info_by_name["README.txt"]
            if readme_info.file_size <= max_member_bytes:
                readme_txt = zf.read(readme_info).decode("utf-8", errors="replace")
                matched_ids: set[str] = set()
                readme_has_index_rows = False
                for line in readme_txt.splitlines():
                    # Format: 2024-05-26 - club - IPL - male - 1426312 - Kolkata Knight Riders vs Sunrisers Hyderabad
                    parts = [p.strip() for p in line.split(" - ")]
                    if len(parts) >= 6 and re.match(r"^\d{4}-\d{2}-\d{2}$", parts[0]):
                        readme_has_index_rows = True
                        if int(parts[0][:4]) in seasons:
                            matched_ids.add(parts[4])
                if readme_has_index_rows:
                    candidate_ids = matched_ids

        total_uncompressed = 0
        for name, info in sorted(info_by_name.items()):
            if not name.lower().endswith(".json"):
                continue
            stem = name.rsplit("/", 1)[-1][:-5]
            if candidate_ids is not None and stem not in candidate_ids:
                continue
            if info.file_size > max_member_bytes:
                raise ResponseTooLargeError(f"ZIP member {name!r} exceeds {max_member_bytes} bytes")

            chunks: list[bytes] = []
            read_bytes = 0
            with zf.open(info, "r") as handle:
                while True:
                    block = handle.read(65536)
                    if not block:
                        break
                    read_bytes += len(block)
                    total_uncompressed += len(block)
                    if read_bytes > max_member_bytes or total_uncompressed > max_total_bytes:
                        raise ResponseTooLargeError("Cricsheet ZIP decompression exceeded byte limits")
                    chunks.append(block)

            compressed = max(info.compress_size, 1)
            if read_bytes > 1024 * 1024 and (read_bytes / compressed) > 200.0:
                raise UnsafeContentError(f"Suspicious compression ratio on {name!r}")

            parsed = parse_cricsheet_match_json(
                b"".join(chunks),
                match_id=f"{default_league.lower()}_{stem}",
                default_league=default_league,
                seasons=seasons,
            )
            if parsed is not None:
                games.append(parsed)

    return sort_and_validate_games(games)


def fetch_cricsheet(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport != "cricket":
        raise ValueError(f"cricsheet only supports cricket, got {sport!r}")
    all_games: list[dict[str, Any]] = []
    seen_match_nums: set[str] = set()
    for default_league, url in _CRICSHEET_ARCHIVES:
        archive = client.get_bytes(url)
        parsed_list = parse_cricsheet_zip(archive, default_league=default_league, seasons=seasons)
        for game in parsed_list:
            raw_num = game["event_id"].split("_", 1)[1]
            if raw_num not in seen_match_nums:
                seen_match_nums.add(raw_num)
                all_games.append(game)
    return sort_and_validate_games(all_games)


# ---------------------------------------------------------------------------
# 7. Pinnacle 2024-25 Historical Closing Odds (CC-BY-4.0, 6 sports incl. Tennis)
# ---------------------------------------------------------------------------


def _season_matches(season_label: str, date_str: str, seasons: set[int]) -> bool:
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", season_label)]
    if years:
        # Match by the opening year of a split season (e.g. 2024 for "2024-2025")
        # or calendar year for single-year seasons ("2025").
        return years[0] in seasons
    if len(date_str) >= 4 and date_str[:4].isdigit():
        return int(date_str[:4]) in seasons
    return False


def parse_pinnacle_csv(csv_text: str, *, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    games: list[dict[str, Any]] = []
    for row in reader:
        raw_sport = (row.get("sport") or "").strip().lower()
        mapped_sport = _PINNACLE_SPORT_MAP.get(raw_sport)
        if mapped_sport != sport:
            continue
        season_label = (row.get("season") or "").strip()
        date_str = (row.get("date") or "").strip()
        if not _season_matches(season_label, date_str, seasons):
            continue

        match_id = (row.get("match_id") or "").strip()
        league = (row.get("league") or "").strip()
        home = (row.get("home") or "").strip()
        away = (row.get("away") or "").strip()
        if not match_id or not league or not home or not away:
            continue

        raw_start = (row.get("start_time_utc") or date_str).strip()
        start_utc, time_known = normalize_iso_utc(raw_start)

        home_score = parse_score(row.get("home_score"))
        away_score = parse_score(row.get("away_score"))
        raw_result = (row.get("result") or "").strip().lower()
        if raw_result in {"home", "away", "draw"}:
            result: str | None = raw_result
        else:
            result = compute_result_from_scores(home_score, away_score, allow_draw=(sport == "soccer"))

        close_h = parse_decimal_odds(row.get("close_home"))
        close_d = parse_decimal_odds(row.get("close_draw")) if sport == "soccer" else None
        close_a = parse_decimal_odds(row.get("close_away"))
        open_h = parse_decimal_odds(row.get("open_home"))
        open_d = parse_decimal_odds(row.get("open_draw")) if sport == "soccer" else None
        open_a = parse_decimal_odds(row.get("open_away"))

        if close_h is not None and close_a is not None:
            odds_home, odds_draw, odds_away, odds_kind = close_h, close_d, close_a, "closing"
        elif open_h is not None and open_a is not None:
            odds_home, odds_draw, odds_away, odds_kind = open_h, open_d, open_a, "opening"
        else:
            odds_home, odds_draw, odds_away, odds_kind = None, None, None, None

        neutral = False
        if sport == "tennis":
            neutral = True
            first_listed = home
            home, away, home_score, away_score, odds_home, odds_away, result = order_tennis_match(
                seed_key=f"{start_utc}|{league}",
                player1=home,
                player2=away,
                score1=home_score,
                score2=away_score,
                odds1=odds_home,
                odds2=odds_away,
                result12=result,
            )
            if home != first_listed:
                open_h, open_a = open_a, open_h
        if open_h is None or open_a is None:
            open_h = open_d = open_a = None
        pool, tier = SOCCER_POOLS.get(league, (None, None)) if sport == "soccer" else (None, None)

        games.append(
            make_game(
                sport=sport,
                league=league,
                event_id=match_id,
                start_utc=start_utc,
                home=home,
                away=away,
                neutral=neutral,
                home_score=home_score,
                away_score=away_score,
                result=result,
                odds_home=odds_home,
                odds_draw=odds_draw,
                odds_away=odds_away,
                odds_kind=odds_kind,
                source="pinnacle",
                time_known=time_known,
                context={
                    "local_date": date_str,
                    "pool": pool,
                    "tier": tier,
                    "open_home": open_h,
                    "open_draw": open_d,
                    "open_away": open_a,
                },
            )
        )
    return sort_and_validate_games(games)


def fetch_pinnacle(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport not in {"soccer", "basketball", "american_football", "ice_hockey", "baseball", "tennis"}:
        raise ValueError(f"pinnacle does not cover sport {sport!r}")
    url = "https://raw.githubusercontent.com/minmaxxxer/pinnacle-historical-odds/main/data/pinnacle_closing_odds_2024_25.csv"
    text = client.get_text(url)
    return parse_pinnacle_csv(text, sport=sport, seasons=seasons)


# ---------------------------------------------------------------------------
# 8. Challenger Tennis — minmaxxxer/challenger-tennis-odds (MIT, winner-first CSV)
# ---------------------------------------------------------------------------


def parse_challenger_tennis_csv(csv_text: str, seasons: set[int]) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    games: list[dict[str, Any]] = []
    id_counts: dict[str, int] = {}
    for row in reader:
        winner = (row.get("Winner") or "").strip()
        loser = (row.get("Loser") or "").strip()
        tournament = (row.get("Tournament") or "ATP Challenger").strip()
        if not winner or not loser:
            continue

        start_raw = (row.get("StartUTC") or "").strip()
        date_raw = (row.get("Date") or "").strip()
        if start_raw:
            start_utc, time_known = normalize_iso_utc(start_raw)
        elif re.match(r"^\d{2}/\d{2}/\d{4}$", date_raw):
            d_obj = dt.datetime.strptime(date_raw, "%d/%m/%Y")
            start_utc = d_obj.strftime("%Y-%m-%dT00:00:00Z")
            time_known = False
        else:
            continue

        season_str = (row.get("Season") or "").strip()
        season_year = int(season_str) if season_str.isdigit() else int(start_utc[:4])
        if season_year not in seasons:
            continue

        wsets = parse_score(row.get("Wsets"))
        lsets = parse_score(row.get("Lsets"))
        # In winner-first format, Winner won the match (including retirements where sets may be incomplete).
        raw_res: str | None = "home"

        psw = parse_decimal_odds(row.get("PSW"))
        psl = parse_decimal_odds(row.get("PSL"))
        avgw = parse_decimal_odds(row.get("AvgW"))
        avgl = parse_decimal_odds(row.get("AvgL"))
        if psw is not None and psl is not None:
            odds_w, odds_l, odds_kind = psw, psl, "closing"
        elif avgw is not None and avgl is not None:
            odds_w, odds_l, odds_kind = avgw, avgl, "unknown"
        else:
            odds_w, odds_l, odds_kind = None, None, None

        home, away, home_score, away_score, odds_home, odds_away, result = order_tennis_match(
            seed_key=f"{start_utc}|{tournament}",
            player1=winner,
            player2=loser,
            score1=wsets,
            score2=lsets,
            odds1=odds_w,
            odds2=odds_l,
            result12=raw_res,
        )

        base_id = (row.get("MatchID") or "").strip()
        if not base_id:
            base_id = f"{start_utc[:10]}_{_slugify(tournament)}_{_slugify(home)}_{_slugify(away)}"
        seq = id_counts.get(base_id, 0) + 1
        id_counts[base_id] = seq
        event_id = base_id if seq == 1 else f"{base_id}_{seq}"

        games.append(
            make_game(
                sport="tennis",
                league=f"ATP Challenger - {tournament}",
                event_id=event_id,
                start_utc=start_utc,
                home=home,
                away=away,
                neutral=True,
                home_score=home_score,
                away_score=away_score,
                result=result,
                odds_home=odds_home,
                odds_draw=None,
                odds_away=odds_away,
                odds_kind=odds_kind,
                source="challenger_tennis",
                time_known=time_known,
            )
        )
    return sort_and_validate_games(games)


def fetch_challenger_tennis(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    if sport != "tennis":
        raise ValueError(f"challenger_tennis only supports tennis, got {sport!r}")
    url = "https://raw.githubusercontent.com/minmaxxxer/challenger-tennis-odds/main/data/challenger_2025_sample.csv"
    text = client.get_text(url)
    return parse_challenger_tennis_csv(text, seasons)


# ---------------------------------------------------------------------------
# 9. Optional Keyed Odds API (reads key strictly from THE_ODDS_API_KEY env var)
# ---------------------------------------------------------------------------


def parse_the_odds_api_json(
    json_text: str,
    *,
    sport: str,
    fallback_league: str,
    seasons: set[int] | None = None,
) -> list[dict[str, Any]]:
    payload = json.loads(json_text)
    if not isinstance(payload, list):
        raise UnsafeContentError("Expected JSON array from Odds API")
    games: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        event_id = str(item.get("id") or "").strip()
        commence = str(item.get("commence_time") or "").strip()
        home = str(item.get("home_team") or "").strip()
        away = str(item.get("away_team") or "").strip()
        league = str(item.get("sport_title") or fallback_league).strip()
        if not event_id or not commence or not home or not away:
            continue
        start_utc, time_known = normalize_iso_utc(commence)
        if seasons is not None and int(start_utc[:4]) not in seasons:
            continue

        # Aggregate best/first valid h2h decimal price across returned bookmakers.
        odds_home: float | None = None
        odds_draw: float | None = None
        odds_away: float | None = None
        for book in item.get("bookmakers") or []:
            if not isinstance(book, dict):
                continue
            for market in book.get("markets") or []:
                if not isinstance(market, dict) or market.get("key") != "h2h":
                    continue
                h_price: float | None = None
                d_price: float | None = None
                a_price: float | None = None
                for out in market.get("outcomes") or []:
                    if not isinstance(out, dict):
                        continue
                    oname = str(out.get("name") or "").strip()
                    price = parse_decimal_odds(out.get("price"))
                    if oname == home:
                        h_price = price
                    elif oname == away:
                        a_price = price
                    elif oname.lower() == "draw":
                        d_price = price
                if h_price is not None and a_price is not None:
                    odds_home, odds_draw, odds_away = h_price, d_price, a_price
                    break
            if odds_home is not None:
                break

        neutral = sport == "tennis"
        if sport == "tennis":
            home, away, _, _, odds_home, odds_away, _ = order_tennis_match(
                seed_key=f"{start_utc}|{league}",
                player1=home,
                player2=away,
                score1=None,
                score2=None,
                odds1=odds_home,
                odds2=odds_away,
                result12=None,
            )

        games.append(
            make_game(
                sport=sport,
                league=league,
                event_id=event_id,
                start_utc=start_utc,
                home=home,
                away=away,
                neutral=neutral,
                home_score=None,
                away_score=None,
                result=None,
                odds_home=odds_home,
                odds_draw=odds_draw,
                odds_away=odds_away,
                odds_kind="unknown" if odds_home is not None else None,
                source="the_odds_api",
                time_known=time_known,
            )
        )
    return sort_and_validate_games(games)


def fetch_the_odds_api(client: HttpClient, sport: str, seasons: set[int]) -> list[dict[str, Any]]:
    env_var = "THE_ODDS_API_KEY"
    api_key = os.environ.get(env_var, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Optional adapter 'the_odds_api' requires environment variable {env_var} to be set."
        )
    endpoints = _ODDS_API_SPORT_KEYS.get(sport)
    if not endpoints:
        raise ValueError(f"Unsupported sport {sport!r} for the_odds_api")
    games: list[dict[str, Any]] = []
    for sport_key, fallback_league in endpoints:
        query = urllib.parse.urlencode(
            {"apiKey": api_key, "regions": "us,uk,eu", "markets": "h2h", "oddsFormat": "decimal"}
        )
        url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds?{query}"
        text = client.get_text(
            url,
            use_cache=False,
            redact_params=frozenset({"apiKey"}),
        )
        games.extend(parse_the_odds_api_json(text, sport=sport, fallback_league=fallback_league, seasons=seasons))
    return sort_and_validate_games(games)


# ---------------------------------------------------------------------------
# Adapter Registry & Dispatch
# ---------------------------------------------------------------------------


ADAPTERS: dict[str, SourceAdapter] = {
    "nflverse": SourceAdapter(
        name="nflverse",
        sports=("american_football",),
        includes_odds=True,
        licence="CC-BY-4.0",
        licence_url="https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md",
        data_url="https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv",
        description="NFL regular-season and playoff results with American moneylines converted to decimal odds.",
        fetch_fn=fetch_nflverse,
    ),
    "openfootball": SourceAdapter(
        name="openfootball",
        sports=("soccer",),
        includes_odds=False,
        licence="CC0-1.0",
        licence_url="https://raw.githubusercontent.com/openfootball/football.json/master/LICENSE.md",
        data_url="https://github.com/openfootball/football.json",
        description="Public-domain match results from 18 European leagues, some with lower divisions.",
        fetch_fn=fetch_openfootball,
    ),
    "hoopr_nba": SourceAdapter(
        name="hoopr_nba",
        sports=("basketball",),
        includes_odds=False,
        licence="CC-BY-4.0",
        licence_url="https://github.com/sportsdataverse/hoopR-nba-data/blob/main/LICENSE.md",
        data_url="https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/schedules/nba_games_in_data_repo.csv",
        description="Multi-season NBA regular-season and playoff schedule and final scores.",
        fetch_fn=fetch_hoopr_nba,
    ),
    "neil_paine_nhl": SourceAdapter(
        name="neil_paine_nhl",
        sports=("ice_hockey",),
        includes_odds=False,
        licence="MIT",
        licence_url="https://github.com/Neil-Paine-1/NHL-Player-And-Team-Ratings/blob/master/LICENSE.txt",
        data_url="https://raw.githubusercontent.com/Neil-Paine-1/NHL-Player-And-Team-Ratings/master/nhl_elo.csv",
        description="Historical and multi-season NHL game results.",
        fetch_fn=fetch_neil_paine_nhl,
    ),
    "retrosheet": SourceAdapter(
        name="retrosheet",
        sports=("baseball",),
        includes_odds=False,
        licence="Retrosheet Free-Use Attribution Notice",
        licence_url="https://www.retrosheet.org/notice.txt",
        data_url="https://www.retrosheet.org/gamelogs/",
        description="Official Retrosheet MLB regular-season game-log ZIP archives.",
        fetch_fn=fetch_retrosheet,
    ),
    "cricsheet": SourceAdapter(
        name="cricsheet",
        sports=("cricket",),
        includes_odds=False,
        licence="ODC-BY-1.0",
        licence_url="https://cricsheet.org/licensing/",
        data_url="https://cricsheet.org/downloads/",
        description="Cricsheet ball-by-ball JSON match archives for one-day internationals, the IPL and the Big Bash.",
        fetch_fn=fetch_cricsheet,
    ),
    "pinnacle": SourceAdapter(
        name="pinnacle",
        sports=("soccer", "basketball", "american_football", "ice_hockey", "baseball", "tennis"),
        includes_odds=True,
        licence="CC-BY-4.0 (data) / MIT (code)",
        licence_url="https://github.com/minmaxxxer/pinnacle-historical-odds/blob/main/README.md#license",
        data_url="https://raw.githubusercontent.com/minmaxxxer/pinnacle-historical-odds/main/data/pinnacle_closing_odds_2024_25.csv",
        description="2024-25 results paired with Pinnacle opening and closing decimal odds across 38 leagues (including ATP/WTA tennis).",
        fetch_fn=fetch_pinnacle,
    ),
    "challenger_tennis": SourceAdapter(
        name="challenger_tennis",
        sports=("tennis",),
        includes_odds=True,
        licence="MIT",
        licence_url="https://github.com/minmaxxxer/challenger-tennis-odds/blob/main/LICENSE",
        data_url="https://raw.githubusercontent.com/minmaxxxer/challenger-tennis-odds/main/data/challenger_2025_sample.csv",
        description="2025 ATP Challenger singles results and closing decimal odds with outcome-invariant player ordering.",
        fetch_fn=fetch_challenger_tennis,
    ),
    "bigfour": SourceAdapter(
        name="bigfour",
        sports=("basketball", "ice_hockey", "baseball"),
        includes_odds=True,
        licence="CC0-1.0 repository; its notes point to personal, non-commercial terms for the prices",
        licence_url="https://github.com/bigfour/competitiveness/blob/master/LICENSE",
        data_url="https://github.com/bigfour/competitiveness/blob/master/data/bigfour_public.rda",
        description="Regular seasons 2005-2016 with margin-free pre-game market probabilities.",
        fetch_fn=archives.fetch_bigfour,
    ),
    "beat_the_bookie": SourceAdapter(
        name="beat_the_bookie",
        sports=("soccer",),
        includes_odds=True,
        licence="CC-BY-SA-4.0 (declared by the authors; collected from odds portals)",
        licence_url="https://www.kaggle.com/datasets/austro/beat-the-bookie-worldwide-football-dataset",
        data_url="https://www.kaggle.com/datasets/austro/beat-the-bookie-worldwide-football-dataset",
        description="League matches 2005-2015 with average and best closing prices across bookmakers.",
        fetch_fn=archives.fetch_beat_the_bookie,
    ),
    "valuebetennis": SourceAdapter(
        name="valuebetennis",
        sports=("tennis",),
        includes_odds=True,
        licence="CC-BY-4.0",
        licence_url="https://www.valuebetennis.com/donnees.htm",
        data_url="https://www.valuebetennis.com/donnees.htm",
        description="ATP, WTA, Challenger and ITF singles since 2021 with Pinnacle opening and closing prices.",
        fetch_fn=archives.fetch_valuebetennis,
    ),
    "bet_better": SourceAdapter(
        name="bet_better",
        sports=("basketball",),
        includes_odds=True,
        licence="CC-BY-4.0 (declared; built from The Odds API)",
        licence_url="https://huggingface.co/datasets/edushinka/closing-odds-vs-results-14-leagues",
        data_url="https://huggingface.co/datasets/edushinka/closing-odds-vs-results-14-leagues",
        description="NBA since 2021 with margin-free probabilities taken shortly before the start.",
        fetch_fn=archives.fetch_bet_better,
    ),
    "betfair_cricket": SourceAdapter(
        name="betfair_cricket",
        sports=("cricket",),
        includes_odds=True,
        licence="Published for modelling with a disclaimer, no explicit licence",
        licence_url="https://betfair-datascientists.github.io/data/dataListing/",
        data_url="https://betfair-datascientists.github.io/data/dataListing/",
        description="Big Bash matches since 2020 with exchange prices at the first ball, before commission.",
        fetch_fn=archives.fetch_betfair_cricket,
    ),
    "the_odds_api": SourceAdapter(
        name="the_odds_api",
        sports=("soccer", "basketball", "american_football", "ice_hockey", "baseball", "tennis", "cricket"),
        includes_odds=True,
        licence="The Odds API Terms (optional BYO env key)",
        licence_url="https://the-odds-api.com/terms/",
        data_url="https://api.the-odds-api.com/v4/sports/",
        description="Optional live/upcoming decimal h2h odds using user-supplied THE_ODDS_API_KEY env var.",
        fetch_fn=fetch_the_odds_api,
        requires_env_key="THE_ODDS_API_KEY",
    ),
}

DEFAULT_SOURCE_BY_SPORT: dict[str, str] = {
    "american_football": "nflverse",
    "soccer": "openfootball",
    "basketball": "hoopr_nba",
    "ice_hockey": "neil_paine_nhl",
    "baseball": "retrosheet",
    "tennis": "pinnacle",
    "cricket": "cricsheet",
}


def fetch_games(
    client: HttpClient,
    *,
    sport: str,
    seasons: set[int],
    source: str | None = None,
) -> list[dict[str, Any]]:
    canonical_sport = normalize_sport(sport)
    adapter_name = source if source is not None else DEFAULT_SOURCE_BY_SPORT[canonical_sport]
    if adapter_name not in ADAPTERS:
        known = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown source adapter {adapter_name!r}; available: {known}")
    adapter = ADAPTERS[adapter_name]
    if canonical_sport not in adapter.sports:
        raise ValueError(
            f"Adapter {adapter.name!r} supports {', '.join(adapter.sports)}, not {canonical_sport!r}"
        )
    return adapter.fetch_fn(client, canonical_sport, seasons)
