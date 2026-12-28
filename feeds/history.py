"""Join a priced season to older results so ratings can start warmed up.

Sources spell team names differently and franchises move. This module gives
every franchise one name across its whole history and copies pre-game facts,
such as the stage and the starting pitcher, onto the priced rows.
"""
from __future__ import annotations

import collections
from typing import Any, Iterable

from .http_client import HttpClient
from .schema import sort_and_validate_games
from .sources import fetch_games

NFL_NAMES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

NBA_NAMES = {
    "LA Clippers": "Los Angeles Clippers",
    "Charlotte Bobcats": "Charlotte Hornets",
    "NO/Oklahoma City Hornets": "New Orleans Pelicans",
    "New Orleans Hornets": "New Orleans Pelicans",
    "New Jersey Nets": "Brooklyn Nets",
    "Seattle SuperSonics": "Oklahoma City Thunder",
}

NHL_NAMES = {
    "Mighty Ducks of Anaheim": "Anaheim Ducks",
    "Atlanta Thrashers": "Winnipeg Jets",
    "Phoenix Coyotes": "Utah Mammoth",
    "Arizona Coyotes": "Utah Mammoth",
    "Utah Hockey Club": "Utah Mammoth",
}

MLB_NAMES = {
    "ANA": "Los Angeles Angels", "ARI": "Arizona Diamondbacks", "ATH": "Athletics",
    "ATL": "Atlanta Braves", "BAL": "Baltimore Orioles", "BOS": "Boston Red Sox",
    "CHA": "Chicago White Sox", "CHN": "Chicago Cubs", "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Guardians", "COL": "Colorado Rockies", "DET": "Detroit Tigers",
    "FLO": "Miami Marlins", "HOU": "Houston Astros", "KCA": "Kansas City Royals",
    "LAN": "Los Angeles Dodgers", "MIA": "Miami Marlins", "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins", "NYA": "New York Yankees", "NYN": "New York Mets",
    "OAK": "Athletics", "PHI": "Philadelphia Phillies", "PIT": "Pittsburgh Pirates",
    "SDN": "San Diego Padres", "SEA": "Seattle Mariners", "SFN": "San Francisco Giants",
    "SLN": "St.Louis Cardinals", "TBA": "Tampa Bay Rays", "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays", "WAS": "Washington Nationals",
}

# sport: (results source, names, first season to load)
RESULTS = {
    "basketball": ("hoopr_nba", NBA_NAMES, 2003),
    "ice_hockey": ("neil_paine_nhl", NHL_NAMES, 2006),
    "baseball": ("retrosheet", MLB_NAMES, 2010),
}


def rename(games: Iterable[dict[str, Any]], names: dict[str, str]) -> list[dict[str, Any]]:
    """Give each franchise its current name."""
    renamed = []
    for game in games:
        # Some rows carry a line break inside the name.
        home, away = (" ".join(game[side].split()) for side in ("home", "away"))
        renamed.append({**game, "home": names.get(home, home), "away": names.get(away, away)})
    return renamed


def add_context(
    priced: list[dict[str, Any]], results: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    """Copy stage, neutral site and named starters from results onto priced rows.

    Rows match on local date and both teams. Two games on one date are paired in
    playing order, and only when both sources list the same number of games.
    Scores must agree, so a wrong pairing is dropped instead of kept. Returns the
    rows and how many were matched.
    """

    def by_fixture(games: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
        fixtures = collections.defaultdict(list)
        for game in sorted(games, key=lambda g: (g["start_utc"], g["event_id"])):
            fixtures[(game["local_date"], game["home"], game["away"])].append(game)
        return fixtures

    known = by_fixture(results)
    last_regular = max(
        (g["local_date"] for g in results if g.get("stage") == "regular"), default=""
    )
    merged, matched = [], 0
    for key, rows in by_fixture(priced).items():
        others = known.get(key, [])
        pairs = zip(rows, others) if len(rows) == len(others) else ((row, None) for row in rows)
        for row, other in pairs:
            row = dict(row)
            if other is not None and all(
                row[side] == other[side] for side in ("home_score", "away_score")
            ):
                matched += 1
                row["neutral"] = other["neutral"]
                for name in ("stage", "home_lead", "away_lead"):
                    if name in other:
                        row[name] = other[name]
            elif last_regular and row["local_date"] > last_regular:
                row["stage"] = "playoff"
            merged.append(row)
    return sort_and_validate_games(merged), matched


def load_history(client: HttpClient, sport: str, last_season: int) -> list[dict[str, Any]]:
    """Older results for one sport, up to and including `last_season`."""
    source, names, first = RESULTS[sport]
    games = fetch_games(client, sport=sport, seasons=set(range(first, last_season + 1)), source=source)
    return sort_and_validate_games(rename(games, names))
