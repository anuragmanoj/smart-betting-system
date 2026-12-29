"""Join a priced season to older results so ratings can start warmed up.

Sources spell team names differently and franchises move. This module gives
every franchise one name across its whole history and copies pre-game facts,
such as the stage and the starting pitcher, onto the priced rows.
"""
from __future__ import annotations

import collections
import datetime as dt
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
    "ANA": "Los Angeles Angels", "MON": "Washington Nationals", "ARI": "Arizona Diamondbacks", "ATH": "Athletics",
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

# The price archives use these names for the same franchises.
MLB_NAMES |= {
    "Cleveland Indians": "Cleveland Guardians",
    "Oakland Athletics": "Athletics",
    "St Louis Cardinals": "St.Louis Cardinals",
}

# sport: (results source, names, first season to load)
RESULTS = {
    "basketball": ("hoopr_nba", NBA_NAMES, 2003),
    "ice_hockey": ("neil_paine_nhl", NHL_NAMES, 2006),
    "baseball": ("retrosheet", MLB_NAMES, 2004),
}


def rename(games: Iterable[dict[str, Any]], names: dict[str, str]) -> list[dict[str, Any]]:
    """Give each franchise its current name."""
    renamed = []
    for game in games:
        # Some rows carry a line break inside the name.
        home, away = (" ".join(game[side].split()) for side in ("home", "away"))
        renamed.append({**game, "home": names.get(home, home), "away": names.get(away, away)})
    return renamed


def join(
    priced: list[dict[str, Any]], results: list[dict[str, Any]], *, by: str = "score"
) -> tuple[list[dict[str, Any]], int]:
    """Combine priced rows with a results source that covers the same games.

    A game is the same one when both teams of a league have the same scores and winner on
    the same date. The only meeting of a date also counts when just the scores differ. If
    the winners differ, or it is unclear which game a price belongs to, the priced row
    goes, so that no game counts twice. With by="winner" the scores don't matter, and the
    dates may be a day apart, because cricket sources use different time zones. The outcome
    only identifies the game: the facts copied onto the priced row (start time, stage,
    venue, named starters) were all known before it started. Results without a price are
    kept, so ratings still see every game.

    Returns the combined rows and how many priced rows found their partner.
    """
    days_apart = 0 if by == "score" else 1

    def winner(game: dict[str, Any]) -> str | None:
        return game[game["result"]] if game["result"] in ("home", "away") else game["result"]

    def key(game: dict[str, Any]) -> tuple[str, str | None, frozenset[tuple[str, Any]]]:
        sides = ((game[s], game[f"{s}_score"] if by == "score" else None) for s in ("home", "away"))
        return game["league"], winner(game), frozenset(sides)

    def day(game: dict[str, Any]) -> int:
        return dt.date.fromisoformat(game["local_date"]).toordinal()

    def row_id(game: dict[str, Any]) -> tuple[str, str]:
        return game["event_id"], game["source"]

    def order(game: dict[str, Any]) -> tuple[str, tuple[str, str]]:
        return game["start_utc"], row_id(game)

    priced = sorted(priced, key=order)
    unused = collections.defaultdict(list)
    for game in sorted(results, key=order):
        unused[key(game)].append(game)
    last_regular = max((g["local_date"] for g in results if g.get("stage") == "regular"), default="")

    def meeting(game: dict[str, Any]) -> tuple[str, int, frozenset[str]]:
        return game["league"], day(game), frozenset((game["home"], game["away"]))

    partners: dict[tuple[str, str], dict[str, Any]] = {}
    for apart in range(days_apart + 1):
        for game in priced:
            other = next((g for g in unused[key(game)] if abs(day(g) - day(game)) == apart), None)
            if other and row_id(game) not in partners:
                partners[row_id(game)] = other
                unused[key(game)].remove(other)
    alone = collections.defaultdict(list)
    for game in priced:
        if row_id(game) not in partners:
            alone[meeting(game)].append(game)

    # Two sources can disagree on a score. If each has one meeting left for that date, it
    # is still one game. If the winners differ or there are more, the price can't be trusted.
    rejected = set()
    left = collections.defaultdict(list)
    for game in (g for games in unused.values() for g in games):
        left[meeting(game)].append(game)
    for apart in range(days_apart + 1):
        for (league, date, teams), games in alone.items():
            others = [g for near in {date - apart, date + apart} for g in left[league, near, teams]]
            if not games or not others:
                continue
            if len(games) == len(others) == 1 and winner(games[0]) == winner(others[0]):
                partners[row_id(games[0])] = others[0]
                unused[key(others[0])].remove(others[0])
            else:
                rejected.update(map(row_id, games))
            for other in others[: len(games)]:
                left[meeting(other)].remove(other)
            games.clear()

    combined = []
    for game in priced:
        if row_id(game) in rejected:
            continue
        row = dict(game)
        other = partners.get(row_id(game))
        if other:
            swapped = other["home"] != row["home"]
            # Sources only disagree on the home side when neither team is at home.
            # The cricket results do not say who is at home, so there it means nothing.
            row["neutral"] = other["neutral"] or (swapped and game["sport"] != "cricket")
            for name in ("stage", "venue"):
                if name in other:
                    row[name] = other[name]
            for side, source in (("home", "away" if swapped else "home"), ("away", "home" if swapped else "away")):
                for name in ("score", "lead"):
                    if other.get(f"{source}_{name}") is not None:
                        row[f"{side}_{name}"] = other[f"{source}_{name}"]
            if row.get("time_known") is False and other.get("time_known") is not False:
                row["start_utc"] = other["start_utc"]
                del row["time_known"]
        elif last_regular and game["local_date"] > last_regular:
            row["stage"] = "playoff"
        combined.append(row)
    combined += [game for games in unused.values() for game in games]
    return sort_and_validate_games(combined), len(partners)


def load_history(client: HttpClient, sport: str, last_season: int) -> list[dict[str, Any]]:
    """Older results for one sport, up to and including `last_season`."""
    source, names, first = RESULTS[sport]
    games = fetch_games(client, sport=sport, seasons=set(range(first, last_season + 1)), source=source)
    return sort_and_validate_games(rename(games, names))


def link_names(
    priced: list[dict[str, Any]], results: list[dict[str, Any]]
) -> dict[tuple[str, str], str]:
    """Map (pool, results name) to the priced name of the same team.

    Two sources that cover the same season agree on league, date and score. A
    pair of names is linked when it meets in at least five such matches, far more
    often than any other pair, and in both directions.
    """
    index = collections.defaultdict(list)
    for game in priced:
        index[(game["league"], game["local_date"], game["home_score"], game["away_score"])].append(game)
    forward: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    backward: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for game in results:
        if game["result"] is None or "pool" not in game:
            continue
        key = (game["league"], game["local_date"], game["home_score"], game["away_score"])
        for other in index[key]:
            for side in ("home", "away"):
                forward[(game["pool"], game[side])][other[side]] += 1
                backward[(game["pool"], other[side])][game[side]] += 1

    def clear_winner(votes: collections.Counter[str]) -> str | None:
        (name, count), *rest = votes.most_common(2)
        return name if count >= 5 and (not rest or count >= 2 * rest[0][1]) else None

    links = {}
    for (pool, name), votes in forward.items():
        best = clear_winner(votes)
        if best is not None and clear_winner(backward[(pool, best)]) == name:
            links[(pool, name)] = best
    return links
