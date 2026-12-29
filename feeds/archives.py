"""Archives with market prices over many seasons, for testing models over time.

Two kinds of price appear here. Real prices can be bet on in a simulation. "Fair"
prices come from sources that publish only a margin-free probability: they are
good for scoring forecasts, and the engine never bets on them.

The publishers offer these files for reuse, but for some of them the original
rights to the prices are not proven. Keep the data private and do not republish it.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import gzip
import io
import re
from typing import Any, Iterable, Iterator
from zoneinfo import ZoneInfo

from .http_client import HttpClient, ResponseTooLargeError, UnsafeContentError
from .rda import read_tables
from .schema import (
    american_to_decimal, drop_repeats, make_game, order_tennis_match, parse_decimal_odds, parse_score,
    sort_and_validate_games,
)

Game = dict[str, Any]


def _unpack(archive: bytes, limit: int = 256 * 1024 * 1024) -> io.StringIO:
    """Unpack a gzip file, but never more than `limit` bytes of it."""
    with gzip.open(io.BytesIO(archive)) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ResponseTooLargeError(f"Archive unpacks to more than {limit} bytes")
    return io.StringIO(data.decode("utf-8"))


def _numbered(ids: collections.Counter[str], base: str) -> str:
    """Give repeated fixtures on one date their own id."""
    ids[base] += 1
    return base if ids[base] == 1 else f"{base}_{ids[base]}"


def _winner(home_score: float, away_score: float) -> str:
    return "home" if home_score > away_score else "away" if home_score < away_score else "draw"


def _fair_odds(home_probability: float) -> tuple[float, float]:
    if not 0 < home_probability < 1:
        raise UnsafeContentError(f"Probability out of range: {home_probability}")
    return round(1 / home_probability, 8), round(1 / (1 - home_probability), 8)


# ---------------------------------------------------------------------------
# NBA, NHL and MLB 2005-2016: Lopez, Matthews and Baumer (2018)
# ---------------------------------------------------------------------------

_BIG_FOUR = {"basketball": ("nba", "NBA"), "ice_hockey": ("nhl", "NHL"), "baseball": ("mlb", "MLB")}


def parse_bigfour(table: dict[str, list[Any]], sport: str, seasons: set[int]) -> list[Game]:
    code, league = _BIG_FOUR[sport]
    ids: collections.Counter[str] = collections.Counter()
    games = []
    columns = ("sport", "gameDate", "home_team", "visitor_team", "home_score", "visitor_score", "p_home")
    for name, when, home, away, home_score, away_score, chance in zip(
        *(table[c] for c in columns), strict=True
    ):
        # The clock time has no time zone, so only the local date is used.
        day = dt.datetime.fromtimestamp(when, dt.UTC).date() if name == code else None
        if day is None or home_score is None or away_score is None:
            continue
        season = day.year + (sport != "baseball" and day.month > 7)
        if season not in seasons:
            continue
        odds_home, odds_away = _fair_odds(chance)
        games.append(
            make_game(
                sport=sport,
                league=league,
                event_id=_numbered(ids, f"{day}_{home}_{away}"),
                start_utc=f"{day}T00:00:00Z",
                home=home,
                away=away,
                neutral=False,
                home_score=int(home_score),
                away_score=int(away_score),
                result=_winner(home_score, away_score),
                odds_home=odds_home,
                odds_away=odds_away,
                odds_kind="fair",
                source="bigfour",
                time_known=False,
                context={"local_date": str(day)},
            )
        )
    return sort_and_validate_games(games)


def fetch_bigfour(client: HttpClient, sport: str, seasons: set[int]) -> list[Game]:
    archive = client.get_bytes(
        "https://raw.githubusercontent.com/bigfour/competitiveness/master/data/bigfour_public.rda"
    )
    return parse_bigfour(read_tables(archive)["bigfour_public"], sport, seasons)


# ---------------------------------------------------------------------------
# Soccer 2005-2015: Kaunitz, Zhong and Kreiner (2017), "Beating the bookies"
# ---------------------------------------------------------------------------

# Label in the file: stable name, country, tier. The list was fixed before any
# model was scored: the leagues in the 2024-25 price file that are also here,
# plus the largest lower divisions and the main leagues of the Americas.
SOCCER_LEAGUES: dict[str, tuple[str, str, int]] = {
    "England: Premier League": ("Premier League", "England", 1),
    "England: Championship": ("EFL Championship", "England", 2),
    "England: League One": ("EFL League One", "England", 3),
    "England: League Two": ("EFL League Two", "England", 4),
    "Spain: Primera Division": ("LaLiga", "Spain", 1),
    "Spain: Segunda Division": ("LaLiga 2", "Spain", 2),
    "Germany: Bundesliga": ("Bundesliga", "Germany", 1),
    "Germany: 2. Bundesliga": ("2. Bundesliga", "Germany", 2),
    "Italy: Serie A": ("Serie A", "Italy", 1),
    "Italy: Serie B": ("Serie B", "Italy", 2),
    "France: Ligue 1": ("Ligue 1", "France", 1),
    "France: Ligue 2": ("Ligue 2", "France", 2),
    "Netherlands: Eredivisie": ("Eredivisie", "Netherlands", 1),
    "Netherlands: Eerste Divisie": ("Eerste Divisie", "Netherlands", 2),
    "Portugal: Primeira Liga": ("Primeira Liga (Liga Portugal)", "Portugal", 1),
    "Belgium: Jupiler League": ("Belgian Pro League (Jupiler)", "Belgium", 1),
    "Scotland: Premier League": ("Scottish Premiership", "Scotland", 1),
    "Scotland: Premiership": ("Scottish Premiership", "Scotland", 1),
    "Turkey: Super Lig": ("Turkish Super Lig", "Turkey", 1),
    "Greece: Super League": ("Greek Super League", "Greece", 1),
    "USA: MLS": ("MLS", "USA", 1),
    "Mexico: Primera Division": ("Liga MX", "Mexico", 1),
    "Argentina: Primera Division": ("Argentine Primera Division", "Argentina", 1),
}


def parse_beat_the_bookie(lines: Iterable[str], seasons: set[int]) -> list[Game]:
    games = []
    for row in csv.DictReader(lines):
        league = SOCCER_LEAGUES.get(row["league"])
        if league is None or int(row["match_date"][:4]) not in seasons:
            continue
        home_score, away_score = parse_score(row["home_score"]), parse_score(row["away_score"])
        if home_score is None or away_score is None:
            continue
        average = [parse_decimal_odds(row[f"avg_odds_{o}"]) for o in ("home_win", "draw", "away_win")]
        best = [parse_decimal_odds(row[f"max_odds_{o}"]) for o in ("home_win", "draw", "away_win")]
        # A few rows hold broken quotes. Keep the result but not the prices.
        priced = None not in average and 1 <= sum(1 / o for o in average) <= 1.25
        if not priced:
            average = best = [None] * 3
        name, country, tier = league
        games.append(
            make_game(
                sport="soccer",
                league=name,
                event_id=row["match_id"],
                start_utc=f"{row['match_date']}T00:00:00Z",
                home=row["home_team"].strip(),
                away=row["away_team"].strip(),
                neutral=False,
                home_score=home_score,
                away_score=away_score,
                result=_winner(home_score, away_score),
                odds_home=average[0],
                odds_draw=average[1],
                odds_away=average[2],
                odds_kind="closing" if priced else None,
                source="beat_the_bookie",
                time_known=False,
                context={
                    "local_date": row["match_date"],
                    "pool": country,
                    "tier": tier,
                    **dict(zip(("best_home", "best_draw", "best_away"), best)),
                },
            )
        )
    return sort_and_validate_games(drop_repeats(games))


def fetch_beat_the_bookie(client: HttpClient, sport: str, seasons: set[int]) -> list[Game]:
    archive = client.get_bytes(
        "https://www.kaggle.com/api/v1/datasets/download/"
        "austro/beat-the-bookie-worldwide-football-dataset/closing_odds.csv.gz"
    )
    return parse_beat_the_bookie(_unpack(archive), seasons)


# ---------------------------------------------------------------------------
# Tennis since 2021: Valuebetennis, with Pinnacle opening and closing prices
# ---------------------------------------------------------------------------

_TENNIS_LEVELS = {
    "Grand Chelem": "grand_slam",
    "Masters": "masters",
    "Main tour": "tour",
    "Coupe Davis / BJK Cup": "team",
    "Challenger": "challenger",
    "ITF": "itf",
}
_SURFACES = {
    "dur": "hard",
    "dur intérieur": "indoor hard",
    "terre battue": "clay",
    "gazon": "grass",
    "moquette intérieur": "indoor carpet",
}
_SET = re.compile(r"(\d+)-(\d+)")


def _finished_set(won: int, lost: int) -> bool:
    high, low = max(won, lost), min(won, lost)
    return (high == 6 and low <= 4) or (high == 7 and low in (5, 6)) or (high > 7 and high - low == 2)


def parse_valuebetennis(lines: Iterable[str], *, keep_suspect_prices: bool = False) -> list[Game]:
    """One row per match, with both players in an order that says nothing about the winner.

    A walkover, a retirement before one full set or an unknown winner voids the match:
    it keeps no result. A closing price is dropped when the start time is unknown, or when the
    price moved more than 20 points from the opening, because a few of those were
    recorded after play had begun. The rule never looks at who won.
    """
    games, tournaments = [], {}
    for row in csv.DictReader(lines, delimiter=";"):
        level = _TENNIS_LEVELS.get(row["categorie"])
        first, second = row["joueur1"].strip(), row["joueur2"].strip()
        if level is None or not first or not second or first == second:
            continue
        day, clock = row["date"][:10], row["date"][11:]
        time_known = clock not in ("", "00:00:00")
        # Exactly one of the two players must be the winner.
        winner_id = row["vainqueur_id"].strip()
        winner = [winner_id == row[f"joueur{n}_id"].strip() != "" for n in (1, 2)]
        first_won = winner[0]
        # The score is written from the winner's side.
        sets = [(int(a), int(b)) for a, b in _SET.findall(row["score"])]
        done = [s for s in sets if _finished_set(*s)]
        games_won = [sum(a for a, _ in sets), sum(b for _, b in sets)]
        sets_won = [sum(a > b for a, b in done), sum(a < b for a, b in done)]
        if not first_won:
            games_won.reverse()
            sets_won.reverse()
        prices = {
            k: parse_decimal_odds(row[f"cote{n}_{when}"])
            for k, n, when in (
                ("open1", 1, "ouverture"), ("open2", 2, "ouverture"),
                ("close1", 1, "cloture"), ("close2", 2, "cloture"),
            )
        }
        if None in (prices["open1"], prices["open2"]):
            prices["open1"] = prices["open2"] = None
        if None in (prices["close1"], prices["close2"]):
            prices["close1"] = prices["close2"] = None
        elif not keep_suspect_prices:
            moved = 0.0
            if prices["open1"] is not None:
                opening = prices["open2"] / (prices["open1"] + prices["open2"])
                moved = abs(prices["close2"] / (prices["close1"] + prices["close2"]) - opening)
            if not time_known or moved > 0.20:
                prices["close1"] = prices["close2"] = None

        home, away, home_sets, away_sets, odds_home, odds_away, result = order_tennis_match(
            seed_key=f"{day}|{row['tournoi_id']}",
            player1=first,
            player2=second,
            score1=sets_won[0],
            score2=sets_won[1],
            odds1=prices["close1"],
            odds2=prices["close2"],
            result12=None if not done or sum(winner) != 1 else "home" if first_won else "away",
        )
        flipped = home != first
        if result is None:
            home_sets = away_sets = None
        tour = row["genre"].upper()
        tournaments[row["match_id"]] = row["tournoi_id"]
        games.append(
            make_game(
                sport="tennis",
                league=f"{tour} Tour (singles)",
                event_id=row["match_id"],
                start_utc=f"{day}T{clock if time_known else '00:00:00'}Z",
                home=home,
                away=away,
                neutral=True,
                home_score=home_sets,
                away_score=away_sets,
                result=result,
                odds_home=odds_home,
                odds_away=odds_away,
                odds_kind="closing" if odds_home is not None else None,
                source="valuebetennis",
                time_known=time_known,
                context={
                    "local_date": day,
                    "level": level,
                    "surface": _SURFACES.get(row["surface"]),
                    "open_home": prices["open2" if flipped else "open1"],
                    "open_away": prices["open1" if flipped else "open2"],
                    "home_games": games_won[flipped] if result else None,
                    "away_games": games_won[not flipped] if result else None,
                },
            )
        )
    return sort_and_validate_games(drop_repeats(games, tournaments))


def fetch_valuebetennis(client: HttpClient, sport: str, seasons: set[int]) -> list[Game]:
    games = []
    for year in sorted(seasons):
        url = f"https://www.valuebetennis.com/datasets/valuebetennis-matchs-{year}.csv"
        games += parse_valuebetennis(io.StringIO(client.get_text(url)))
    return sort_and_validate_games(games)


# ---------------------------------------------------------------------------
# NBA since 2021: Bet Better, prices averaged about 30 minutes before the start
# ---------------------------------------------------------------------------


def parse_bet_better(lines: Iterable[str], seasons: set[int]) -> list[Game]:
    ids: collections.Counter[str] = collections.Counter()
    games = []
    for row in csv.DictReader(lines):
        # The column is named date_utc but holds the local calendar date.
        day = dt.date.fromisoformat(row["date_utc"])
        if day.year + (day.month > 7) not in seasons:
            continue
        home, away = row["home_team"].strip(), row["away_team"].strip()
        odds_home, odds_away = _fair_odds(float(row["home_no_vig_close_prob"]))
        games.append(
            make_game(
                sport="basketball",
                league="NBA",
                event_id=_numbered(ids, f"{day}_{home}_{away}"),
                start_utc=f"{day}T00:00:00Z",
                home=home,
                away=away,
                neutral=False,
                home_score=parse_score(row["home_score"]),
                away_score=parse_score(row["away_score"]),
                result="home" if row["home_won"] == "1" else "away",
                odds_home=odds_home,
                odds_away=odds_away,
                odds_kind="fair",
                source="bet_better",
                time_known=False,
                context={"local_date": str(day)},
            )
        )
    return sort_and_validate_games(games)


def fetch_bet_better(client: HttpClient, sport: str, seasons: set[int]) -> list[Game]:
    text = client.get_text(
        "https://huggingface.co/datasets/edushinka/closing-odds-vs-results-14-leagues/"
        "resolve/main/nba_2021_2026_closing_prices_vs_results.csv"
    )
    return parse_bet_better(io.StringIO(text), seasons)


# ---------------------------------------------------------------------------
# Big Bash cricket since 2020: Betfair Australia, exchange prices at the first ball
# ---------------------------------------------------------------------------

_BIG_BASH = {
    **{f"BBL{n}": "BBL" for n in range(10, 17)},
    **{f"WBBL{n:02d}": "BBL women" for n in range(6, 13)},
}


def parse_betfair_cricket(lines: Iterable[str], league: str) -> list[Game]:
    events: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for row in csv.DictReader(lines):
        events[row["EVENT_ID"]].append(row)
    games = []
    for event_id, runners in events.items():
        prices = [parse_decimal_odds(r["BEST_BACK_FIRST_BALL"]) for r in runners]
        winners = [r["IS_WINNER"] == "1" for r in runners]
        if len(runners) != 2 or winners.count(True) != 1:
            continue
        names = [re.sub(r" (WBBL|W)$", "", r["RUNNER_NAME"].strip()) for r in runners]
        # Back prices at the first ball. Outside this band the quote is broken.
        if None in prices or not 0.95 <= sum(1 / p for p in prices) <= 1.15:
            prices = [None, None]
        home = 0 if names[0] in runners[0]["HOME_TEAM"] else 1
        day = runners[0]["EVENT_DATE"][:10]
        games.append(
            make_game(
                sport="cricket",
                league=league,
                event_id=event_id,
                start_utc=f"{day}T00:00:00Z",
                home=names[home],
                away=names[1 - home],
                neutral=False,
                home_score=None,
                away_score=None,
                result="home" if winners[home] else "away",
                odds_home=prices[home],
                odds_away=prices[1 - home],
                odds_kind=None if prices[0] is None else "closing",
                source="betfair_cricket",
                time_known=False,
                context={"local_date": day},
            )
        )
    return games


def _betfair_files() -> Iterator[tuple[str, str]]:
    for season, league in _BIG_BASH.items():
        yield f"https://betfair-datascientists.github.io/data/assets/{season}_Match_Odds.csv", league


def fetch_betfair_cricket(client: HttpClient, sport: str, seasons: set[int]) -> list[Game]:
    games = []
    for url, league in _betfair_files():
        games += parse_betfair_cricket(io.StringIO(client.get_text(url)), league)
    return sort_and_validate_games([g for g in games if int(g["local_date"][:4]) in seasons])


# ---------------------------------------------------------------------------
# College football since 2001: sportsdataverse/cfbfastR-data
# ---------------------------------------------------------------------------

_CFB_ZONE = ZoneInfo("America/New_York")
_CFB = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/"
# One bookmaker per game, never the best of several, so a simulated bet uses a price
# that one bookmaker showed. Only the first one has opening prices.
_CFB_BOOKS = ("5Dimes & sportbet", "Bovada")


def _whole(raw: str | None) -> str:
    """The lines file writes ids and seasons as 401762521.0."""
    return (raw or "").strip().removesuffix(".0")


def _two_way(away: float | None, home: float | None) -> tuple[float, float] | None:
    """A pair of prices with a believable margin. Without one, a price is wrong."""
    if away is None or home is None or not 1 < 1 / away + 1 / home < 1.12:
        return None
    return away, home


def parse_cfb_lines(lines: Iterable[str]) -> dict[str, dict[str, tuple[float, float]]]:
    """Moneylines of each game as {game id: {"open" or "close": (away, home)}}.

    A row names its team only by an abbreviation, and the order of the two rows means
    nothing. An abbreviation belongs to the team that is in nearly all of its games.
    """
    quotes: dict[tuple[str, str], dict[str, set[tuple[Any, Any]]]] = {}
    sides: dict[str, tuple[str, str]] = {}
    for row in csv.DictReader(lines):
        if row["market_type"] != "money_line" or row["book"] not in _CFB_BOOKS:
            continue
        game = _whole(row["game_id"])
        sides[game] = _whole(row["away_team_id"]), _whole(row["home_team_id"])
        prices = american_to_decimal(row["opening_odds"]), american_to_decimal(row["odds"])
        quotes.setdefault((game, row["book"]), {}).setdefault(row["abbr"], set()).add(prices)

    seen: dict[str, set[str]] = collections.defaultdict(set)
    for (game, _), teams in quotes.items():
        for name in teams:
            seen[name].add(game)
    owner = {}
    for name, games in seen.items():
        team, count = collections.Counter(t for g in games for t in sides[g]).most_common(1)[0]
        if len(games) >= 3 and count >= 0.9 * len(games):
            owner[name] = team

    found: dict[str, dict[str, tuple[float, float]]] = {}
    for book in _CFB_BOOKS:
        for (game, name), teams in quotes.items():
            # Two different quotes for one side leave it unclear which one was offered.
            if name != book or game in found or len(teams) != 2 or any(len(p) != 1 for p in teams.values()):
                continue
            away, home = sides[game]
            place = {t: {away: 0, home: 1}.get(owner.get(t, "")) for t in teams}
            known = {t: p for t, p in place.items() if p is not None}
            # One known team settles which side the other one is.
            if len(known) == 1 and all(owner.get(t) is None for t in teams if t not in known):
                (one, where), = known.items()
                known |= {t: 1 - where for t in teams if t != one}
            if sorted(known.values()) != [0, 1]:
                continue
            (first,), (second,) = (teams[t] for t in sorted(known, key=known.__getitem__))
            pairs = {"open": _two_way(first[0], second[0]), "close": _two_way(first[1], second[1])}
            if quoted := {k: v for k, v in pairs.items() if v}:
                found[game] = quoted
    return found


def parse_cfb_schedule(
    lines: Iterable[str], prices: dict[str, dict[str, tuple[float, float]]]
) -> list[Game]:
    games = []
    for row in csv.DictReader(lines):
        home_score, away_score = parse_score(row["home_points"]), parse_score(row["away_points"])
        home, away = row["home_team"].strip(), row["away_team"].strip()
        game_id = _whole(row["game_id"])
        if home_score is None or away_score is None or home == away or not game_id:
            continue
        start = dt.datetime.fromisoformat(row["start_date"].strip().replace("Z", "+00:00"))
        quoted = prices.get(game_id, {})
        away_odds, home_odds = quoted.get("close", (None, None))
        open_away, open_home = quoted.get("open", (None, None))
        day = start.astimezone(_CFB_ZONE).date().isoformat()
        # An undecided kick-off time is written as midnight, so only the date counts.
        timed = row["start_time_tbd"].strip().upper() != "TRUE"
        games.append(
            make_game(
                sport="american_football",
                league="NCAAF",
                event_id=game_id,
                start_utc=start.strftime("%Y-%m-%dT%H:%M:%SZ") if timed else f"{day}T00:00:00Z",
                home=home,
                away=away,
                neutral=row["neutral_site"].strip().upper() == "TRUE",
                home_score=home_score,
                away_score=away_score,
                result=_winner(home_score, away_score),
                odds_home=home_odds,
                odds_away=away_odds,
                odds_kind="closing" if home_odds else None,
                source="cfbfastr",
                time_known=timed,
                context={
                    "local_date": day,
                    "level": "college",
                    "pool": "college",
                    "stage": "regular" if row["season_type"].strip() == "regular" else "playoff",
                    "open_home": open_home,
                    "open_away": open_away,
                },
            )
        )
    return games


def fetch_cfbfastr(client: HttpClient, sport: str, seasons: set[int]) -> list[Game]:
    packed = client.get_bytes(_CFB + "betting/csv/cfb_line_odds.csv.gz")
    prices = parse_cfb_lines(_unpack(packed))
    games: list[Game] = []
    for season in sorted(s for s in seasons if s >= 2001):
        text = client.get_text(f"{_CFB}schedules/csv/cfb_schedules_{season}.csv")
        games += parse_cfb_schedule(io.StringIO(text), prices)
    return sort_and_validate_games(games)
