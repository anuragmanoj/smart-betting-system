"""Build the tuning files and the locked test files.

Each test file holds the full history, and only games from `score_from` onwards
count. The matching tuning file stops the day before, so no model can be chosen
with the help of a test game.

    python3 -m research.datasets basketball --tuning DIR --locked DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from feeds.history import NFL_NAMES, RESULTS, join, load_history, rename
from feeds.http_client import HttpClient
from feeds.schema import sort_and_validate_games
from feeds.sources import fetch_games

# First test day for each sport. About half of the priced seasons lie before it.
SCORE_FROM = {
    "american_football": "2016-08-01",
    "college_football": "2016-08-01",
    "basketball": "2011-08-01",
    "ice_hockey": "2011-08-01",
    "baseball": "2012-01-01",
    "soccer": "2011-07-01",
    "tennis": "2024-01-01",
    "cricket": "2020-07-01",
}


def load(client: HttpClient, sport: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every game of one sport, with prices where a source has them."""

    def fetch(source: str, first: int, last: int) -> list[dict[str, Any]]:
        return fetch_games(client, sport=sport, seasons=set(range(first, last + 1)), source=source)

    if sport == "american_football":
        return rename(fetch("nflverse", 1999, 2026), NFL_NAMES), {}
    if sport == "college_football":
        return fetch_games(client, sport="american_football", seasons=set(range(2001, 2026)), source="cfbfastr"), {}
    if sport == "soccer":
        return fetch("beat_the_bookie", 2005, 2015), {}
    if sport == "tennis":
        return fetch("valuebetennis", 2021, 2026), {}
    if sport == "cricket":
        games, matched = join(fetch("betfair_cricket", 2020, 2026), fetch("cricsheet", 2002, 2026), by="winner")
        return games, {"betfair_cricket": matched}

    _, names, _ = RESULTS[sport]
    archives = [("bigfour", 2006, 2016)]
    archives += [("bet_better", 2022, 2026)] if sport == "basketball" else []
    games = load_history(client, sport, {"basketball": 2026}.get(sport, 2016))
    joined = {}
    for source, first, last in archives:
        games, joined[source] = join(rename(fetch(source, first, last), names), games)
    return games, joined



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sport", choices=sorted(SCORE_FROM))
    parser.add_argument("--tuning", type=Path, required=True)
    parser.add_argument("--locked", type=Path, required=True)
    args = parser.parse_args()

    games, joined = load(HttpClient(timeout_seconds=60), args.sport)
    # A void game stays: nobody knows that before it starts, and its bet holds a stake.
    last = max(g["start_utc"] for g in games if g["result"] is not None)
    games = [g for g in sort_and_validate_games(games) if g["start_utc"] <= last]
    start = SCORE_FROM[args.sport]
    # start_utc can be a day later than the local date, so both must be earlier.
    tuning = [g for g in games if g["start_utc"][:10] < start and g.get("local_date", "") < start]
    for folder, rows in ((args.tuning, tuning), (args.locked, games)):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{args.sport}.json"
        path.write_text(json.dumps({"score_from": start, "games": rows}, separators=(",", ":")), encoding="utf-8")

    def count(rows: list[dict[str, Any]]) -> str:
        done = [g for g in rows if g["result"] is not None]
        priced = sum(g["odds_home"] is not None for g in done)
        return f"{len(done)} games to {done[-1]['local_date']} ({priced} priced, {len(rows) - len(done)} void)"

    print(f"{args.sport}: tuning {count(tuning)}, test {count(games[len(tuning):])}, joined {joined}")


if __name__ == "__main__":
    main()
