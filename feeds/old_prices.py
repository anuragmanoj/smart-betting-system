"""Past bookmaker prices from The Odds API, a paid service.

    python3 -m feeds.old_prices plan  --sport nfl --from 2025-09-01 --to 2025-09-30 --at 16:00,23:00
    python3 -m feeds.old_prices fetch ... --most-credits 600 --out prices.json

`plan` says what a download would cost and uses no network. `fetch` needs a key in
THE_ODDS_API_KEY and stops before an answer would
take this run above --most-credits, counting the documented 10 credits for each. If one
answer ever costs more, the run ends there. Every answer is
kept in feeds/cache, which git ignores, so a second run pays only for what is missing.
The vendor forbids passing its raw data on.

No price was ever downloaded with this module. It follows the vendor's documentation
and its published sample: https://the-odds-api.com/liveapi/guides/v4/#get-historical-odds
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .http_client import DEFAULT_CACHE_DIR, HttpClient, UnsafeContentError
from .schema import format_utc_datetime, parse_decimal_odds, parse_utc_datetime

SPORTS = {
    "nfl": "americanfootball_nfl",
    "ncaaf": "americanfootball_ncaaf",
    "nba": "basketball_nba",
    "nhl": "icehockey_nhl",
    "mlb": "baseball_mlb",
}
# Up to ten bookmakers cost as much as one.
BOOKS = (
    "pinnacle", "draftkings", "fanduel", "betmgm", "williamhill_us",
    "betonlineag", "lowvig", "bovada", "betrivers", "betus",
)
CREDITS = 10  # one market of up to ten bookmakers
FIRST_DAY = dt.date(2020, 6, 6)
# Snapshots are five or ten minutes apart. A much older one means a hole in the archive.
OLDEST_SNAPSHOT = dt.timedelta(hours=1)
OLDEST_PRICE = dt.timedelta(hours=1)
# Only a price from the last hour before the start is a closing price.
CLOSING = dt.timedelta(hours=1)
_ET = ZoneInfo("America/New_York")
Game = dict[str, Any]


def snapshot_times(first: dt.date, last: dt.date, clock: list[str]) -> list[str]:
    """The same UTC times on every day, chosen before any price is seen."""
    if first < FIRST_DAY or last < first:
        raise ValueError(f"The days must be in order and not before {FIRST_DAY}")
    if not clock or any(not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", c) for c in clock):
        raise ValueError("Times look like 16:00,23:00, in UTC")
    days = [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]
    return [f"{day}T{time}:00Z" for day in days for time in sorted(set(clock))]


def _path(folder: Path, sport: str, when: str) -> Path:
    return folder / "old_prices" / sport / f"{when.replace(':', '')}.json"


def _credits(headers: dict[str, str], name: str) -> int | None:
    raw = headers.get(name, "").strip()
    return int(float(raw)) if re.fullmatch(r"\d+(\.\d+)?", raw) else None


def download(client: HttpClient, sport: str, times: list[str], *, folder: Path, most_credits: int) -> dict[str, int]:
    """Fetch the snapshots that are not in the folder yet, one at a time."""
    missing = [t for t in times if not _path(folder, sport, t).exists()]
    key = os.environ.get("THE_ODDS_API_KEY", "").strip()
    if missing and not key:
        raise RuntimeError("Set THE_ODDS_API_KEY first. The key is never taken from the command line")
    spent = fetched = 0
    for when in missing:
        if spent + CREDITS > most_credits:
            break
        query = {"apiKey": key, "bookmakers": ",".join(BOOKS), "markets": "h2h", "oddsFormat": "decimal", "date": when}
        url = f"https://api.the-odds-api.com/v4/historical/sports/{SPORTS[sport]}/odds?{urllib.parse.urlencode(query)}"
        text = client.get_text(url, use_cache=False, redact_params=frozenset({"apiKey"}))
        # An answer without its price counts as the full price, never as free.
        cost = _credits(client.last_headers, "x-requests-last")
        spent += CREDITS if cost is None else cost
        # Save first: it is paid for, even if reading it fails.
        path = _path(folder, sport, when)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            handle.write(text)
        os.replace(handle.name, path)
        fetched += 1
        left = _credits(client.last_headers, "x-requests-remaining")
        if cost is not None and cost > CREDITS:
            raise RuntimeError(f"One answer cost {cost} credits, not {CREDITS}. Stopped, so that nothing more is spent")
        if left is not None and left < CREDITS:
            break
    return {"asked": len(times), "fetched": fetched, "credits": spent, "still_missing": len(missing) - fetched}


def _quote(event: dict[str, Any], book: str, taken: dt.datetime) -> tuple[float, float] | None:
    """The (home, away) price one bookmaker showed, or None when it can't be trusted."""
    for entry in event.get("bookmakers") or []:
        if entry.get("key") != book:
            continue
        for market in entry.get("markets") or []:
            if market.get("key") != "h2h":
                continue
            updated = parse_utc_datetime(market.get("last_update") or entry["last_update"])
            if not taken - OLDEST_PRICE <= updated <= taken:
                return None
            prices = {o["name"]: parse_decimal_odds(o["price"]) for o in market["outcomes"]}
            home, away = prices.get(event["home_team"]), prices.get(event["away_team"])
            if len(prices) == 2 and home and away and 1 < 1 / home + 1 / away < 1.12:
                return home, away
    return None


def read_snapshots(snapshots: list[tuple[str, str]], book: str) -> list[Game]:
    """One row per game with the first and last price of one bookmaker before the start.

    Each snapshot is (time asked for, text of the answer).
    """
    found: dict[str, Game] = {}
    for when, text in sorted(snapshots):
        answer = json.loads(text)
        if not isinstance(answer, dict) or not isinstance(answer.get("data"), list):
            raise UnsafeContentError(f"The answer for {when} has an unknown shape")
        if not answer["data"]:
            continue
        asked, taken = parse_utc_datetime(when), parse_utc_datetime(answer["timestamp"])
        if taken > asked:
            raise UnsafeContentError(f"The answer for {when} comes from later, {answer['timestamp']}")
        if asked - taken > OLDEST_SNAPSHOT:
            continue
        for event in answer["data"]:
            start = parse_utc_datetime(event["commence_time"])
            # Once a game has begun, its price knows part of the result.
            pair = _quote(event, book, taken) if taken < start else None
            row = found.get(event["id"])
            if row:
                row["start_utc"] = event["commence_time"]  # games get moved
            if pair is None:
                continue
            if row is None:
                row = found[event["id"]] = {
                    "event_id": event["id"], "start_utc": event["commence_time"], "home": event["home_team"],
                    "away": event["away_team"], "book": book, "open_at": answer["timestamp"],
                    "open_home": pair[0], "open_away": pair[1],
                }
            row |= {"last_at": answer["timestamp"], "odds_home": pair[0], "odds_away": pair[1]}
    # A game brought forward can have started before a price that was fine at the time.
    rows = [r for r in found.values() if r["last_at"] < r["start_utc"]]
    return sorted(rows, key=lambda r: (r["start_utc"], r["event_id"]))


def add_prices(games: list[Game], priced: list[Game], names: dict[str, str]) -> tuple[list[Game], dict[str, Any]]:
    """Put the prices on finished games of the same date (US Eastern) and teams.

    `names` maps the vendor's team names to those of the results. Two meetings on one
    date are left without a price, because it is unclear which one a price belongs to.
    """

    def meeting(day: str, home: str, away: str) -> tuple[str, frozenset[str]]:
        return day, frozenset((home, away))

    quotes = collections.defaultdict(list)
    for row in priced:
        day = parse_utc_datetime(row["start_utc"]).astimezone(_ET).date().isoformat()
        home, away = (names.get(row[s], row[s]) for s in ("home", "away"))
        quotes[meeting(day, home, away)].append(row | {"home": home, "away": away})
    count = collections.Counter(meeting(g["local_date"], g["home"], g["away"]) for g in games)
    combined, used = [], 0
    for game in games:
        where = meeting(game["local_date"], game["home"], game["away"])
        if len(quotes[where]) == count[where] == 1:
            (row,) = quotes[where]
            swap = row["home"] != game["home"]
            game = dict(game)
            for kind in ("open", "odds"):
                pair = row[f"{kind}_home"], row[f"{kind}_away"]
                game[f"{kind}_home"], game[f"{kind}_away"] = pair[::-1] if swap else pair
            wait = parse_utc_datetime(row["start_utc"]) - parse_utc_datetime(row["last_at"])
            game["odds_draw"], game["odds_kind"] = None, "closing" if wait <= CLOSING else "unknown"
            used += 1
        combined.append(game)
    known = {g[s] for g in games for s in ("home", "away")}
    strangers = sorted({names.get(r[s], r[s]) for r in priced for s in ("home", "away")} - known)
    return combined, {"priced": len(priced), "joined": used, "unknown_teams": strangers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("plan", "fetch"))
    parser.add_argument("--sport", choices=sorted(SPORTS), required=True)
    parser.add_argument("--from", dest="first", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--to", dest="last", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--at", required=True, help="UTC times of day, such as 16:00,23:00")
    parser.add_argument("--book", choices=BOOKS, default=BOOKS[0])
    parser.add_argument("--most-credits", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args(argv)
    try:
        times = snapshot_times(args.first, args.last, args.at.split(","))
        if times[-1] > format_utc_datetime(dt.datetime.now(dt.timezone.utc)):
            raise ValueError("The last snapshot lies in the future")
        missing = sum(not _path(args.cache_dir, args.sport, t).exists() for t in times)
        print(f"{len(times)} snapshots, {missing} not here yet: at most {missing * CREDITS} credits")
        if args.command == "plan":
            return 0
        if args.out is None:
            raise ValueError("fetch needs --out")
        print(download(HttpClient(cache_dir=None), args.sport, times, folder=args.cache_dir, most_credits=args.most_credits))
        paths = [(t, _path(args.cache_dir, args.sport, t)) for t in times]
        rows = read_snapshots([(t, p.read_text(encoding="utf-8")) for t, p in paths if p.exists()], args.book)
        args.out.write_text(json.dumps({"prices": rows}, indent=1) + "\n", encoding="utf-8")
        print(f"{len(rows)} games with a price of {args.book} -> {args.out}")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
