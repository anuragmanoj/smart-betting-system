"""Paid price snapshots: cost, what counts as a price, and joining. All games are made up."""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import os
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from typing import Any
from unittest import mock

from feeds.http_client import HttpClient, HttpClientError, UnsafeContentError
from feeds.old_prices import add_prices, download, main, read_snapshots, snapshot_times

START = "2025-10-19T17:00:00Z"
KEY = "made-up-key"


def event(home: Any, away: Any, *, start: str = START, updated: str = "", book: str = "pinnacle", name: str = "e1") -> dict[str, Any]:
    outcomes = [{"name": "Away Owls", "price": away}, {"name": "Home Bears", "price": home}]
    return {
        "id": name, "sport_key": "americanfootball_nfl", "sport_title": "NFL", "commence_time": start,
        "home_team": "Home Bears", "away_team": "Away Owls",
        "bookmakers": [{"key": book, "title": book, "last_update": updated, "markets": [{"key": "h2h", "outcomes": outcomes}]}],
    }


def answer(taken: str, *events: dict[str, Any]) -> str:
    """The shape the vendor documents for its historical odds endpoint."""
    for e in events:
        for b in e["bookmakers"]:
            b["last_update"] = b["last_update"] or taken
    return json.dumps({"timestamp": taken, "previous_timestamp": "x", "next_timestamp": "y", "data": list(events)})


class SnapshotTests(unittest.TestCase):
    def test_first_and_last_price_before_the_start(self) -> None:
        times = ("2025-10-18T16:00:00Z", "2025-10-19T16:00:00Z", "2025-10-19T18:00:00Z")
        texts = (
            answer("2025-10-18T15:55:00Z", event(1.8, 2.1)),
            answer("2025-10-19T15:55:00Z", event(1.7, 2.25)),
            answer("2025-10-19T17:55:00Z", event(1.05, 12.0)),  # in play
        )
        (row,) = read_snapshots(list(zip(times, texts)), "pinnacle")
        self.assertEqual((row["open_home"], row["open_away"], row["open_at"]), (1.8, 2.1, "2025-10-18T15:55:00Z"))
        self.assertEqual((row["odds_home"], row["odds_away"], row["last_at"]), (1.7, 2.25, "2025-10-19T15:55:00Z"))
        self.assertEqual(read_snapshots(list(zip(times, texts)), "bovada"), [])

    def test_untrustworthy_prices_are_left_out(self) -> None:
        when, taken = "2025-10-19T16:00:00Z", "2025-10-19T15:55:00Z"
        for bad in (
            event(1.8, 2.1, updated="2025-10-19T10:00:00Z"),  # an old price
            event(1.8, 2.1, updated="2025-10-19T15:59:00Z"),  # newer than its snapshot
            event(2.1, 2.1),  # no margin
            event(1.8, None),
            event(1.8, 2.1, start=taken),  # begins at this very moment
        ):
            self.assertEqual(read_snapshots([(when, answer(taken, bad))], "pinnacle"), [])
        self.assertEqual(read_snapshots([(when, answer("2025-10-19T09:00:00Z", event(1.8, 2.1)))], "pinnacle"), [])
        with self.assertRaises(UnsafeContentError):
            read_snapshots([(when, answer("2025-10-19T16:05:00Z", event(1.8, 2.1)))], "pinnacle")
        with self.assertRaises(UnsafeContentError):
            read_snapshots([(when, '{"message": "no"}')], "pinnacle")

    def test_a_game_brought_forward_loses_a_price_from_after_its_start(self) -> None:
        early = answer("2025-10-19T16:00:00Z", event(1.8, 2.1))
        moved = answer("2025-10-19T18:00:00Z", event(1.1, 8.0, start="2025-10-19T15:30:00Z"))
        self.assertEqual(read_snapshots([("2025-10-19T16:00:00Z", early), ("2025-10-19T18:00:00Z", moved)], "pinnacle"), [])

    def test_prices_join_on_date_and_teams(self) -> None:
        (row,) = read_snapshots([("2025-10-19T16:00:00Z", answer("2025-10-19T16:00:00Z", event(1.8, 2.1)))], "pinnacle")
        game = {"local_date": "2025-10-19", "home": "OWL", "away": "BEA"}
        names = {"Home Bears": "BEA", "Away Owls": "OWL"}
        ((joined,), report) = add_prices([game], [row], names)
        self.assertEqual((joined["odds_home"], joined["open_away"], joined["odds_kind"]), (2.1, 1.8, "closing"))
        self.assertEqual(report, {"priced": 1, "joined": 1, "unknown_teams": []})
        usual = {"local_date": "2025-10-19", "home": "BEA", "away": "OWL"}
        ((joined,), _) = add_prices([usual], [row], names)
        self.assertEqual((joined["odds_home"], joined["open_away"]), (1.8, 2.1))
        ((joined,), _) = add_prices([usual], [row | {"last_at": "2025-10-19T15:59:00Z"}], names)
        self.assertEqual(joined["odds_kind"], "unknown")  # too early to be a closing price
        self.assertEqual(add_prices([game, dict(game)], [row], names)[1]["joined"], 0)  # a doubleheader
        self.assertEqual(add_prices([game], [row], {})[1]["unknown_teams"], ["Away Owls", "Home Bears"])


class DownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.asked = Path(folder.name), []
        self.headers = {"X-Requests-Last": "10", "X-Requests-Remaining": "19000"}
        patch = mock.patch.dict(os.environ, {"THE_ODDS_API_KEY": KEY})
        patch.start()
        self.addCleanup(patch.stop)
        self.times = snapshot_times(dt.date(2025, 10, 18), dt.date(2025, 10, 19), ["23:00", "16:00"])

    def client(self, status: int = 200) -> HttpClient:
        def transport(req: Any, timeout: float, allowed: frozenset[str]) -> Any:
            self.asked.append(dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(req.full_url).query)))
            return status, self.headers, io.BytesIO(answer(self.asked[-1]["date"]).encode())

        return HttpClient(cache_dir=None, min_delay_seconds=0, transport=transport)

    def run_download(self, most: int, status: int = 200) -> dict[str, int]:
        return download(self.client(status), "nfl", self.times, folder=self.folder, most_credits=most)

    def test_stops_at_the_limit_and_never_pays_twice(self) -> None:
        self.assertEqual(self.run_download(0)["fetched"], 0)
        self.assertEqual(self.run_download(25), {"asked": 4, "fetched": 2, "credits": 20, "still_missing": 2})
        self.assertEqual(self.run_download(100)["credits"], 20)
        self.assertEqual(self.run_download(100)["fetched"], 0)
        self.assertEqual([a["date"] for a in self.asked], self.times)
        for path in self.folder.rglob("*"):
            self.assertNotIn(KEY, path.name + (path.read_text() if path.is_file() else ""))

    def test_an_unknown_cost_counts_and_a_higher_one_stops(self) -> None:
        self.headers = {}
        self.assertEqual(self.run_download(10)["credits"], 10)
        self.headers = {"x-requests-last": "30"}
        with self.assertRaisesRegex(RuntimeError, "30 credits"):
            self.run_download(1000)
        self.assertEqual(len(self.asked), 2)

    def test_stops_when_the_account_runs_low(self) -> None:
        self.headers["X-Requests-Remaining"] = "9"
        self.assertEqual(self.run_download(1000)["fetched"], 1)

    def test_a_refusal_keeps_nothing_and_hides_the_key(self) -> None:
        with self.assertRaises(HttpClientError) as caught:
            self.run_download(1000, status=401)
        self.assertNotIn(KEY, str(caught.exception))
        self.assertEqual([p for p in self.folder.rglob("*") if p.is_file()], [])

    def test_plan_uses_no_network(self) -> None:
        said = io.StringIO()
        with mock.patch.object(HttpClient, "get_bytes", side_effect=AssertionError), contextlib.redirect_stdout(said):
            code = main(["plan", "--sport", "nfl", "--from", "2025-10-18", "--to", "2025-10-19", "--at", "16:00,23:00", "--cache-dir", str(self.folder)])
        self.assertEqual((code, said.getvalue()), (0, "4 snapshots, 4 not here yet: at most 40 credits\n"))

    def test_bad_days_and_times(self) -> None:
        day = dt.date(2025, 10, 18)
        for first, last, clock in ((dt.date(2020, 1, 1), day, ["16:00"]), (day, dt.date(2025, 1, 1), ["16:00"]), (day, day, ["4pm"])):
            with self.assertRaises(ValueError):
                snapshot_times(first, last, clock)


if __name__ == "__main__":
    unittest.main()
