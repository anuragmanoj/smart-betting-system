"""Offline tests for all sport adapters, shared schema validation, and tennis de-biasing."""
from __future__ import annotations

import io
import json
import os
import unittest
import urllib.request
import zipfile
from unittest import mock

from feeds.http_client import HttpClient
from feeds.schema import american_to_decimal, parse_decimal_odds, validate_game
from feeds.sources import (
    fetch_the_odds_api,
    parse_challenger_tennis_csv,
    parse_cricsheet_zip,
    parse_hoopr_nba_csv,
    parse_neil_paine_nhl_csv,
    parse_nflverse_csv,
    parse_openfootball_league_json,
    parse_pinnacle_csv,
    parse_retrosheet_gamelog_text,
)


class AdapterParsingTests(unittest.TestCase):
    def test_nflverse_csv_and_american_moneyline_conversion(self) -> None:
        self.assertEqual(american_to_decimal("-110"), 1.9091)
        self.assertEqual(american_to_decimal("+150"), 2.5)
        self.assertIsNone(american_to_decimal("0"))
        # Both would round to 1, a price that pays nothing.
        self.assertIsNone(american_to_decimal("-5000000"))
        self.assertIsNone(parse_decimal_odds("1.00001"))

        csv_fixture = (
            "game_id,season,gameday,gametime,away_team,away_score,home_team,home_score,location,away_moneyline,home_moneyline\n"
            "2024_01_BAL_KC,2024,2024-09-05,20:20,BAL,20,KC,27,Home,130,-155\n"
            "2024_05_NYJ_MIN,2024,2024-10-06,,NYJ,17,MIN,23,Neutral,,\n"
            "2022_01_OLD_ROW,2022,2022-09-11,13:00,NYG,21,TEN,20,Home,200,-250\n"
        )
        games = parse_nflverse_csv(csv_fixture, seasons={2024})
        self.assertEqual(len(games), 2)

        opener = games[0]
        validate_game(opener)
        self.assertEqual(opener["sport"], "american_football")
        self.assertEqual(opener["start_utc"], "2024-09-06T00:20:00Z")
        self.assertNotIn("time_known", opener)
        self.assertFalse(opener["neutral"])
        self.assertEqual(opener["result"], "home")
        self.assertEqual(opener["odds_home"], 1.6452)
        self.assertEqual(opener["odds_away"], 2.3)
        self.assertEqual(opener["odds_kind"], "unknown")

        london = games[1]
        self.assertTrue(london["neutral"])
        self.assertEqual(london["start_utc"], "2024-10-06T00:00:00Z")
        self.assertIs(london.get("time_known"), False)
        self.assertIsNone(london["odds_home"])
        self.assertIsNone(london["odds_kind"])

    def test_openfootball_soccer_json(self) -> None:
        payload = json.dumps(
            {
                "name": "English Premier League 2024/25",
                "matches": [
                    {
                        "date": "2024-08-16",
                        "time": "20:00",
                        "team1": "Northbridge FC",
                        "team2": "Southport Town",
                        "score": {"ft": [2, 2]},
                    },
                    {
                        "date": "2025-05-25",
                        "team1": "Southport Town",
                        "team2": "Northbridge FC",
                        "score": {},
                    },
                ],
            }
        )
        games = parse_openfootball_league_json(
            payload,
            season_slug="2024-25",
            league_code="en.1",
            league_name="English Premier League",
            tz_name="Europe/London",
        )
        self.assertEqual(len(games), 2)
        self.assertEqual(games[0]["league"], "English Premier League")
        self.assertEqual(games[0]["start_utc"], "2024-08-16T19:00:00Z")
        self.assertEqual(games[0]["result"], "draw")
        self.assertIsNone(games[1]["home_score"])
        self.assertIsNone(games[1]["result"])
        self.assertIs(games[1].get("time_known"), False)

    def test_hoopr_nba_handles_unplayed_zero_scores(self) -> None:
        csv_fixture = (
            "game_id,season,date,start_date,time_valid,neutral_site,status_type_completed,home_display_name,away_display_name,home_score,away_score\n"
            "9001,2024,2024-11-10T01:00Z,2024-11-10T01:00Z,true,false,true,Metro Hawks,Harbor Clippers,114,108\n"
            "9002,2025,2025-04-12T00:00Z,2025-04-12T00:00Z,false,true,false,Harbor Clippers,Metro Hawks,0,0\n"
        )
        games = parse_hoopr_nba_csv(csv_fixture, seasons={2024, 2025})
        self.assertEqual(len(games), 2)
        self.assertEqual(games[0]["start_utc"], "2024-11-10T01:00:00Z")
        self.assertEqual(games[0]["result"], "home")
        # Unplayed game must have null scores rather than 0-0
        self.assertIsNone(games[1]["home_score"])
        self.assertIsNone(games[1]["away_score"])
        self.assertIsNone(games[1]["result"])
        self.assertTrue(games[1]["neutral"])
        self.assertIs(games[1].get("time_known"), False)

    def test_neil_paine_nhl_filters_home_perspective_rows(self) -> None:
        csv_fixture = (
            "game_ID,season,date,neutral,name1,name2,score1,score2,is_home\n"
            "202410100BOS,2025,2024-10-10,0,Bay Bears,Glacier Kings,4,2,1\n"
            "202410100BOS,2025,2024-10-10,0,Glacier Kings,Bay Bears,2,4,0\n"
            "202504200BOS,2025,2025-04-20,0,Bay Bears,Glacier Kings,NA,NA,1\n"
        )
        games = parse_neil_paine_nhl_csv(csv_fixture, seasons={2025})
        self.assertEqual(len(games), 2)
        self.assertEqual(games[0]["home"], "Bay Bears")
        self.assertEqual(games[0]["away"], "Glacier Kings")
        self.assertEqual(games[0]["result"], "home")
        self.assertIs(games[0].get("time_known"), False)
        self.assertIsNone(games[1]["result"])

    def test_retrosheet_gamelog_parser(self) -> None:
        raw = (
            '"20240402","0","Tue","VIS","NL",3,"HOM","NL",3,2,5,51,"N"\n'
            '"20240710","1","Wed","VIS","NL",80,"HOM","NL",80,6,1,54,"D"\n'
            '"20240710","2","Wed","VIS","NL",81,"HOM","NL",81,3,4,54,"N"\n'
        )
        games = parse_retrosheet_gamelog_text(raw, seasons={2024})
        self.assertEqual(len(games), 3)
        self.assertEqual(games[0]["sport"], "baseball")
        self.assertEqual(games[0]["home"], "HOM")
        self.assertEqual(games[0]["away"], "VIS")
        self.assertEqual(games[0]["home_score"], 5)
        self.assertEqual(games[0]["away_score"], 2)
        self.assertEqual(games[0]["result"], "home")
        self.assertEqual(games[1]["result"], "away")
        self.assertIs(games[0].get("time_known"), False)

    def test_cricsheet_zip_excludes_super_over_runs_and_handles_dls_outcome(self) -> None:
        match_doc = {
            "info": {
                "dates": ["2024-05-12"],
                "teams": ["Royal Strikers", "Coastal Titans"],
                "event": {"name": "Premier T20"},
                "neutral_venue": True,
                "outcome": {"winner": "Coastal Titans"},
            },
            "innings": [
                {
                    "team": "Royal Strikers",
                    "overs": [{"over": 0, "deliveries": [{"runs": {"total": 6}}, {"runs": {"total": 4}}]}],
                },
                {
                    "team": "Coastal Titans",
                    "overs": [{"over": 0, "deliveries": [{"runs": {"total": 6}}, {"runs": {"total": 4}}]}],
                },
                {
                    "team": "Coastal Titans",
                    "super_over": True,
                    "overs": [{"over": 0, "deliveries": [{"runs": {"total": 15}}]}],
                },
            ],
        }
        readme = "2024-05-12 - club - T20 - male - 555001 - Royal Strikers vs Coastal Titans\n"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("README.txt", readme)
            zf.writestr("555001.json", json.dumps(match_doc))

        games = parse_cricsheet_zip(buf.getvalue(), default_league="IPL", seasons={2024})
        self.assertEqual(len(games), 1)
        g = games[0]
        self.assertEqual(g["sport"], "cricket")
        self.assertEqual(g["home_score"], 10)
        self.assertEqual(g["away_score"], 10)
        self.assertEqual(g["result"], "away")
        self.assertTrue(g["neutral"])
        self.assertIs(g.get("time_known"), False)

    def test_tennis_ordering_does_not_reveal_winner(self) -> None:
        # 1. Exact invariance check: swapping Winner and Loser in the raw source
        # must produce the exact same (home, away) player order.
        header = "Tournament,Date,Winner,Loser,Wsets,Lsets,PSW,PSL,AvgW,AvgL,Season,MatchID,StartUTC\n"
        row_a_wins = " synthetic Open,15/01/2025,Novak Alpha,Carlos Beta,2,1,1.65,2.30,1.62,2.25,2025,m1,2025-01-15T10:00:00Z\n"
        row_b_wins = " synthetic Open,15/01/2025,Carlos Beta,Novak Alpha,2,1,2.30,1.65,2.25,1.62,2025,m1,2025-01-15T10:00:00Z\n"

        g_a = parse_challenger_tennis_csv(header + row_a_wins, seasons={2025})[0]
        g_b = parse_challenger_tennis_csv(header + row_b_wins, seasons={2025})[0]

        self.assertEqual((g_a["home"], g_a["away"]), (g_b["home"], g_b["away"]))
        self.assertTrue(g_a["neutral"])
        self.assertNotEqual(g_a["result"], g_b["result"])

        # Verify scores and odds stayed attached to the right player
        winner_a = g_a["home"] if g_a["result"] == "home" else g_a["away"]
        winner_b = g_b["home"] if g_b["result"] == "home" else g_b["away"]
        self.assertEqual(winner_a, "Novak Alpha")
        self.assertEqual(winner_b, "Carlos Beta")

        # 2. Multi-match distribution check on winner-first input: both "home" and "away" wins occur
        rows = [header]
        for idx in range(40):
            rows.append(
                f"Tourney {idx},20/01/2025,PlayerW{idx},PlayerL{idx},2,0,1.55,2.50,1.52,2.45,2025,id{idx},2025-01-20T12:00:00Z\n"
            )
        batch = parse_challenger_tennis_csv("".join(rows), seasons={2025})
        results = {g["result"] for g in batch}
        self.assertEqual(results, {"home", "away"})

    def test_pinnacle_multisport_and_tennis_neutral(self) -> None:
        csv_fixture = (
            "match_id,sport,league,season,date,start_time_utc,home,away,home_score,away_score,result,"
            "open_home,open_draw,open_away,close_home,close_draw,close_away\n"
            "soc1,Soccer,Premier League,2024-2025,2024-08-16,2024-08-16T19:00:00Z,Alpha FC,Beta FC,1,0,home,1.60,4.20,5.00,1.65,4.10,5.20\n"
            "ten1,Tennis,ATP Tour,2025,2025-01-14,2025-01-14T03:00:00Z,Player One,Player Two,3,1,home,1.80,,2.05,1.75,,2.12\n"
        )
        soccer = parse_pinnacle_csv(csv_fixture, sport="soccer", seasons={2024})
        self.assertEqual(len(soccer), 1)
        self.assertEqual(soccer[0]["odds_draw"], 4.1)
        self.assertEqual(soccer[0]["odds_kind"], "closing")

        tennis = parse_pinnacle_csv(csv_fixture, sport="tennis", seasons={2025})
        self.assertEqual(len(tennis), 1)
        self.assertTrue(tennis[0]["neutral"])
        self.assertIsNone(tennis[0]["odds_draw"])

    def test_optional_odds_api_uses_env_var_only(self) -> None:
        def fake_transport(req: urllib.request.Request, timeout: float, allowed: frozenset[str]):
            payload = [
                {
                    "id": event_id,
                    "sport_title": "NBA",
                    "commence_time": start,
                    "home_team": "Boston Celtics",
                    "away_team": "Miami Heat",
                    "bookmakers": [
                        {
                            "key": "pinnacle",
                            "markets": [
                                {
                                    "key": "h2h",
                                    "outcomes": [
                                        {"name": "Boston Celtics", "price": 1.42},
                                        {"name": "Miami Heat", "price": 3.05},
                                    ],
                                }
                            ],
                        }
                    ],
                }
                for event_id, start in (("in_play", "2025-02-01T00:30:00Z"), ("upcoming", "2999-02-01T00:30:00Z"))
            ]
            return 200, {}, io.BytesIO(json.dumps(payload).encode("utf-8"))

        client = HttpClient(cache_dir=None, min_delay_seconds=0.0, transport=fake_transport)
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                fetch_the_odds_api(client, "basketball", {2025})

        with mock.patch.dict(os.environ, {"THE_ODDS_API_KEY": "dummy_test_token"}, clear=True):
            # Upcoming games count, whatever seasons were asked for.
            games = fetch_the_odds_api(client, "basketball", {2023})
            self.assertEqual([g["event_id"] for g in games], ["upcoming"])
            self.assertEqual(games[0]["odds_home"], 1.42)
            self.assertEqual(games[0]["odds_away"], 3.05)


if __name__ == "__main__":
    unittest.main()
