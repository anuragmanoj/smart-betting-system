"""Multi-season archives: R tables, fair prices, void tennis matches and cricket joins."""
from __future__ import annotations

import lzma
import struct
import unittest

from feeds.archives import (
    parse_beat_the_bookie,
    parse_bet_better,
    parse_betfair_cricket,
    parse_bigfour,
    parse_valuebetennis,
)
from feeds.history import join
from feeds.http_client import UnsafeContentError
from feeds.rda import read_tables
from feeds.schema import make_game


def _i(*values: int) -> bytes:
    return struct.pack(f">{len(values)}i", *values)


def _char(text: str) -> bytes:
    return _i(9, len(text)) + text.encode()


def _strings(*values: str) -> bytes:
    return _i(16, len(values)) + b"".join(map(_char, values))


def _rda(body: bytes) -> bytes:
    return lzma.compress(b"RDX2\nX\n" + _i(2, 0, 0) + body)


class RDataTests(unittest.TestCase):
    def test_reads_numbers_text_factors_and_missing_values(self) -> None:
        names = _i(1) + _char("names")
        levels = _i(1) + _char("levels")
        table = (
            _i(0x200 | 19, 3)
            + _i(14, 2) + struct.pack(">2d", 1.5, float("nan"))
            + _strings("a", "b")
            + _i(0x200 | 13, 2, 2, -(2**31)) + _i(0x402) + levels + _strings("low", "high") + _i(254)
            + _i(0x402) + names + _strings("number", "text", "grade") + _i(254)
        )
        body = _i(0x402) + _i(1) + _char("scores") + table + _i(254)
        self.assertEqual(
            read_tables(_rda(body)),
            {"scores": {"number": [1.5, None], "text": ["a", "b"], "grade": ["high", None]}},
        )

    def test_code_and_cut_short_files_are_rejected(self) -> None:
        with self.assertRaises(UnsafeContentError):
            read_tables(_rda(_i(0x402) + _i(1) + _char("f") + _i(3, 0)))
        with self.assertRaises(UnsafeContentError):
            read_tables(_rda(_i(0x402) + _i(1) + _char("f") + _i(14, 5)))


class FairPriceTests(unittest.TestCase):
    TABLE = {
        "sport": ["nba", "nhl"],
        "gameDate": [1289160000.0, 1289160000.0],  # 7 November 2010
        "home_team": ["Miami Heat", "Boston Bruins"],
        "visitor_team": ["New Jersey Nets", "St. Louis Blues"],
        "home_score": [101, 1],
        "visitor_score": [89, 2],
        "p_home": [0.9, 0.6],
    }

    def test_probability_survives_as_a_fair_price(self) -> None:
        (game,) = parse_bigfour(self.TABLE, "basketball", {2011})
        self.assertEqual((game["odds_kind"], game["local_date"]), ("fair", "2010-11-07"))
        self.assertAlmostEqual(1 / game["odds_home"], 0.9)
        self.assertAlmostEqual(1 / game["odds_home"] + 1 / game["odds_away"], 1)

    def test_autumn_games_belong_to_the_season_that_ends_next_year(self) -> None:
        self.assertEqual(parse_bigfour(self.TABLE, "ice_hockey", {2010}), [])

    def test_recent_basketball_rows_keep_their_local_date(self) -> None:
        rows = [
            "date_utc,home_team,away_team,home_no_vig_close_prob,home_won,home_score,away_score",
            "2021-10-19,Milwaukee Bucks,Brooklyn Nets,0.5307,1,127,104",
        ]
        (game,) = parse_bet_better(rows, {2022})
        self.assertEqual((game["local_date"], game["odds_kind"]), ("2021-10-19", "fair"))
        self.assertEqual(parse_bet_better(rows, {2021}), [])

    def test_the_label_stays_when_only_an_opening_or_best_price_is_known(self) -> None:
        for name in ("open", "best"):
            game = make_game(
                sport="tennis", league="ATP", event_id="1", start_utc="2024-01-01T12:00:00Z", home="A", away="B",
                neutral=True, home_score=2, away_score=0, result="home", odds_kind="fair", source="x",
                context={f"{name}_home": 2.0, f"{name}_away": 2.0},
            )
            self.assertEqual(game["odds_kind"], "fair")


class SoccerTests(unittest.TestCase):
    HEADER = (
        "match_id,league,match_date,home_team,home_score,away_team,away_score,"
        "avg_odds_home_win,avg_odds_draw,avg_odds_away_win,"
        "max_odds_home_win,max_odds_draw,max_odds_away_win"
    )

    def _game(self, league: str, prices: str):
        rows = [self.HEADER, f"7,{league},2012-05-01,Reds,2,Blues,2,{prices}"]
        return parse_beat_the_bookie(rows, {2012})

    def test_average_and_best_prices_are_kept_apart(self) -> None:
        (game,) = self._game("England: Championship", "2.0,3.4,3.8,2.1,3.6,4.2")
        self.assertEqual((game["odds_draw"], game["best_draw"], game["tier"]), (3.4, 3.6, 2))
        self.assertEqual(game["result"], "draw")

    def test_broken_quotes_are_dropped_but_the_result_stays(self) -> None:
        (game,) = self._game("England: Championship", "9.0,9.0,9.0,9.0,9.0,9.0")
        self.assertIsNone(game["odds_home"])
        self.assertNotIn("best_home", game)
        self.assertEqual(game["home_score"], 2)

    def test_a_match_listed_twice_counts_once(self) -> None:
        row = "England: Championship,2012-05-01,Reds,2,Blues,2"
        rows = [self.HEADER, *(f"{i},{row},{p},3.4,3.8,2.1,3.6,4.2" for i, p in ((8, "2.1"), (7, "2.0")))]
        self.assertEqual([g["event_id"] for g in parse_beat_the_bookie(rows, {2012})], ["7"])

    def test_friendlies_are_ignored(self) -> None:
        self.assertEqual(self._game("World: Club Friendly", "2.0,3.4,3.8,2.1,3.6,4.2"), [])


class TennisArchiveTests(unittest.TestCase):
    HEADER = (
        "match_id;date;tournoi;tournoi_id;categorie;genre;surface;joueur1;joueur1_id;joueur2;joueur2_id;"
        "cote1_ouverture;cote2_ouverture;cote1_cloture;cote2_cloture;vainqueur_id;score"
    )

    def _match(self, *, winner: str = "1", score: str = "6-4 3-6 7-5", clock: str = "14:00:00",
               opening: str = "1.50;2.70", closing: str = "1.40;3.10", **options):
        row = f"9;2024-02-01 {clock};Cup;5;Main tour;atp;dur;Ana A;1;Bea B;2;{opening};{closing};{winner};{score}"
        (game,) = parse_valuebetennis([self.HEADER, row], **options)
        return game, "home" if game["home"] == "Ana A" else "away"

    def test_prices_sets_and_games_follow_the_player(self) -> None:
        for winner, sets, games in (("1", 2, 16), ("2", 1, 15)):
            game, ana = self._match(winner=winner)
            self.assertEqual(game["result"] == ana, winner == "1")
            self.assertEqual((game[f"odds_{ana}"], game[f"open_{ana}"]), (1.4, 1.5))
            self.assertEqual((game[f"{ana}_score"], game[f"{ana}_games"]), (sets, games))

    def test_walkover_and_early_retirement_have_no_result(self) -> None:
        for score in ("w/o", "def.", "3-1 ret.", " ret."):
            self.assertIsNone(self._match(score=score)[0]["result"], score)
        self.assertIsNotNone(self._match(score="6-1 2-1 ret.")[0]["result"])

    def test_a_winner_who_did_not_play_voids_the_match(self) -> None:
        for winner in ("", "3"):
            game, _ = self._match(winner=winner)
            self.assertIsNone(game["result"], winner)
            self.assertNotIn("home_games", game)
            self.assertIsNotNone(game["odds_home"])

    def test_a_row_without_two_players_is_skipped(self) -> None:
        row = "9;2024-02-01 14:00:00;Cup;5;Main tour;atp;dur;Unknown Player;1;Unknown Player;1;;;;;;"
        self.assertEqual(parse_valuebetennis([self.HEADER, row]), [])

    def test_a_match_listed_twice_keeps_the_row_with_a_start_time(self) -> None:
        row = "2024-02-01 {};Cup;5;Main tour;atp;dur;{};1.5;2.7;1.4;3.1;1;6-4 6-4"
        first, second = "Ana A;1;Bea B;2", "Bea B;2;Ana A;1"
        rows = ["8;" + row.format("00:00:00", first), "9;" + row.format("14:00:00", second)]
        self.assertEqual([g["event_id"] for g in parse_valuebetennis([self.HEADER, *rows])], ["9"])

    def test_the_same_score_days_later_is_a_repeat_and_another_score_a_rematch(self) -> None:
        row = "2024-02-0{} 14:00:00;Cup;5;Main tour;atp;dur;Ana A;1;Bea B;2;1.5;2.7;1.4;3.1;1;{}"
        rows = [f"{i};" + row.format(*r) for i, r in enumerate(((1, "6-4 6-4"), (3, "6-4 6-4"), (4, "6-4 6-3")))]
        self.assertEqual([g["event_id"] for g in parse_valuebetennis([self.HEADER, *rows])], ["0", "2"])

    def test_suspect_closing_prices_are_dropped_unless_asked_for(self) -> None:
        for change in ({"clock": "00:00:00"}, {"closing": "1.02;32.0"}):
            self.assertIsNone(self._match(**change)[0]["odds_home"], change)
            self.assertIsNotNone(self._match(**change, keep_suspect_prices=True)[0]["odds_home"])


class CricketTests(unittest.TestCase):
    def test_exchange_prices_join_a_match_listed_the_other_way_round(self) -> None:
        rows = [
            "EVENT_DATE,EVENT_ID,RUNNER_NAME,IS_WINNER,HOME_TEAM,BEST_BACK_FIRST_BALL",
            "2026-10-29 00:00:00.000 Z,1,Reds W,0,  WBBL/Greens W,2.96",
            "2026-10-29 00:00:00.000 Z,1,Greens W,1,  WBBL/Greens W,1.50",
        ]
        priced = parse_betfair_cricket(rows, "BBL women")
        result = make_game(
            sport="cricket", league="BBL women", event_id="x", start_utc="2026-10-29T00:00:00Z",
            home="Reds", away="Greens", neutral=False, home_score=120, away_score=124, result="away",
            source="cricsheet", time_known=False, context={"local_date": "2026-10-29", "venue": "Oval"},
        )
        ((row,), matched) = join(priced, [result], by="winner")
        self.assertEqual(matched, 1)
        self.assertEqual((row["home"], row["odds_home"], row["home_score"]), ("Greens", 1.5, 124))
        self.assertEqual((row["venue"], row["neutral"]), ("Oval", False))


if __name__ == "__main__":
    unittest.main()
