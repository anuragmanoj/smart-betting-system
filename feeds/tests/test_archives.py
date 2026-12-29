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
    parse_cfb_lines,
    parse_cfb_schedule,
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
        for blank in ("", " "):
            row = f"9;2024-02-01 14:00:00;Cup;5;Main tour;atp;dur;Ana A;{blank};Bea B;2;1.5;2.7;1.4;3.1;{blank};6-4 6-4"
            self.assertIsNone(parse_valuebetennis([self.HEADER, row])[0]["result"])

    def test_a_row_without_two_players_is_skipped(self) -> None:
        row = "9;2024-02-01 14:00:00;Cup;5;Main tour;atp;dur;Unknown Player;1;Unknown Player;1;;;;;;"
        self.assertEqual(parse_valuebetennis([self.HEADER, row]), [])

    def _kept(self, *rows: tuple[int, str, int, str]) -> list[str]:
        """Event ids left from rows of (day, clock, tournament, score) between two players."""
        text = "{};2024-02-0{} {};Cup;{};Main tour;atp;dur;{};1.5;2.7;1.4;3.1;1;{}"
        sides = "Ana A;1;Bea B;2", "Bea B;2;Ana A;1"
        lines = [text.format(i, *row[:3], sides[i % 2], row[3]) for i, row in enumerate(rows)]
        return [g["event_id"] for g in parse_valuebetennis([self.HEADER, *lines])]

    def test_a_match_listed_twice_on_one_day_keeps_the_better_row(self) -> None:
        date_only = (1, "00:00:00", 5, "6-4 6-4")
        self.assertEqual(self._kept(date_only, (1, "14:00:00", 6, "6-4 6-4")), ["1"])
        self.assertEqual(self._kept(date_only, (1, "14:00:00", 6, "w/o")), ["0"])

    def test_a_match_moved_to_the_next_day_counts_once_whatever_the_score(self) -> None:
        noon = "12:00:00"
        for score in ("6-4 6-4", "6-4 6-3", "w/o"):
            self.assertEqual(self._kept((1, noon, 5, "6-4 6-4"), (2, noon, 5, score)), ["1"], score)
            # Another tournament, or two days later: they met again.
            self.assertEqual(self._kept((1, noon, 5, "6-4 6-4"), (2, noon, 6, score)), ["0", "1"], score)
            self.assertEqual(self._kept((1, noon, 5, "6-4 6-4"), (3, noon, 5, score)), ["0", "1"], score)
            # Listed under two tournaments on its new day: still the same match.
            self.assertEqual(self._kept((1, noon, 5, "6-4 6-4"), (2, noon, 5, "6-4 6-4"), (2, noon, 6, score)), ["1"])
            self.assertEqual(self._kept((1, noon, 6, "6-4 6-4"), (2, noon, 5, "6-4 6-4"), (2, noon, 6, score)), ["1"])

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
        self.assertEqual(join(priced, [result | {"league": "BBL"}], by="winner")[1], 0)


class CollegeFootballTests(unittest.TestCase):
    HEAD = "game_id,season,market_type,abbr,odds,opening_odds,book,home_team_id,away_team_id"
    BOOK = "5Dimes & sportbet"

    def lines(self, game: int, away: tuple[str, str, str], home: tuple[str, str, str], ids: str, book: str = BOOK) -> list[str]:
        """Rows of one game, the home side first."""
        return [f"{game}.0,2030.0,money_line,{name},{close},{opened},{book},{ids}" for name, close, opened in (home, away)]

    def history(self) -> list[str]:
        """Enough games to learn that OAK is team 1 and ELM is team 2."""
        rows = [self.HEAD]
        for n in range(3):
            rows += self.lines(10 + n, ("OAK", "120", ""), (f"X{n}", "-140", ""), f"{50 + n},1")
            rows += self.lines(20 + n, ("ELM", "120", ""), (f"Y{n}", "-140", ""), f"{60 + n},2")
        return rows

    def test_prices_follow_the_team_and_not_the_row_order(self) -> None:
        rows = self.history() + self.lines(1, ("OAK", "200", "150"), ("ELM", "-250", "-170"), "2,1")
        prices = parse_cfb_lines(rows)
        self.assertEqual(prices["1"], {"open": (2.5, 1.5882), "close": (3.0, 1.4)})
        self.assertEqual(prices, parse_cfb_lines(rows[:1] + rows[:0:-1]))
        # A side seen once is known from its opponent.
        self.assertEqual(prices["10"]["close"], (2.2, 1.7143))

    def test_unclear_prices_are_left_out(self) -> None:
        unclear = {
            2: self.lines(2, ("OAK", "200", ""), ("ELM", "210", ""), "2,1"),  # no margin
            3: self.lines(3, ("OAK", "200", ""), ("ELM", "-250", ""), "2,1") * 2 + self.lines(3, ("OAK", "300", ""), ("ELM", "-250", ""), "2,1"),
            4: self.lines(4, ("AAA", "200", ""), ("BBB", "-250", ""), "8,9"),  # nobody known
            5: self.lines(5, ("OAK", "200", ""), ("ELM", "-250", ""), "2,1", "Some other book"),
        }
        both = self.lines(6, ("OAK", "300", ""), ("ELM", "-400", ""), "2,1", "Bovada") + self.lines(6, ("OAK", "200", ""), ("ELM", "-250", ""), "2,1")
        second = self.lines(7, ("OAK", "300", ""), ("ELM", "-400", ""), "2,1", "Bovada")
        prices = parse_cfb_lines(self.history() + both + second)
        self.assertEqual((prices["6"]["close"], prices["7"]["close"]), ((3.0, 1.4), (4.0, 1.25)))
        prices = parse_cfb_lines(self.history() + sum(unclear.values(), []))
        self.assertFalse(prices.keys() & {str(n) for n in unclear})

    def test_schedule_rows_become_games(self) -> None:
        head = "game_id,season_type,start_date,start_time_tbd,neutral_site,home_team,home_points,away_team,away_points"
        rows = [
            head,
            "1,regular,2030-09-02T01:30:00.000Z,FALSE,FALSE,Elm State,21,Oak Tech,24",
            "2,postseason,2030-12-30T05:00:00.000Z,TRUE,TRUE,Elm State,3,Ash,0",
            "3,regular,,FALSE,FALSE,Elm State,NA,Ash,NA",
        ]
        first, second = parse_cfb_schedule(rows, {"1": {"open": (2.5, 1.5882)}, "2": {"close": (3.0, 1.4)}})
        self.assertEqual((first["result"], first["start_utc"], first["local_date"]), ("away", "2030-09-02T01:30:00Z", "2030-09-01"))
        self.assertEqual((first["open_home"], first["open_away"], first["odds_home"], first["odds_kind"]), (1.5882, 2.5, None, None))
        self.assertEqual((second["odds_home"], second["odds_away"], second["odds_kind"]), (1.4, 3.0, "closing"))
        self.assertEqual((second["stage"], second["neutral"], second["start_utc"], second["time_known"]), ("playoff", True, "2030-12-30T00:00:00Z", False))


if __name__ == "__main__":
    unittest.main()
