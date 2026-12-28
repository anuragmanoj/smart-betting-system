"""Franchise names, joined pre-game facts, and separate cricket competitions."""
from __future__ import annotations

import json
import unittest

from feeds.history import NBA_NAMES, add_context, rename
from feeds.schema import make_game
from feeds.sources import parse_cricsheet_match_json, parse_pinnacle_csv, parse_retrosheet_gamelog_text


def _match(gender: str, tour: str) -> bytes:
    return json.dumps(
        {
            "info": {
                "dates": ["2024-03-01"],
                "teams": ["Northland", "Southland"],
                "gender": gender,
                "match_type": "ODI",
                "event": {"name": tour},
                "venue": "Harbour Ground, Northport",
                "outcome": {"winner": "Northland"},
            },
            "innings": [],
        }
    ).encode()


def _row(source: str, event_id: str, home_score: int, away_score: int, **extra):
    return make_game(
        sport="baseball",
        league="MLB",
        event_id=event_id,
        start_utc=extra.pop("start", "2025-05-01T00:00:00Z"),
        home="Harbour",
        away="Valley",
        neutral=False,
        home_score=home_score,
        away_score=away_score,
        result="home" if home_score > away_score else "away",
        source=source,
        context={"local_date": "2025-05-01", **extra},
    )


class CricketCompetitionTests(unittest.TestCase):
    def _league(self, gender: str, tour: str) -> str:
        game = parse_cricsheet_match_json(_match(gender, tour), match_id="1", default_league="ODI")
        assert game is not None
        self.assertEqual(game["venue"], "Harbour Ground")
        return game["league"]

    def test_men_and_women_never_share_a_rating_pool(self) -> None:
        self.assertNotEqual(self._league("male", "Cup"), self._league("female", "Cup"))

    def test_a_new_tour_keeps_the_same_rating_pool(self) -> None:
        self.assertEqual(self._league("male", "Tour of 2023"), self._league("male", "Tour of 2024"))


class HistoryJoinTests(unittest.TestCase):
    def test_franchise_keeps_one_name(self) -> None:
        game = {"home": "New Jersey Nets", "away": "NO/Oklahoma City\n Hornets"}
        self.assertEqual(
            rename([game], NBA_NAMES)[0],
            {"home": "Brooklyn Nets", "away": "New Orleans Pelicans"},
        )

    def test_doubleheader_starters_follow_playing_order(self) -> None:
        priced = [
            _row("pinnacle", "b", 1, 4, start="2025-05-01T23:00:00Z"),
            _row("pinnacle", "a", 5, 2, start="2025-05-01T17:00:00Z"),
        ]
        results = [
            _row("retrosheet", "20250501_1", 5, 2, home_lead="first", stage="regular"),
            _row("retrosheet", "20250501_2", 1, 4, home_lead="second", stage="regular"),
        ]
        rows, matched = add_context(priced, results)
        self.assertEqual(matched, 2)
        self.assertEqual([r["home_lead"] for r in rows], ["first", "second"])

    def test_a_pair_with_different_scores_is_not_joined(self) -> None:
        priced = [_row("pinnacle", "a", 5, 2)]
        results = [_row("retrosheet", "x", 6, 2, home_lead="wrong", stage="regular")]
        rows, matched = add_context(priced, results)
        self.assertEqual(matched, 0)
        self.assertNotIn("home_lead", rows[0])

    def test_unequal_game_counts_are_not_guessed(self) -> None:
        priced = [_row("pinnacle", "a", 5, 2)]
        results = [
            _row("retrosheet", "1", 5, 2, home_lead="first"),
            _row("retrosheet", "2", 5, 2, home_lead="second"),
        ]
        self.assertEqual(add_context(priced, results)[1], 0)


class ContextFieldTests(unittest.TestCase):
    HEADER = (
        "match_id,sport,league,season,date,start_time_utc,home,away,home_score,away_score,"
        "result,open_home,open_draw,open_away,close_home,close_draw,close_away\n"
    )

    def test_opening_prices_stay_with_their_player(self) -> None:
        def prices(first: str, second: str) -> dict[str, tuple[float, float]]:
            strong = {"Strong S.": ("2", "1.40", "1.50"), "Weak W.": ("0", "3.10", "2.70")}
            (s1, o1, c1), (s2, o2, c2) = strong[first], strong[second]
            result = "home" if s1 > s2 else "away"
            line = (
                f"m1,Tennis,Tour,2025,2025-02-01,2025-02-01T10:00:00Z,{first},{second},"
                f"{s1},{s2},{result},{o1},,{o2},{c1},,{c2}\n"
            )
            (game,) = parse_pinnacle_csv(self.HEADER + line, sport="tennis", seasons={2025})
            return {
                game["home"]: (game["open_home"], game["odds_home"]),
                game["away"]: (game["open_away"], game["odds_away"]),
            }

        expected = {"Strong S.": (1.4, 1.5), "Weak W.": (3.1, 2.7)}
        self.assertEqual(prices("Strong S.", "Weak W."), expected)
        self.assertEqual(prices("Weak W.", "Strong S."), expected)

    def test_starting_pitchers_are_not_swapped(self) -> None:
        row = [""] * 161
        row[0:11] = ["20250501", "0", "Thu", "VAL", "NL", "1", "HAR", "NL", "1", "2", "5"]
        row[101:105] = ["away01", "Away Pitcher", "home01", "Home Pitcher"]
        (game,) = parse_retrosheet_gamelog_text(",".join(row) + "\n")
        self.assertEqual((game["home_lead"], game["away_lead"]), ("home01", "away01"))

    def test_unknown_context_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _row("pinnacle", "a", 5, 2, final_score="5-2")


if __name__ == "__main__":
    unittest.main()
