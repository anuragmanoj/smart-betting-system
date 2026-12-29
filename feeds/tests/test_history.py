"""Franchise names, joined pre-game facts, and separate cricket competitions."""
from __future__ import annotations

import json
import unittest

from feeds.history import NBA_NAMES, join, link_names, rename
from feeds.schema import make_game
from feeds.sources import (
    parse_cricsheet_match_json,
    parse_neil_paine_nhl_csv,
    parse_openfootball_league_json,
    parse_pinnacle_csv,
    parse_retrosheet_gamelog_text,
)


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

    def test_doubleheader_starters_go_to_the_right_game(self) -> None:
        priced = [
            _row("pinnacle", "b", 1, 4, start="2025-05-01T23:00:00Z"),
            _row("pinnacle", "a", 5, 2, start="2025-05-01T17:00:00Z"),
        ]
        # The second source lists the two games the other way round.
        results = [
            _row("retrosheet", "20250501_1", 1, 4, home_lead="late", stage="regular"),
            _row("retrosheet", "20250501_2", 5, 2, home_lead="early", stage="regular"),
        ]
        rows, matched = join(priced, results)
        self.assertEqual((len(rows), matched), (2, 2))
        self.assertEqual({r["event_id"]: r["home_lead"] for r in rows}, {"a": "early", "b": "late"})

    def test_the_only_meeting_of_a_day_is_one_game_even_if_the_scores_differ(self) -> None:
        priced = [_row("pinnacle", "a", 5, 2)]
        result = _row("retrosheet", "x", 6, 2, home_lead="ace", stage="regular")
        ((row,), matched) = join(priced, [result])
        self.assertEqual((matched, row["source"], row["home_score"], row["home_lead"]), (1, "pinnacle", 6, "ace"))

    def test_a_different_score_never_picks_one_game_of_a_doubleheader(self) -> None:
        a, b = _row("pinnacle", "a", 5, 2), _row("pinnacle", "b", 8, 2)
        x, y = _row("retrosheet", "x", 6, 2), _row("retrosheet", "y", 7, 2)
        for priced, results in (([a], [x, y]), ([a, b], [x, y]), ([a, b], [x])):
            rows, matched = join(priced, results)
            self.assertEqual((rows, matched), (results, 0))
        # A second game that fits is not affected.
        rows, matched = join([a, b], [x, {**y, "home_score": 8}])
        self.assertEqual(([r["event_id"] for r in rows], matched), (["a", "b"], 2))

    def test_postponed_doubleheaders_are_matched(self) -> None:
        void = {"home_score": None, "away_score": None, "result": None}
        priced = [{**_row("pinnacle", name, 1, 0), **void} for name in "ab"]
        results = [{**_row("retrosheet", name, 1, 0), **void} for name in "xy"]
        rows, matched = join(priced, results)
        self.assertEqual(([r["event_id"] for r in rows], matched), (["a", "b"], 2))

    def test_two_sources_may_use_the_same_event_id(self) -> None:
        priced = [_row("pinnacle", "1", 5, 2), _row("betfair", "1", 3, 4)]
        results = [_row("retrosheet", "1", 5, 2, venue="park"), _row("chadwick", "1", 3, 4, venue="dome")]
        rows, matched = join(priced, results)
        self.assertEqual((matched, {r["source"]: r["venue"] for r in rows}), (2, {"pinnacle": "park", "betfair": "dome"}))
        equal = [{**r, "home_score": 5, "away_score": 2, "result": "home"} for r in results]
        self.assertEqual(join(priced[:1], equal), join(priced[:1], equal[::-1]))

    def test_a_price_goes_when_the_sources_name_different_winners(self) -> None:
        priced, other = _row("pinnacle", "a", 5, 2), _row("retrosheet", "x", 1, 2)
        void = {**priced, "home_score": None, "away_score": None, "result": None}
        tie = {**other, "home_score": 2, "away_score": 2, "result": "draw"}
        for by in ("score", "winner"):
            for ours, theirs in ((priced, other), (void, other), (void, tie), (tie, void)):
                ((row,), matched) = join([ours], [theirs], by=by)
                self.assertEqual((matched, row["event_id"], row["result"]), (0, theirs["event_id"], theirs["result"]))
        # Dates may be a day apart only where the winner identifies the game.
        next_day = {**other, "start_utc": "2025-05-02T00:00:00Z", "local_date": "2025-05-02"}
        self.assertEqual(len(join([priced], [next_day])[0]), 2)
        self.assertEqual(len(join([priced], [next_day], by="winner")[0]), 1)

    def test_one_disputed_result_takes_one_price_and_the_one_of_its_day_first(self) -> None:
        def on(day: int, source: str, event_id: str, home_score: int):
            date = f"2025-05-0{day}"
            return _row(source, event_id, home_score, 2, start=f"{date}T00:00:00Z", local_date=date)

        for days, left in (((1, 2), ["1", "x"]), ((1, 3), ["x", "3"])):
            priced = [on(day, "a", str(day), 5) for day in days]
            for order in (priced, priced[::-1]):
                rows, _ = join(order, [on(2, "b", "x", 0)], by="winner")
                self.assertEqual([r["event_id"] for r in rows], left)

    def test_the_same_score_on_the_next_day_is_another_game(self) -> None:
        priced = [_row("pinnacle", "a", 5, 2)]
        results = [
            _row("retrosheet", "x", 6, 2, home_lead="today"),
            _row("retrosheet", "y", 5, 2, home_lead="tomorrow", start="2025-05-02T17:00:00Z", local_date="2025-05-02"),
        ]
        rows, matched = join(priced, results)
        self.assertEqual((len(rows), matched, rows[0]["home_lead"]), (2, 1, "today"))
        self.assertEqual(join(priced, results[1:])[1], 0)
        self.assertEqual(join(priced, results[1:], by="winner")[1], 1)

    def test_one_result_is_never_used_twice(self) -> None:
        priced = [_row("pinnacle", "a", 5, 2), _row("pinnacle", "b", 5, 2)]
        self.assertEqual(join(priced, [_row("retrosheet", "x", 5, 2)])[1], 1)

    def test_swapped_sides_mean_a_neutral_site(self) -> None:
        priced = _row("pinnacle", "a", 5, 2, home_lead=None)
        other = _row("retrosheet", "x", 2, 5, home_lead="valley ace", away_lead="harbour ace")
        other["home"], other["away"] = other["away"], other["home"]
        ((row,), matched) = join([priced], [other])
        self.assertEqual(matched, 1)
        self.assertTrue(row["neutral"])
        self.assertEqual((row["home_lead"], row["away_lead"]), ("harbour ace", "valley ace"))


def _soccer(source: str, day: int, home: str, away: str, score: tuple[int, int]):
    result = "home" if score[0] > score[1] else "away" if score[0] < score[1] else "draw"
    return make_game(
        sport="soccer",
        league="Premier League",
        event_id=f"{day}-{home}-{away}",
        start_utc=f"2025-05-{day:02d}T00:00:00Z",
        home=home,
        away=away,
        neutral=False,
        home_score=score[0],
        away_score=score[1],
        result=result,
        source=source,
        context={"local_date": f"2025-05-{day:02d}", "pool": "England", "tier": 1},
    )


class SoccerNameTests(unittest.TestCase):
    def _seasons(self, matches: int):
        scores = [(day % 4, day % 3) for day in range(1, matches + 1)]
        priced = [_soccer("pinnacle", d, "Wolves", "Spurs", s) for d, s in enumerate(scores, 1)]
        other = [_soccer("openfootball", d, "Wolverhampton", "Tottenham", s) for d, s in enumerate(scores, 1)]
        return priced, other

    def test_names_that_share_many_matches_are_linked(self) -> None:
        self.assertEqual(
            link_names(*self._seasons(6)),
            {("England", "Wolverhampton"): "Wolves", ("England", "Tottenham"): "Spurs"},
        )

    def test_too_few_shared_matches_are_not_linked(self) -> None:
        self.assertEqual(link_names(*self._seasons(4)), {})

    def test_evenly_split_evidence_is_not_linked(self) -> None:
        priced = [_soccer("pinnacle", d, f"Home {d % 2}", f"Away {d % 2}", (1, 0)) for d in range(1, 13)]
        other = [_soccer("openfootball", d, "Alpha", "Beta", (1, 0)) for d in range(1, 13)]
        self.assertEqual(link_names(priced, other), {})

    def test_league_name_does_not_depend_on_the_file(self) -> None:
        leagues = set()
        for title in ("Primera División de España 2015/16", "Spain Primera División 2024/25"):
            payload = {
                "name": title,
                "matches": [{"date": "2025-05-01", "team1": "A", "team2": "B", "score": {"ft": [1, 0]}}],
            }
            (game,) = parse_openfootball_league_json(
                json.dumps(payload),
                season_slug="2024-25",
                league_code="es.1",
                league_name="LaLiga",
                tz_name="Europe/Madrid",
            )
            leagues.add((game["league"], game["pool"], game["tier"]))
        self.assertEqual(leagues, {("LaLiga", "Spain", 1)})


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

    def test_neutral_site_hockey_is_kept_once(self) -> None:
        header = "game_ID,season,date,playoff,neutral,name1,name2,team1,team2,score1,score2,is_home\n"
        rows = (
            "202412310CHI,2025,2024-12-31,0,1,St. Louis Blues,Chicago Blackhawks,STL,CHI,6,2,0\n"
            "202412310CHI,2025,2024-12-31,0,1,Chicago Blackhawks,St. Louis Blues,CHI,STL,2,6,0\n"
        )
        (game,) = parse_neil_paine_nhl_csv(header + rows, seasons={2025})
        self.assertEqual((game["home"], game["home_score"], game["neutral"]), ("Chicago Blackhawks", 2, True))

    def test_unknown_context_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _row("pinnacle", "a", 5, 2, final_score="5-2")


if __name__ == "__main__":
    unittest.main()
