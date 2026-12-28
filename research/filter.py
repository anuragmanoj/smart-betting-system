"""One rating model for every sport: strengths with a known uncertainty.

Each side of a game is a sum of strengths: the team, its named starter, the
player on this surface, the league's home advantage and so on. A strength has a
mean and a variance, both in units of the (compressed) score margin. The less we
know about a strength, the more a result moves it. The closing price of a finished
game is a second look at the same margin, usually a sharper one. Between games a strength
becomes less certain, and after a long break it also slides back to its start.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

Game = dict[str, Any]
# kind of strength: (spread at the start, extra variance per day, share kept after a break)
Kind = tuple[float, float, float]


def chance(x: float) -> float:
    """Logistic curve with the same spread as a standard normal one."""
    return 1 / (1 + math.exp(-math.pi / math.sqrt(3) * x))


class Model:
    def __init__(
        self,
        *,
        noise: float,
        team: Kind,
        home: float = 0.0,
        league_home: Kind = (0.0, 0.0, 1.0),
        team_home: Kind = (0.0, 0.0, 1.0),
        lead: Kind = (0.0, 0.0, 1.0),
        surface: Kind = (0.0, 0.0, 1.0),
        power: float = 1.0,
        win_bonus: float = 0.0,
        draw_band: float = 0.0,
        tired: float = 0.0,
        rested: tuple[int, float] = (0, 0.0),
        playoff_scale: float = 1.0,
        slam_scale: float = 1.0,
        tier_gap: float = 0.0,
        level_start: dict[str, float] | None = None,
        break_days: int = 60,
        price: tuple[float, float] = (0.0, 1.0),
        activity: tuple[float, float] = (0.0, 45.0),
    ) -> None:
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.level_start = level_start or {}
        # (kind, pool, name) -> [mean, variance, day of last game, start mean]
        self.state: dict[tuple[str, str, str], list[float]] = {}
        self.last_played: dict[tuple[str, str], int] = {}
        # (pool, name) -> (fading count of recent games, day of the last one)
        self.recent: dict[tuple[str, str], tuple[float, int]] = {}

    def _parts(self, game: Game) -> list[tuple[int, Kind, tuple[str, str, str], float]]:
        """Every strength in this game: (sign, kind settings, key, start mean)."""
        pool = game.get("pool", game["league"])
        start = -self.tier_gap * (game.get("tier", 1) - 1) + self.level_start.get(game.get("level", ""), 0.0)
        parts = []
        for sign, side in ((1, "home"), (-1, "away")):
            name = game[side]
            parts.append((sign, self.team, ("team", pool, name), start))
            if self.lead[0] and f"{side}_lead" in game:
                parts.append((sign, self.lead, ("lead", pool, game[f"{side}_lead"]), 0.0))
            if self.surface[0] and "surface" in game:
                parts.append((sign, self.surface, (game["surface"].split()[-1], pool, name), 0.0))
        if not game["neutral"]:
            parts.append((1, self.league_home, ("home", game["league"], ""), self.home))
            if self.team_home[0]:
                parts.append((1, self.team_home, ("home", pool, game["home"]), 0.0))
        return parts

    def _now(self, kind: Kind, key: tuple[str, str, str], start: float, day: int) -> tuple[float, float, float]:
        spread, drift, kept = kind
        found = self.state.get(key)
        if found is None:
            return start, spread * spread, start
        mean, variance, last, start = found
        away = max(day - last, 0)  # local dates can run backwards across time zones
        if away >= self.break_days:
            mean = start + kept * (mean - start)
            variance = kept * kept * variance + (1 - kept * kept) * spread * spread
        return mean, min(variance + drift * away, max(spread * spread, variance)), start

    def _recent(self, who: tuple[str, str], day: int) -> float:
        count, last = self.recent.get(who, (0.0, day))
        return count * math.exp(-max(day - last, 0) / self.activity[1])

    def _expected(self, game: Game, day: int):
        now = [(sign, key, *self._now(kind, key, start, day)) for sign, kind, key, start in self._parts(game)]
        margin = sum(sign * mean for sign, _, mean, _, _ in now)
        pool = game.get("pool", game["league"])
        for sign, side in ((1, "home"), (-1, "away")):
            off = day - self.last_played.get((pool, game[side]), day - 7)
            if off <= 1:
                margin -= sign * self.tired
            elif self.rested[0] and off >= self.rested[0] and off < self.break_days:
                margin += sign * self.rested[1]
            # The square root makes the first games back count most.
            margin += sign * self.activity[0] * math.sqrt(self._recent((pool, game[side]), day))
        variance = sum(v for _, _, _, v, _ in now) + self.noise * self.noise
        return now, margin, variance

    @staticmethod
    def _day(game: Game) -> int:
        return dt.date.fromisoformat(game.get("local_date", game["start_utc"][:10])).toordinal()

    def predict(self, game: Game) -> tuple[float, float, float]:
        _, margin, variance = self._expected(game, self._day(game))
        if game.get("stage") == "playoff":
            margin *= self.playoff_scale
        if game.get("level") == "grand_slam" and game["league"].startswith("ATP"):
            margin *= self.slam_scale
        spread = math.sqrt(variance)
        home = chance((margin - self.draw_band) / spread)
        away = chance((-margin - self.draw_band) / spread)
        return home, (1 - home - away if game["sport"] == "soccer" else 0.0), away

    def _observed(self, game: Game) -> float:
        won = {"home": 1, "draw": 0, "away": -1}[game["result"]]
        if "home_games" in game:
            total = game["home_games"] + game["away_games"]
            margin = (game["home_games"] - game["away_games"]) / total if total else 0.0
        elif game["home_score"] is None:
            margin = 0.0
        else:
            margin = game["home_score"] - game["away_score"]
        return math.copysign(abs(margin) ** self.power, margin) + self.win_bonus * won

    def update(self, game: Game) -> None:
        day = self._day(game)
        now, margin, _ = self._expected(game, day)
        rest = margin - sum(sign * mean for sign, _, mean, _, _ in now)
        seen = [(self._observed(game), self.noise)]
        spread, scale = self.price
        if spread and game.get("closing"):
            home, _, away = game["closing"]
            gap = math.log(home / (1 - home)) - math.log(away / (1 - away))
            # Learn from the price first: it sums up more than one result can show.
            seen.insert(0, (gap * math.sqrt(3) / (2 * math.pi) * scale * self.noise, spread))
        for observed, noise in seen:
            total = sum(own for _, _, _, own, _ in now) + noise * noise
            surprise = (observed - rest - sum(sign * mean for sign, _, mean, _, _ in now)) / total
            now = [(sign, key, mean + sign * own * surprise, own - own * own / total, start)
                   for sign, key, mean, own, start in now]
        for _, key, mean, own, start in now:
            self.state[key] = [mean, own, day, start]
        pool = game.get("pool", game["league"])
        for side in ("home", "away"):
            who = (pool, game[side])
            self.last_played[who] = day
            self.recent[who] = (self._recent(who, day) + 1, day)


# Rough starting settings, before any tuning.
START: dict[str, dict[str, Any]] = {
    "american_football": dict(noise=12.5, team=(6.0, 0.02, 0.6), home=2.5, lead=(4.0, 0.002, 0.95), break_days=100),
    "basketball": dict(noise=11.5, team=(5.0, 0.03, 0.7), home=3.0, tired=1.5),
    "ice_hockey": dict(noise=2.3, team=(0.4, 0.0003, 0.7), home=0.25, tired=0.2),
    "baseball": dict(noise=4.3, team=(0.6, 0.0005, 0.6), home=0.15, lead=(0.7, 0.0005, 0.9)),
    "soccer": dict(noise=1.55, team=(0.5, 0.0003, 0.8), home=0.4, draw_band=0.5, tier_gap=0.4, break_days=45),
    "tennis": dict(noise=0.75, team=(0.45, 0.0002, 1.0), surface=(0.15, 0.0001, 1.0), win_bonus=0.4, slam_scale=1.2,
                   level_start={"challenger": -0.3, "itf": -0.7}, break_days=400),
    "cricket": dict(noise=60.0, team=(25.0, 0.05, 0.8), home=8.0, break_days=120),
}
