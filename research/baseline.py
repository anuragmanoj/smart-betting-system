"""The engine's first Elo model with its untuned starting values."""
from __future__ import annotations

import datetime as dt
import math

# K factor and home advantage in Elo points
DEFAULTS = {
    "soccer": (20, 60), "basketball": (20, 65), "american_football": (32, 55),
    "ice_hockey": (16, 35), "baseball": (8, 25), "tennis": (24, 0), "cricket": (20, 40),
}


class Model:
    def __init__(self, gap_days: int = 90, regression: float = 0.25) -> None:
        self.gap_days, self.regression = gap_days, regression
        self.ratings: dict[tuple[str, str], tuple[float, int]] = {}

    def _rating(self, game, side):
        day = dt.date.fromisoformat(game["start_utc"][:10]).toordinal()
        value, last = self.ratings.get((game["league"], game[side]), (0.0, day))
        return (value * (1 - self.regression) if day - last >= self.gap_days else value), day

    def predict(self, game):
        _, advantage = DEFAULTS[game["sport"]]
        difference = self._rating(game, "home")[0] - self._rating(game, "away")[0]
        difference += 0 if game["neutral"] else advantage
        p = 1 / (1 + 10 ** (-difference / 400))
        draw = 2 / 3 * math.sqrt(p * (1 - p)) if game["sport"] == "soccer" else 0
        return p / (1 + draw), draw / (1 + draw), (1 - p) / (1 + draw)

    def update(self, game):
        home, draw, _ = game["predicted"]
        actual = {"home": 1, "draw": 0.5, "away": 0}[game["result"]]
        delta = DEFAULTS[game["sport"]][0] * (actual - home - draw / 2)
        for side, change in (("home", delta), ("away", -delta)):
            value, day = self._rating(game, side)
            self.ratings[game["league"], game[side]] = (value + change, day)
