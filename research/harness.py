"""Walk-forward test bench for rating models.

A model is a class named Model with two methods:

    predict(game) -> (home, draw, away)   probabilities, draw is 0 in two-way sports
    update(game)                          the same game, now with its score, its result,
                                          "predicted", the forecast made before it, and
                                          "closing", its last market probabilities

predict only ever receives facts known before the start, and never a price. Games that start together, or on the same UTC date when any start time
that day is unknown, are all predicted before any of them reaches update.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import importlib.util
import json
import math
import random
from typing import Any, Iterable, Iterator

PREGAME = (
    "sport", "league", "start_utc", "time_known", "home", "away", "neutral", "local_date",
    "stage", "venue", "home_lead", "away_lead", "pool", "tier", "level", "surface",
)
AFTER = ("home_score", "away_score", "home_games", "away_games", "result")
PULL, MIN_PAST, REFIT_DAYS = 400.0, 200, 30
OUTCOMES = ("home", "draw", "away")
Game = dict[str, Any]
Probs = tuple[float, float, float]


def groups(games: Iterable[Game]) -> Iterator[list[Game]]:
    """Chronological groups whose results must stay hidden from each other."""
    days: dict[str, list[Game]] = {}
    for game in sorted(games, key=lambda g: (g["start_utc"], g["event_id"], g["source"])):
        days.setdefault(game["start_utc"][:10], []).append(game)
    for day in days.values():
        if any(g.get("time_known", True) is False for g in day):
            yield day
            continue
        starts: dict[str, list[Game]] = {}
        for game in day:
            starts.setdefault(game["start_utc"], []).append(game)
        yield from starts.values()


def pregame(game: Game) -> Game:
    view = {name: game[name] for name in PREGAME if name in game}
    view.setdefault("time_known", True)
    return view


def settled(game: Game, before: Game) -> Game:
    """What a model may learn once the game is over."""
    closing = market(game) or market({**game, **{f"odds_{o}": game.get(f"open_{o}") for o in OUTCOMES}})
    return {**before, **{k: game[k] for k in AFTER if k in game}, "closing": closing}


def seconds(game: Game) -> float:
    return dt.datetime.fromisoformat(game["start_utc"]).timestamp()


def available(game: Game, lag: float) -> float:
    """When a result may be used: `lag` seconds after the start, or the next UTC day."""
    if game.get("time_known", True) is False:
        return seconds(game) + 86400
    return seconds(game) + lag


def walk(model: Any, games: Iterable[Game], *, lag_hours: float = 0) -> list[tuple[Game, Probs]]:
    """Predict every finished game in order, then let the model learn from it.

    With a lag, a result stays hidden until that many hours after its game began.
    Results are always learned in the order the games were predicted.
    """
    predictions = []
    waiting: collections.deque[tuple[float, Game]] = collections.deque()
    for group in groups(games):
        now = min(seconds(g) for g in group)
        while waiting and waiting[0][0] <= now:
            model.update(waiting.popleft()[1])
        forecasts = []
        finished = [g for g in group if g["result"] is not None]
        for game in finished:
            probs = tuple(float(p) for p in model.predict(pregame(game)))
            if len(probs) != 3 or min(probs) < 0 or not math.isclose(sum(probs), 1, abs_tol=1e-9):
                raise ValueError(f"bad probabilities {probs} for {game['event_id']}")
            if game["sport"] != "soccer" and probs[1] != 0:
                raise ValueError("draw probability must be zero outside soccer")
            forecasts.append((game, probs))
        for game, probs in forecasts:
            learned = {**settled(game, pregame(game)), "predicted": probs}
            if lag_hours:
                waiting.append((available(game, lag_hours * 3600), learned))
            else:
                model.update(learned)
        predictions += forecasts
    return predictions


def market(game: Game) -> Probs | None:
    """Market probabilities with the margin removed in proportion."""
    prices = [game.get(f"odds_{o}") for o in OUTCOMES]
    if game["sport"] != "soccer":
        prices[1] = None
    if None in (prices[0], prices[2]) or (game["sport"] == "soccer" and prices[1] is None):
        return None
    inverse = [1 / p if p else 0.0 for p in prices]
    return tuple(i / sum(inverse) for i in inverse)


def pool(own: Probs, other: Probs, a: float, b: float) -> Probs:
    """Weighted geometric mean: a = 0, b = 1 returns `other` unchanged."""
    logs = [a * math.log(max(p, 1e-12)) + b * math.log(max(q, 1e-12)) if q else -math.inf for p, q in zip(own, other)]
    top = max(logs)
    weights = [math.exp(v - top) for v in logs]
    return tuple(w / sum(weights) for w in weights)


def fit_pool(rows: list[tuple[int, Probs, Probs]], a: float, b: float, *, free_a: bool = True) -> tuple[float, float]:
    """Best a and b for past games (outcome, model, market), pulled towards 0 and 1.

    PULL equals a prior spread of 0.05 on each weight: a closing market is nearly
    right, so a larger correction needs thousands of games behind it.
    """
    for _ in range(20):
        gradient, hessian = [PULL * a, PULL * (b - 1)], [PULL, 0.0, PULL]
        for outcome, own, other in rows:
            probs = pool(own, other, a, b)
            x = [math.log(max(p, 1e-12)) for p in own]
            y = [math.log(max(q, 1e-12)) for q in other]
            mean_x = sum(w * v for w, v in zip(probs, x))
            mean_y = sum(w * v for w, v in zip(probs, y))
            gradient[0] += mean_x - x[outcome]
            gradient[1] += mean_y - y[outcome]
            hessian[0] += sum(w * v * v for w, v in zip(probs, x)) - mean_x**2
            hessian[1] += sum(w * v * u for w, v, u in zip(probs, x, y)) - mean_x * mean_y
            hessian[2] += sum(w * u * u for w, u in zip(probs, y)) - mean_y**2
        if free_a:
            det = hessian[0] * hessian[2] - hessian[1] ** 2
            step_a = (hessian[2] * gradient[0] - hessian[1] * gradient[1]) / det
            step_b = (hessian[0] * gradient[1] - hessian[1] * gradient[0]) / det
        else:
            step_a, step_b = 0.0, gradient[1] / hessian[2]
        a, b = a - step_a, b - step_b
        if abs(step_a) + abs(step_b) < 1e-10:
            break
    return a, b


def blend(rows: list[tuple[Game, Probs]], lag_hours: float = 0) -> list[tuple[Game, Probs, Probs, Probs, Probs]]:
    """(game, model, market, recalibrated market, blend) for each priced, scored game.

    Refits use only earlier games whose results were available by UTC midnight,
    in prediction order. The recalibrated market uses the same fit without the model, so
    the blend beating it is what the model itself contributes.
    """
    result, past = [], []
    waiting = collections.deque()
    weights, alone, next_fit = (0.0, 1.0), (0.0, 1.0), -math.inf
    by_day: dict[str, list] = {}
    for game, own in rows:
        other = market(game)
        if other is not None and scored(game):
            by_day.setdefault(game["start_utc"][:10], []).append((game, own, other))
    for day in sorted(by_day):
        today = dt.date.fromisoformat(day).toordinal()
        midnight = dt.datetime.fromisoformat(day + "T00:00:00Z").timestamp()
        while waiting and waiting[0][0] <= midnight:
            past.append(waiting.popleft()[1])
        if len(past) >= MIN_PAST and today >= next_fit:
            weights = fit_pool(past, *weights)
            alone = fit_pool(past, *alone, free_a=False)
            next_fit = today + REFIT_DAYS
        for game, own, other in by_day[day]:
            result.append((game, own, other, pool(own, other, *alone), pool(own, other, *weights)))
            ready = available(game, lag_hours * 3600) if lag_hours else seconds(game)
            waiting.append((ready, (OUTCOMES.index(game["result"]), own, other)))
    return result


def scored(game: Game) -> bool:
    """A tie in a two-way sport returns the stake, so it has no score."""
    return game["result"] != "draw" or game["sport"] == "soccer"


def loss(game: Game, probs: Probs) -> float:
    return -math.log(max(probs[OUTCOMES.index(game["result"])], 1e-12))


def brier(game: Game, probs: Probs) -> float:
    return sum((p - (o == game["result"])) ** 2 for p, o in zip(probs, OUTCOMES))


def summary(rows: list[tuple[Game, Probs]]) -> dict[str, float | int | None]:
    rows = [(g, p) for g, p in rows if scored(g)]
    n = len(rows)
    if not n:
        return {"games": 0, "log_loss": None, "brier": None, "picked_right": None}
    return {
        "games": n,
        "log_loss": sum(loss(g, p) for g, p in rows) / n,
        "brier": sum(brier(g, p) for g, p in rows) / n,
        "picked_right": sum(OUTCOMES[p.index(max(p))] == g["result"] for g, p in rows) / n,
    }


def paired_interval(
    days: list[str], differences: list[float], *, samples: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Mean paired difference with a 95% interval, resampling whole days."""
    blocks: dict[str, list[float]] = {}
    for day, value in zip(days, differences, strict=True):
        blocks.setdefault(day, []).append(value)
    totals = [(sum(b), len(b)) for b in blocks.values()]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        picks = rng.choices(totals, k=len(totals))
        means.append(sum(t for t, _ in picks) / sum(n for _, n in picks))
    means.sort()
    mean = sum(differences) / len(differences)
    return mean, means[samples // 40], means[samples - 1 - samples // 40]


def load_model(path: str, params: dict[str, Any]) -> Any:
    spec = importlib.util.spec_from_file_location("candidate", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model(**params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--params", default="{}", help="JSON keyword arguments for Model")
    parser.add_argument("--against", help="a second model file to compare with on the same games")
    parser.add_argument("--from", dest="start", default="0000", help="first UTC date to score")
    parser.add_argument("--to", dest="end", default="9999", help="last UTC date to score")
    parser.add_argument("--by-year", action="store_true")
    args = parser.parse_args()

    with open(args.games, encoding="utf-8") as handle:
        games = json.load(handle)["games"]

    def score(path: str, params: dict[str, Any]) -> list[tuple[Game, Probs]]:
        rows = walk(load_model(path, params), games)
        return [(g, p) for g, p in rows if args.start <= g["start_utc"][:10] <= args.end]

    rows = score(args.model, json.loads(args.params))
    print(json.dumps({"model": summary(rows)}))
    if args.by_year:
        for year in sorted({g["start_utc"][:4] for g, _ in rows}):
            print(year, json.dumps(summary([r for r in rows if r[0]["start_utc"][:4] == year])))
    if args.against:
        other = score(args.against, {})
        print(json.dumps({"against": summary(other)}))
        pairs = [(g, p, q) for (g, p), (_, q) in zip(rows, other, strict=True) if scored(g)]
        mean, low, high = paired_interval(
            [g["start_utc"][:10] for g, _, _ in pairs],
            [loss(g, p) - loss(g, q) for g, p, q in pairs],
        )
        print(f"log loss difference {mean:+.5f}, 95% interval {low:+.5f} to {high:+.5f} (negative is better)")


if __name__ == "__main__":
    main()
