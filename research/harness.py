"""The backtest in plain Python: forecasts in order, market probabilities and the blend.

research/parity.py compares the engine with it. A model has two methods:

    predict(game) -> (home, draw, away)   probabilities, draw is 0 in two-way sports
    update(game)                          the same game, now with its score, its result,
                                          "predicted", the forecast made before it, and
                                          "closing", its last market probabilities

predict only ever receives facts known before the start, and never a price. A result
reaches update once it is known: `lag` hours after the start, or after the end of the
day when only the date is known.
"""
from __future__ import annotations

import datetime as dt
import heapq
import itertools
import math
from typing import Any, Iterable, Iterator

PREGAME = (
    "sport", "league", "start_utc", "time_known", "home", "away", "neutral", "local_date",
    "stage", "venue", "home_lead", "away_lead", "pool", "tier", "level", "surface",
)
AFTER = ("home_score", "away_score", "home_games", "away_games", "result")
PULL, MIN_PAST, REFIT = 400.0, 200, 30 * 86400
OUTCOMES = ("home", "draw", "away")
Game = dict[str, Any]
Probs = tuple[float, float, float]


def groups(games: Iterable[Game]) -> Iterator[list[Game]]:
    """Games that start together. A date-only game counts from midnight."""
    ordered = sorted(games, key=lambda g: (g["start_utc"], g["event_id"], g["source"]))
    for _, group in itertools.groupby(ordered, key=lambda g: g["start_utc"]):
        yield list(group)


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
    """When a result may be used: `lag` seconds after the latest possible start."""
    day = 86400 if game.get("time_known", True) is False else 0
    return seconds(game) + day + lag


def walk(model: Any, games: Iterable[Game], *, lag_hours: float = 0) -> list[tuple[Game, Probs]]:
    """Predict every finished game in order. The model learns each result once it is known."""
    predictions = []
    waiting: list[tuple[float, int, Game]] = []
    for group in groups(games):
        now = seconds(group[0])
        while waiting and waiting[0][0] <= now:
            model.update(heapq.heappop(waiting)[2])
        forecasts = []
        finished = [g for g in group if g["result"] is not None]
        for game in finished:
            probs = tuple(float(p) for p in model.predict(pregame(game)))
            if len(probs) != 3 or min(probs) < 0 or not math.isclose(sum(probs), 1, abs_tol=1e-9):
                raise ValueError(f"bad probabilities {probs} for {game['event_id']}")
            if game["sport"] != "soccer" and probs[1] != 0:
                raise ValueError("draw probability must be zero outside soccer")
            forecasts.append((game, probs))
        for count, (game, probs) in enumerate(forecasts, len(predictions)):
            learned = {**settled(game, pregame(game)), "predicted": probs}
            heapq.heappush(waiting, (available(game, lag_hours * 3600), count, learned))
        predictions += forecasts
    return predictions


def market(game: Game) -> Probs | None:
    """Market probabilities with the margin removed in proportion.

    With a draw price a two-way sport is quoted on regular time, which is another bet.
    """
    home, draw, away = (game.get(f"odds_{o}") for o in OUTCOMES)
    if home is None or away is None or (draw is None) == (game["sport"] == "soccer"):
        return None
    inverse = [1 / p if p else 0.0 for p in (home, draw, away)]
    return tuple(i / sum(inverse) for i in inverse)


def pool(own: Probs, other: Probs, a: float, b: float) -> Probs:
    """Weighted geometric mean: a = 0, b = 1 returns `other` unchanged."""
    logs = [a * math.log(max(p, 1e-12)) + b * math.log(max(q, 1e-12)) if q else -math.inf for p, q in zip(own, other)]
    top = max(logs)
    weights = [math.exp(v - top) for v in logs]
    return tuple(w / sum(weights) for w in weights)


def fit_pool(rows: list[tuple[int, Probs, Probs]], *, free_a: bool = True) -> tuple[float, float]:
    """Best a and b for past games (outcome, model, market), pulled towards 0 and 1.

    PULL equals a prior spread of 0.05 on each weight: a closing market is nearly
    right, so a larger correction needs thousands of games behind it.
    """
    a, b = 0.0, 1.0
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

    Weights are refitted every 30 days, on fixed dates, with the results known by then.
    The recalibrated market uses the same fit without the model, so the blend beating it
    is what the model itself contributes.
    """
    result, past = [], []
    waiting: list[tuple[float, int, tuple[int, Probs, Probs]]] = []
    weights, alone, period = (0.0, 1.0), (0.0, 1.0), None
    for game, own in rows:
        other = market(game)
        if other is None or not scored(game):
            continue
        if period != seconds(game) // REFIT:
            period = seconds(game) // REFIT
            while waiting and waiting[0][0] <= period * REFIT:
                past.append(heapq.heappop(waiting)[2])
            if len(past) >= MIN_PAST:
                weights = fit_pool(past)
                alone = fit_pool(past, free_a=False)
        ready = available(game, lag_hours * 3600)
        heapq.heappush(waiting, (ready, len(result), (OUTCOMES.index(game["result"]), own, other)))
        result.append((game, own, other, pool(own, other, *alone), pool(own, other, *weights)))
    return result


def scored(game: Game) -> bool:
    """A tie in a two-way sport returns the stake, so it has no score."""
    return game["result"] != "draw" or game["sport"] == "soccer"
