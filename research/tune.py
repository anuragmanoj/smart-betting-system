"""Search settings for the shared rating model on tuning data only.

Settings are changed one at a time and kept only when they improve log loss in the
fit years. The check years, the last part of the tuning file, are never used by the
search: they show whether the gain was real. Test games are not in the file at all.

    python3 research/tune.py soccer --data lab/data/soccer.json --out soccer.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
from typing import Any

import filter as model
import harness

# First check day. The search only sees games before it.
CHECK_FROM = {
    "american_football": "2012-08-01",
    "basketball": "2009-08-01",
    "ice_hockey": "2009-08-01",
    "baseball": "2010-01-01",
    "soccer": "2009-07-01",
    "tennis": "2023-01-01",
    "cricket": "2016-01-01",
}
MAIN_TOUR = {"grand_slam", "masters", "tour"}
OPTIONAL = {
    "american_football": {"team_home": (1.0, 0.0, 1.0), "league_home": (0.5, 0.0005, 1.0), "rested": (12, 0.5)},
    "basketball": {"team_home": (1.0, 0.001, 0.9), "league_home": (0.5, 0.0005, 1.0)},
    "ice_hockey": {"team_home": (0.1, 0.00001, 0.9), "league_home": (0.05, 0.000005, 1.0)},
    "baseball": {"team_home": (0.1, 0.00001, 0.9), "league_home": (0.05, 0.000005, 1.0)},
    "soccer": {"team_home": (0.15, 0.00005, 0.9), "league_home": (0.1, 0.00002, 1.0)},
    "tennis": {},
    "cricket": {"team_home": (8.0, 0.0, 1.0), "win_bonus": 10.0},
}


def target(game: dict[str, Any]) -> bool:
    """Games that count: every scored game, but only the main tour in tennis."""
    return harness.scored(game) and (game["sport"] != "tennis" or game.get("level") in MAIN_TOUR)


def prepare(path: str) -> list[list[tuple[dict, dict, dict]]]:
    with open(path, encoding="utf-8") as handle:
        games = json.load(handle)["games"]
    prepared = []
    for group in harness.groups(games):
        rows = []
        for game in group:
            before = harness.pregame(game)
            rows.append((game, before, harness.settled(game, before)))
        prepared.append(rows)
    return prepared


def losses(settings: dict[str, Any]) -> list[tuple[str, float]]:
    """(date, log loss) for each target game, predicted before its group is learned."""
    rating = model.Model(**settings)
    scores = []
    for group in GROUPS:
        for game, before, _ in group:
            if game[TARGET]:
                scores.append((before["start_utc"][:10], harness.loss(game, rating.predict(before))))
        for _, _, after in group:
            rating.update(after)
    return scores


def fit_loss(settings: dict[str, Any]) -> float:
    try:
        rows = [s for d, s in losses(settings) if WARM <= d < CHECK]
    except (ValueError, OverflowError, ZeroDivisionError):
        return math.inf
    return sum(rows) / len(rows)


def paths(settings: dict[str, Any]) -> list[tuple[Any, ...]]:
    found = []
    for name, value in settings.items():
        if name == "break_days":
            continue
        if isinstance(value, dict):
            found += [(name, k) for k in value]
        elif isinstance(value, (tuple, list)):
            found += [(name, i) for i, v in enumerate(value) if isinstance(v, float) and any(value)]
        else:
            found.append((name,))
    return found


def moved(settings: dict[str, Any], path: tuple[Any, ...], step: float) -> dict[str, Any]:
    new = copy.deepcopy(settings)
    if len(path) == 1:
        new[path[0]] = new[path[0]] * step
        return new
    box = new[path[0]] if isinstance(new[path[0]], dict) else list(new[path[0]])
    value = box[path[1]] * step
    # The third number of a strength is the share kept after a break.
    if isinstance(box, list) and len(box) == 3 and path[1] == 2:
        value = min(value, 1.0)
    box[path[1]] = value
    new[path[0]] = box if isinstance(box, dict) else tuple(box)
    return new


def search(settings: dict[str, Any], pool: Any, log: Any) -> dict[str, Any]:
    best = fit_loss(settings)
    size = 1.5
    while size > 1.04:
        improved = False
        order = paths(settings)
        trials = [(p, moved(settings, p, s)) for p in order for s in (size, 1 / size)]
        scores = pool.map(fit_loss, [t for _, t in trials], chunksize=1)
        # Apply every helpful change, best first, but keep each only if it still helps.
        ranked = sorted((s, i) for i, s in enumerate(scores) if s < best - 1e-6)
        used = set()
        for score, i in ranked[:6]:
            path = trials[i][0]
            if path in used:
                continue
            step = size if i % 2 == 0 else 1 / size
            trial = moved(settings, path, step)
            score = fit_loss(trial) if used else score
            if score < best - 1e-6:
                settings, best, improved = trial, score, True
                used.add(path)
        log(f"step {size:.3f} fit loss {best:.5f} changed {len(used)}")
        if not improved:
            size = math.sqrt(size)
    return settings


def main() -> None:
    global GROUPS, WARM, CHECK, TARGET
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sport", choices=sorted(CHECK_FROM))
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()

    TARGET, CHECK = "_target", CHECK_FROM[args.sport]
    GROUPS = prepare(args.data)
    flat = [game for group in GROUPS for game, _, _ in group]
    for game in flat:
        game[TARGET] = target(game)
    dates = [g["start_utc"][:10] for g in flat if g[TARGET]]
    WARM = dates[len(dates) // 6]

    def log(text: str) -> None:
        print(f"{args.sport}: {text}", flush=True)

    start = model.START[args.sport]
    with multiprocessing.get_context("fork").Pool(args.processes) as pool:
        tuned = search(start, pool, log)
        # Each optional part has to earn its place on the fit years.
        for name, value in OPTIONAL[args.sport].items():
            trial = search({**tuned, name: value}, pool, log)
            gain = fit_loss(tuned) - fit_loss(trial)
            log(f"optional {name}: fit gain {gain:+.5f}")
            if gain > 0.0002:
                tuned = trial
    first, last = losses(start), losses(tuned)
    check = [(d, b - a) for (d, a), (_, b) in zip(first, last, strict=True) if d >= CHECK]
    mean, low, high = harness.paired_interval([d for d, _ in check], [v for _, v in check], samples=1000)
    log(f"check years: tuned minus rough {mean:+.5f} [{low:+.5f}, {high:+.5f}] on {len(check)} games")
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(tuned, handle, indent=1)
    log(json.dumps(tuned))


if __name__ == "__main__":
    main()
