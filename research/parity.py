"""Compare the release backtest with the Python reference on a single-sport tuning file."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

from filter import Model, START
import harness

BINARY = Path(__file__).resolve().parents[1] / "target" / "release" / "smart-betting-system"


# Switch on the parts that the starting settings leave out.
EXTRA = {"price": [0.3, 1.1], "activity": [0.1, 45]}


def key(game: dict) -> tuple[str, str]:
    return game["source"], game["event_id"]


def difference(expected: harness.Probs, actual: dict) -> float:
    errors = [abs(p - actual[o]) for p, o in zip(expected, harness.OUTCOMES, strict=True)]
    if not all(map(math.isfinite, errors)):
        raise ValueError("non-finite probability")
    return max(errors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    games = json.loads(args.file.read_text(encoding="utf-8"))["games"]
    (sport,) = {g["sport"] for g in games}
    date_only = all(g.get("time_known", True) is False for g in games)
    previous, paired = [], {}
    failed = False
    for lag in (0, 5):
        rows = harness.walk(Model(**START[sport], **EXTRA), games, lag_hours=lag)
        if not rows:
            raise ValueError("no finished games to compare")
        # Date-only schedules can produce identical inputs to every expensive refit.
        if not date_only or rows != previous:
            paired = {
                key(g): (market, recal, blend)
                for g, _, market, recal, blend in harness.blend(rows, lag_hours=lag)
            }
            previous = rows

        config = dict(
            model="ratings", ratings={sport: EXTRA}, report_blend=True, include_predictions=True, result_lag_hours=lag
        )
        payload = json.dumps({"games": games, "config": config}, separators=(",", ":"), ensure_ascii=False)
        start = time.perf_counter()
        output = subprocess.check_output([BINARY, "backtest"], input=payload.encode())
        elapsed = time.perf_counter() - start
        predictions = json.loads(output)["predictions"]
        maxima = dict(model=0.0)
        for (game, own), prediction in zip(rows, predictions, strict=True):
            if key(game) != key(prediction):
                raise ValueError(f"expected {key(game)}, got {key(prediction)}")
            maxima["model"] = max(maxima["model"], difference(own, prediction["probs"]))
            if key(game) in paired:
                for name, probs in zip(("market", "recalibrated", "blend"), paired[key(game)], strict=True):
                    maxima[name] = max(maxima.get(name, 0.0), difference(probs, prediction[name]))
            elif harness.market(game) is None and any(k in prediction for k in ("market", "recalibrated", "blend")):
                raise ValueError(f"unexpected market forecast for {key(game)}")
        errors = " ".join(f"{name}={value:.6g}" for name, value in maxima.items())
        if not paired:
            errors += " recalibrated=n/a blend=n/a"
        print(f"{sport} lag={lag} games={len(rows)} paired={len(paired)} "
              f"max_abs {errors} rust={elapsed:.3f}s", flush=True)
        failed |= max(maxima.values()) > 1e-9
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
