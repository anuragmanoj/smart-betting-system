"""Score the frozen engine on the hidden games, once.

    python3 research/evaluate.py --data DIR --out results.json [--rehearse] [test ...]

DIR holds `<sport>.json` as written by research/datasets.py. The engine makes every
forecast and every virtual bet with its built-in settings. This script compares them
the way ADR-013 fixed before the run. --rehearse scores the last tuning years
instead, from a folder without hidden games. The settings have seen those years, so a
rehearsal only finds mistakes here.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any

ENGINE = Path(__file__).resolve().parent.parent / "target/release/smart-betting-system"
# name: (sport, tennis levels, first day of a rehearsal)
TESTS: dict[str, tuple[str, list[str] | None, str]] = {
    "NFL": ("american_football", None, "2012-08-01"),
    "College football": ("american_football", ["college"], "2014-08-01"),
    "NBA": ("basketball", None, "2009-08-01"),
    "NHL": ("ice_hockey", None, "2009-08-01"),
    "MLB": ("baseball", None, "2010-01-01"),
    "Soccer": ("soccer", None, "2009-07-01"),
    "Cricket": ("cricket", None, "2016-01-01"),
    "Tennis main tour": ("tennis", ["tour", "masters", "grand_slam"], "2023-01-01"),
    "Tennis Challenger": ("tennis", ["challenger"], "2023-01-01"),
    "Tennis ITF": ("tennis", ["itf"], "2023-01-01"),
}
# A bet needs an expected gain of 1%. Above 5% the price is more likely a mistake than
# a gift. A result may be used five hours after its game began. Opening prices carry no
# time stamp, so results must then be older. The two other delays show how much that
# choice matters.
RULES = {"model": "ratings", "bet_with": "blend", "min_edge": 0.01, "max_edge": 0.05, "result_lag_hours": 5}
OPENING = {f"opening, {hours} h": {"bet_at": "open", "result_lag_hours": hours} for hours in (36, 5, 84)}
MAIN_OPENING = "opening, 36 h"
SAMPLES = 4000
MIN_DAYS = 20  # Fewer days say too little about how much a mean can move.
SUSPECT = math.log(20)  # Ratings and price differ by a factor of 20 in the odds.
# A sport can have several tests. This one has its own file.
FILES = {"College football": "college_football"}
Row = tuple[dict[str, Any], dict[str, Any]]


def resample(days: list[str], values: list[float]) -> dict[str, Any]:
    """Mean, 95% interval and two-sided p-value against zero, drawing whole days."""
    blocks: dict[str, tuple[float, int]] = {}
    for day, value in zip(days, values, strict=True):
        total, count = blocks.get(day, (0.0, 0))
        blocks[day] = total + value, count + 1
    rng, totals, means = random.Random(7), list(blocks.values()), []
    if len(totals) < MIN_DAYS:
        return {"count": len(values), "mean": sum(values) / max(len(values), 1), "ci95": None, "p": 1.0}
    for _ in range(SAMPLES):
        picks = rng.choices(totals, k=len(totals))
        means.append(sum(t for t, _ in picks) / sum(n for _, n in picks))
    means.sort()
    tail = min(sum(m <= 0 for m in means), sum(m >= 0 for m in means))
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "ci95": [means[SAMPLES // 40], means[-1 - SAMPLES // 40]],
        "p": min(1.0, 2 * (tail + 1) / (SAMPLES + 1)),
    }


def holm(results: list[dict[str, Any]]) -> None:
    """Add p-values corrected for asking the same question several times."""
    highest = 0.0
    for rank, result in enumerate(sorted(results, key=lambda r: r["p"])):
        highest = max(highest, min(1.0, (len(results) - rank) * result["p"]))
        result["p_holm"] = highest


def loss(probs: dict[str, float], result: str) -> float:
    return -math.log(max(probs[result], 1e-12))


def compare(rows: list[Row], a: str, b: str) -> dict[str, Any]:
    """Log loss of forecast `a` minus that of `b`. Below zero, `a` is better."""
    gaps = [loss(p[a], g["result"]) - loss(p[b], g["result"]) for g, p in rows]
    years: dict[str, list[float]] = {}
    for (game, _), gap in zip(rows, gaps, strict=True):
        years.setdefault(game["start_utc"][:4], []).append(gap)
    by_year = {year: [len(v), sum(v) / len(v)] for year, v in sorted(years.items())}
    return resample([g["start_utc"][:10] for g, _ in rows], gaps) | {"by_year": by_year}


def log_losses(rows: list[Row], names: tuple[str, ...]) -> dict[str, float]:
    return {n: sum(loss(p[n], g["result"]) for g, p in rows) / len(rows) for n in names}


def trusted(p: dict[str, Any]) -> bool:
    """Whether the price is near enough to the ratings to belong to this game and side."""

    def log_odds(chance: float) -> float:
        return math.log(max(chance, 1e-12) / max(1 - chance, 1e-12))

    return all(abs(log_odds(p["model"][o]) - log_odds(q)) <= SUSPECT for o, q in p["market"].items() if q)


def opening_bets(rows: list[Row]) -> list[tuple[str, float]]:
    """Day and profit of each one-unit bet on a two-way market at opening prices."""
    bets = []
    for game, p in rows:
        if "blend" in p and game.get("odds_kind") != "fair":
            side = max(("home", "away"), key=lambda s: p["blend"][s] * game[f"open_{s}"])
            price = game[f"open_{side}"]
            if 1 + RULES["min_edge"] <= p["blend"][side] * price <= 1 + RULES["max_edge"]:
                bets.append((game["start_utc"][:10], price - 1 if game["result"] == side else -1.0))
    return bets


def evaluate(name: str, folder: Path, rehearse: bool) -> dict[str, Any]:
    sport, levels, first_day = TESTS[name]
    data = json.loads((folder / f"{FILES.get(name, sport)}.json").read_text(encoding="utf-8"))
    games = [{k: v for k, v in g.items() if v is not None or k == "result"} for g in data["games"]]
    if rehearse and any(max(g["start_utc"][:10], g.get("local_date", "")) >= data["score_from"] for g in games):
        raise ValueError(f"{name}: a rehearsal must not read hidden games, and {folder} holds some")
    by_id = {(g["source"], g["event_id"]): g for g in games}
    text = json.dumps(games)
    rules = RULES | {"score_from": first_day if rehearse else data["score_from"], "include_predictions": True}
    if levels:
        rules["levels"] = levels

    def run(**changes: Any) -> tuple[dict[str, Any], list[Row]]:
        payload = f'{{"games":{text},"config":{json.dumps(rules | changes)}}}'
        done = subprocess.run([ENGINE, "backtest"], input=payload, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"{name}: {done.stderr[-2000:]}")
        report = json.loads(done.stdout)
        rows = [(by_id[p["source"], p["event_id"]], p | {"model": p["probs"]}) for p in report["predictions"]]
        return report["by_sport"][sport], [r for r in rows if sport == "soccer" or r[0]["result"] != "draw"]

    def bets(summary: dict[str, Any]) -> dict[str, Any]:
        bank = {k: summary[k] for k in ("bets", "profit", "roi", "max_drawdown")}
        parts = {name: summary[name] for name in ("flat", "closing_value") if name in summary}
        for part in parts.values():
            if part["days"] < MIN_DAYS:
                part |= {k: None for k in ("roi_ci95", "ci95") if k in part}
        return parts | {"bank": bank}

    def view(summary: dict[str, Any], rows: list[Row]) -> dict[str, Any]:
        priced = [r for r in rows if "blend" in r[1]]
        pairs = (("blend", "market"), ("blend", "recalibrated"), ("model", "market"))
        clean = [r for r in priced if trusted(r[1])]
        return {
            "log_loss": log_losses(priced, ("model", "market", "recalibrated", "blend")),
            "weights": summary["blend_weights"],
            **{f"{a}_vs_{b}": compare(priced, a, b) for a, b in pairs},
            "without_suspect_prices": {f"{a}_vs_{b}": compare(clean, a, b) for a, b in pairs[:2]},
            "bets": bets(summary),
        }

    summary, rows = run()
    first = {(p["source"], p["event_id"]): p["probs"] for _, p in run(model="elo", bet_with="model")[1]}
    both = [(g, p | {"first_model": first[p["source"], p["event_id"]]}) for g, p in rows]
    if len(first) != len(both):
        raise RuntimeError(f"{name}: the two models were scored on different games")
    result: dict[str, Any] = {
        "days": [min(g["start_utc"][:10] for g, _ in rows), max(g["start_utc"][:10] for g, _ in rows)],
        "log_loss": log_losses(both, ("model", "first_model")),
        "model_vs_first": compare(both, "model", "first_model"),
        "views": {},
        "market_bets": {},
    }
    if any("blend" in p for _, p in rows):
        result["views"]["closing"] = view(summary, rows)
        result["market_bets"]["closing"] = bets(run(bet_with="market")[0])
    if any("best_home" in g for g, _ in rows):
        result["best_price"] = bets(run(bet_at="best")[0])
        result["market_bets"]["best_price"] = bets(run(bet_at="best", bet_with="market")[0])
    if any("open_home" in g for g, _ in rows):
        for title, changes in OPENING.items():
            summary, rows = run(**changes)
            if not any("blend" in p for _, p in rows):
                continue
            result["views"][title] = view(summary, rows)
            mine, flat = opening_bets(rows), summary["flat"]
            if len(mine) != flat["bets"] or abs(sum(p for _, p in mine) - flat["bets"] * (flat["roi"] or 0)) > 1e-6:
                raise RuntimeError(f"{name}: the engine placed other bets than this script expects")
            result["views"][title]["profits"] = mine
    return result


def show(label: str, r: dict[str, Any], unit: float = 1.0) -> str:
    spread = " [{:+.5f}, {:+.5f}]".format(*(x * unit for x in r["ci95"])) if r["ci95"] else " (too few days)"
    p = f" p {r['p_holm']:.3f}" if "p_holm" in r else ""
    return f"{label} {r['mean'] * unit:+.5f}{spread}{p}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", nargs="*", help=", ".join(TESTS))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehearse", action="store_true")
    args = parser.parse_args()
    if unknown := set(args.tests) - set(TESTS):
        parser.error(f"unknown test: {', '.join(sorted(unknown))}")
    if args.out.exists():
        parser.error(f"{args.out} exists. Hidden games are scored only once, and no report is overwritten")
    # The tennis file needs about 2 GB per run, so three at a time.
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        jobs = {t: pool.submit(evaluate, t, args.data, args.rehearse) for t in args.tests or TESTS}
        tests = {t: job.result() for t, job in jobs.items()}

    main_views = [r["views"][v] for r in tests.values() for v in ("closing", MAIN_OPENING) if v in r["views"]]
    for question in ("blend_vs_market", "blend_vs_recalibrated"):
        holm([v[question] for v in main_views])
    pooled = {}
    for title in OPENING:
        profits = [bet for r in tests.values() if title in r["views"] for bet in r["views"][title].pop("profits")]
        if profits:
            pooled[title] = resample([day for day, _ in profits], [profit for _, profit in profits])
    report = {"rehearsal": args.rehearse, "rules": RULES, "tests": tests, "opening_bets_of_all_tests": pooled}
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=1) + "\n")

    for name, r in tests.items():
        losses = r["log_loss"]
        print(f"{name}: {r['model_vs_first']['count']} games, {' to '.join(r['days'])}")
        print(f"  new model {losses['model']:.4f}, first model {losses['first_model']:.4f}, {show('gap', r['model_vs_first'])}")
        for title, v in r["views"].items():
            numbers = ", ".join(f"{k} {x:.4f}" for k, x in v["log_loss"].items())
            print(f"  {title}: {v['blend_vs_market']['count']} priced, {numbers}")
            print(f"    blend minus {show('market', v['blend_vs_market'])}, minus {show('recalibrated', v['blend_vs_recalibrated'])}")
            clean = v["without_suspect_prices"]["blend_vs_recalibrated"]
            print(f"    without {v['blend_vs_market']['count'] - clean['count']} suspect prices: minus {show('recalibrated', clean)}")
        placed = {f"blend, {t}": v["bets"] for t, v in r["views"].items()}
        placed |= {"blend, best price": r["best_price"]} if "best_price" in r else {}
        placed |= {f"market alone, {t}": b for t, b in r["market_bets"].items()}
        for title, b in placed.items():
            if b["flat"]["bets"]:
                ci = b["flat"]["roi_ci95"]
                spread = f" [{ci[0]:+.1%}, {ci[1]:+.1%}]" if ci else ""
                print(f"  bets, {title}: {b['flat']['bets']}, return {b['flat']['roi']:+.1%}{spread}, bank 1000 -> {1000 + b['bank']['profit']:.0f}")
    for title, r in pooled.items():
        print(f"Opening-price bets of all tests in this run, {title}: {r['count']}, {show('return', r)}")


if __name__ == "__main__":
    main()
