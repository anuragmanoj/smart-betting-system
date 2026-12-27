#!/usr/bin/env python3
"""Reproducible benchmark comparing pure-Python baseline vs Rust engine.

Fixed synthetic workload:
- 1,000 historical matches across 20 teams (Dixon-Coles MLE fit)
- 500 upcoming fixtures (0..=10 1X2 probability matrix inference)
- 500 virtual bankroll simulation events (Shin/multiplicative + fractional Kelly)

Verifies 1X2 probability parity within 1e-6 and checks >= 10x speedup.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import smart_betting_adapter as adapter  # noqa: E402

MIN_TAU = 1e-12
RHO_FIT_BOUND = 0.99 - 1e-6
ETA_MIN = -8.0
ETA_MAX = 6.0


def generate_workload(
    n_teams: int = 20,
    n_matches: int = 1000,
    n_fixtures: int = 500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate deterministic historical matches, fixtures, and market odds."""
    seed = 0x51A7_2026
    mask = (1 << 64) - 1

    def next_u() -> float:
        nonlocal seed
        seed = (seed * 6364136223846793005 + 1442695040888963407) & mask
        return ((seed >> 33) & 0x7FFFFFFF) / float(1 << 31)

    def sample_pois(rate: float) -> int:
        limit = math.exp(-rate)
        k = 0
        p = 1.0
        while True:
            p *= max(next_u(), 1e-12)
            if p <= limit or k >= 8:
                return k
            k += 1

    strength = [((n_teams - 1) * 0.5 - i) * 0.045 for i in range(n_teams)]
    matches: list[dict[str, Any]] = []
    for idx in range(n_matches):
        h = idx % n_teams
        a = (h + 1 + ((idx // n_teams) % (n_teams - 1))) % n_teams
        lam = math.exp(strength[h] - strength[a] + 0.25)
        mu = math.exp(strength[a] - strength[h])
        matches.append(
            {
                "home": h,
                "away": a,
                "home_goals": sample_pois(lam),
                "away_goals": sample_pois(mu),
                "days_ago": float(n_matches - idx) * 0.35,
            }
        )

    fixtures: list[dict[str, Any]] = []
    market_meta: list[dict[str, Any]] = []
    outcomes = ("home", "draw", "away")
    for idx in range(n_fixtures):
        h = (idx * 3) % n_teams
        a = (h + 1 + ((idx * 5) % (n_teams - 1))) % n_teams
        fixtures.append({"home": h, "away": a})
        # Realistic 5% overround market odds around noisy team strength
        diff = strength[h] - strength[a] + 0.25
        eh = math.exp(diff)
        ea = math.exp(-diff)
        p_h = max(0.15, min(0.75, eh / (eh + ea + 0.8)))
        p_a = max(0.10, min(0.65, ea / (eh + ea + 0.8)))
        p_d = max(0.10, 1.0 - p_h - p_a)
        tot = p_h + p_d + p_a
        p_h, p_d, p_a = p_h / tot, p_d / tot, p_a / tot
        vig = 1.05
        market_meta.append(
            {
                "odds": {
                    "home": round(1.0 / (p_h * vig), 4),
                    "draw": round(1.0 / (p_d * vig), 4),
                    "away": round(1.0 / (p_a * vig), 4),
                },
                "outcome": outcomes[idx % 3],
                "devig": "shin" if idx % 2 == 0 else "multiplicative",
            }
        )
    return matches, fixtures, market_meta


def _log_factorial(k: int) -> float:
    return math.lgamma(k + 1)


def _tau_correction(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    if (x, y) == (0, 0):
        raw = 1.0 - lam * mu * rho
    elif (x, y) == (1, 0):
        raw = 1.0 + mu * rho
    elif (x, y) == (0, 1):
        raw = 1.0 + lam * rho
    elif (x, y) == (1, 1):
        raw = 1.0 - rho
    else:
        raw = 1.0
    return raw if (math.isfinite(raw) and raw > MIN_TAU) else MIN_TAU


def _nll_and_grad(
    x: list[float],
    matches: list[dict[str, Any]],
    n_teams: int,
    xi: float,
    l2_reg: float,
) -> tuple[float, list[float]]:
    dim = 2 * n_teams + 2
    grad = [0.0] * dim
    home_adv = x[2 * n_teams]
    rho = x[2 * n_teams + 1]
    nll = 0.0
    exp = math.exp

    for m in matches:
        i = m["home"]
        j = m["away"]
        hg = m["home_goals"]
        ag = m["away_goals"]
        w = exp(-xi * m["days_ago"])

        raw_eh = x[i] + x[n_teams + j] + home_adv
        raw_ea = x[j] + x[n_teams + i]
        eh = max(ETA_MIN, min(ETA_MAX, raw_eh))
        ea = max(ETA_MIN, min(ETA_MAX, raw_ea))
        lam = exp(eh)
        mu = exp(ea)

        t00 = 1.0 - lam * mu * rho
        t10 = 1.0 + mu * rho
        t01 = 1.0 + lam * rho
        t11 = 1.0 - rho
        if not all(math.isfinite(t) and t > MIN_TAU for t in (t00, t10, t01, t11)):
            return math.inf, [0.0] * dim

        pois_ll = (
            hg * eh - lam - _log_factorial(hg) + ag * ea - mu - _log_factorial(ag)
        )
        if hg == 0 and ag == 0:
            raw_tau = t00
            s = -(lam * mu * rho) / t00
            dtau_dh, dtau_da, dtau_dr = s, s, -(lam * mu) / t00
        elif hg == 1 and ag == 0:
            raw_tau = t10
            dtau_dh, dtau_da, dtau_dr = 0.0, (mu * rho) / t10, mu / t10
        elif hg == 0 and ag == 1:
            raw_tau = t01
            dtau_dh, dtau_da, dtau_dr = (lam * rho) / t01, 0.0, lam / t01
        elif hg == 1 and ag == 1:
            raw_tau = t11
            dtau_dh, dtau_da, dtau_dr = 0.0, 0.0, -1.0 / t11
        else:
            raw_tau = 1.0
            dtau_dh = dtau_da = dtau_dr = 0.0

        nll -= w * (pois_ll + math.log(raw_tau))
        g_h = -w * (hg - lam + dtau_dh) if ETA_MIN <= raw_eh <= ETA_MAX else 0.0
        g_a = -w * (ag - mu + dtau_da) if ETA_MIN <= raw_ea <= ETA_MAX else 0.0
        grad[i] += g_h
        grad[n_teams + j] += g_h
        grad[2 * n_teams] += g_h
        grad[j] += g_a
        grad[n_teams + i] += g_a
        grad[2 * n_teams + 1] -= w * dtau_dr

    if l2_reg > 0.0:
        for k in range(2 * n_teams):
            nll += 0.5 * l2_reg * x[k] * x[k]
            grad[k] += l2_reg * x[k]
        nll += 0.5 * l2_reg * rho * rho
        grad[2 * n_teams + 1] += l2_reg * rho

    return nll, grad


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _project_grad_rho(x: list[float], g: list[float], rho_idx: int) -> list[float]:
    pg = list(g)
    if (x[rho_idx] <= -RHO_FIT_BOUND and pg[rho_idx] > 0.0) or (
        x[rho_idx] >= RHO_FIT_BOUND and pg[rho_idx] < 0.0
    ):
        pg[rho_idx] = 0.0
    return pg


def _lbfgs_dir(
    g: list[float],
    s_hist: list[list[float]],
    y_hist: list[list[float]],
    rho_hist: list[float],
) -> list[float]:
    q = list(g)
    m = len(s_hist)
    if m == 0:
        return [-v for v in q]
    alphas = [0.0] * m
    for i in range(m - 1, -1, -1):
        a = rho_hist[i] * _dot(s_hist[i], q)
        alphas[i] = a
        yi = y_hist[i]
        for k in range(len(q)):
            q[k] -= a * yi[k]
    yy = _dot(y_hist[-1], y_hist[-1])
    sy = _dot(s_hist[-1], y_hist[-1])
    gamma = sy / yy if (yy > 1e-18 and sy > 0.0) else 1.0
    q = [v * gamma for v in q]
    for i in range(m):
        beta = rho_hist[i] * _dot(y_hist[i], q)
        diff = alphas[i] - beta
        si = s_hist[i]
        for k in range(len(q)):
            q[k] += si[k] * diff
    return [-v for v in q]


def py_fit(matches: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    n_teams = max(max(m["home"], m["away"]) for m in matches) + 1
    dim = 2 * n_teams + 2
    rho_idx = 2 * n_teams + 1
    xi = cfg["xi"]
    l2_reg = cfg["l2_reg"]
    max_iter = cfg["max_iter"]
    tol = cfg["tol"]

    x = [0.0] * dim
    f, grad = _nll_and_grad(x, matches, n_teams, xi, l2_reg)
    proj_g = _project_grad_rho(x, grad, rho_idx)
    s_hist: list[list[float]] = []
    y_hist: list[list[float]] = []
    rho_hist: list[float] = []
    iterations = 0

    for it in range(1, max_iter + 1):
        if max(abs(v) for v in proj_g) <= tol:
            break
        iterations = it
        d = _lbfgs_dir(proj_g, s_hist, y_hist, rho_hist)
        if (x[rho_idx] <= -RHO_FIT_BOUND and d[rho_idx] < 0.0) or (
            x[rho_idx] >= RHO_FIT_BOUND and d[rho_idx] > 0.0
        ):
            d[rho_idx] = 0.0
        gtd = _dot(proj_g, d)
        if not math.isfinite(gtd) or gtd >= -1e-16:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d = [-v for v in proj_g]
            gtd = _dot(proj_g, d)

        step = 1.0
        accepted = False
        retried = False
        trial_x = x
        trial_g = grad
        f_new = f
        while True:
            for _ in range(32):
                cand = [x[k] + step * d[k] for k in range(dim)]
                cand[rho_idx] = max(-RHO_FIT_BOUND, min(RHO_FIT_BOUND, cand[rho_idx]))
                cf, cg = _nll_and_grad(cand, matches, n_teams, xi, l2_reg)
                actual_gtd = sum(grad[k] * (cand[k] - x[k]) for k in range(dim))
                rhs = f + 1e-4 * (actual_gtd if actual_gtd < 0.0 else step * gtd)
                if math.isfinite(cf) and cf <= rhs:
                    trial_x, trial_g, f_new = cand, cg, cf
                    accepted = True
                    break
                step *= 0.5
            if accepted or retried or not s_hist:
                break
            retried = True
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d = [-v for v in proj_g]
            gtd = _dot(proj_g, d)
            step = 1.0

        if not accepted:
            break
        trial_pg = _project_grad_rho(trial_x, trial_g, rho_idx)
        s = [trial_x[k] - x[k] for k in range(dim)]
        y = [trial_pg[k] - proj_g[k] for k in range(dim)]
        sy = _dot(s, y)
        if math.isfinite(sy) and sy > 1e-12:
            if len(s_hist) == 8:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
        x, grad, proj_g, f = trial_x, trial_g, trial_pg, f_new

    attack = x[:n_teams]
    defense = x[n_teams : 2 * n_teams]
    mean_a = sum(attack) / n_teams
    attack = [a - mean_a for a in attack]
    defense = [d + mean_a for d in defense]
    rho = max(-RHO_FIT_BOUND, min(RHO_FIT_BOUND, x[rho_idx]))
    packed = attack + defense + [x[2 * n_teams], rho]
    nll, _ = _nll_and_grad(packed, matches, n_teams, xi, 0.0)
    return {
        "params": {
            "attack": attack,
            "defense": defense,
            "home_adv": x[2 * n_teams],
            "rho": rho,
        },
        "log_likelihood": -nll,
        "iterations": iterations,
    }


def py_predict(
    params: dict[str, Any], fixtures: list[dict[str, Any]], max_goals: int = 10
) -> list[dict[str, float]]:
    att = params["attack"]
    dfn = params["defense"]
    ha = params["home_adv"]
    rho = params["rho"]
    preds: list[dict[str, float]] = []
    for fx in fixtures:
        eh = max(ETA_MIN, min(ETA_MAX, att[fx["home"]] + dfn[fx["away"]] + ha))
        ea = max(ETA_MIN, min(ETA_MAX, att[fx["away"]] + dfn[fx["home"]]))
        lam = math.exp(eh)
        mu = math.exp(ea)
        exp_l = math.exp(-lam)
        exp_m = math.exp(-mu)
        px = []
        py = []
        lp = mp = fact = 1.0
        for g in range(max_goals + 1):
            if g > 0:
                lp *= lam
                mp *= mu
                fact *= g
            px.append(exp_l * lp / fact)
            py.append(exp_m * mp / fact)
        ph = pd = pa = 0.0
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                c = _tau_correction(i, j, lam, mu, rho) * px[i] * py[j]
                if i > j:
                    ph += c
                elif i == j:
                    pd += c
                else:
                    pa += c
        tot = ph + pd + pa
        preds.append({"home": ph / tot, "draw": pd / tot, "away": pa / tot})
    return preds


def py_devig_shin(odds: dict[str, float]) -> dict[str, float]:
    pi = [1.0 / odds["home"], 1.0 / odds["draw"], 1.0 / odds["away"]]
    s = sum(pi)
    if s <= 1.0 + 1e-12:
        return {"home": pi[0] / s, "draw": pi[1] / s, "away": pi[2] / s}
    u = [(p * p) / s for p in pi]

    def eval_p(z: float) -> list[float]:
        f = 4.0 * (1.0 - z)
        return [2.0 * uk / (math.sqrt(z * z + f * uk) + z) for uk in u]

    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if sum(eval_p(mid)) - 1.0 > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14:
            break
    raw = eval_p(0.5 * (lo + hi))
    tot = sum(raw)
    return {"home": raw[0] / tot, "draw": raw[1] / tot, "away": raw[2] / tot}


def py_simulate(cfg: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    bankroll = cfg["initial_bankroll"]
    kf = cfg["kelly_fraction"]
    cap = cfg["max_stake_pct"]
    idx_map = {"home": 0, "draw": 1, "away": 2}
    for ev in events:
        if ev["devig"] == "shin":
            _ = py_devig_shin(ev["odds"])
        probs = [ev["probs"]["home"], ev["probs"]["draw"], ev["probs"]["away"]]
        odds = [ev["odds"]["home"], ev["odds"]["draw"], ev["odds"]["away"]]
        fracs = []
        for p, o in zip(probs, odds):
            raw = (p * o - 1.0) / (o - 1.0)
            fracs.append(min(kf * max(0.0, raw), cap))
        tot = sum(fracs)
        if tot > cap:
            fracs = [f * (cap / tot) for f in fracs]
        max_stake = bankroll * cap
        stakes = [min(max(bankroll * f, 0.0), max_stake) for f in fracs]
        es = sum(stakes)
        if es > max_stake and es > 0.0:
            stakes = [s * (max_stake / es) for s in stakes]
            es = sum(stakes)
        oi = idx_map[ev["outcome"]]
        bankroll = max(0.0, bankroll + stakes[oi] * odds[oi] - es)
    return {"final_bankroll": bankroll}


def run_benchmark(verify: bool, write_results: bool) -> dict[str, Any]:
    binary = adapter.default_binary()
    if not binary.is_file():
        raise FileNotFoundError(
            f"release binary not found at {binary}; run `cargo build --release` first"
        )

    matches, fixtures, market_meta = generate_workload()
    fit_cfg = {"xi": 0.0018, "l2_reg": 1e-4, "max_iter": 200, "tol": 1e-8}
    sim_cfg = {
        "mode": "virtual_only",
        "kelly_fraction": 0.25,
        "max_stake_pct": 0.05,
        "initial_bankroll": 1000.0,
    }

    # Pure Python baseline
    t0 = time.perf_counter()
    py_fit_res = py_fit(matches, fit_cfg)
    t1 = time.perf_counter()
    py_preds = py_predict(py_fit_res["params"], fixtures, max_goals=10)
    t2 = time.perf_counter()
    events = [
        {"probs": p, "odds": m["odds"], "outcome": m["outcome"], "devig": m["devig"]}
        for p, m in zip(py_preds, market_meta)
    ]
    py_sim = py_simulate(sim_cfg, events)
    t3 = time.perf_counter()

    # Warmup Rust once to exclude OS page-in jitter from steady-state measurements
    _ = adapter.predict(py_fit_res["params"], fixtures[:1], binary=binary)

    # Rust CLI end-to-end subprocess + in-engine timings
    r0 = time.perf_counter()
    rs_fit_res = adapter.fit(matches, config=fit_cfg, binary=binary)
    r1 = time.perf_counter()
    rs_preds_res = adapter.predict(rs_fit_res["params"], fixtures, max_goals=10, binary=binary)
    r2 = time.perf_counter()
    rs_events = [
        {"probs": p, "odds": m["odds"], "outcome": m["outcome"], "devig": m["devig"]}
        for p, m in zip(rs_preds_res["predictions"], market_meta)
    ]
    rs_sim = adapter.simulate(sim_cfg, rs_events, binary=binary)
    r3 = time.perf_counter()

    max_prob_diff = 0.0
    for pp, rp in zip(py_preds, rs_preds_res["predictions"]):
        for k in ("home", "draw", "away"):
            max_prob_diff = max(max_prob_diff, abs(pp[k] - rp[k]))
    ll_diff = abs(py_fit_res["log_likelihood"] - rs_fit_res["log_likelihood"])
    bankroll_diff = abs(py_sim["final_bankroll"] - rs_sim["final_bankroll"])

    py_total_ms = (t3 - t0) * 1000.0
    rs_subproc_ms = (r3 - r0) * 1000.0
    rs_engine_ms = (
        rs_fit_res["elapsed_ms"] + rs_preds_res["elapsed_ms"] + rs_sim["elapsed_ms"]
    )
    subproc_speedup = py_total_ms / rs_subproc_ms
    engine_speedup = py_total_ms / rs_engine_ms

    report = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "workload": {"teams": 20, "matches": len(matches), "fixtures": len(fixtures)},
        "python_ms": {
            "fit": round((t1 - t0) * 1000.0, 3),
            "predict": round((t2 - t1) * 1000.0, 3),
            "simulate": round((t3 - t2) * 1000.0, 3),
            "total": round(py_total_ms, 3),
        },
        "rust_subprocess_ms": {
            "fit": round((r1 - r0) * 1000.0, 3),
            "predict": round((r2 - r1) * 1000.0, 3),
            "simulate": round((r3 - r2) * 1000.0, 3),
            "total": round(rs_subproc_ms, 3),
        },
        "rust_in_engine_ms": {
            "fit": round(rs_fit_res["elapsed_ms"], 3),
            "predict": round(rs_preds_res["elapsed_ms"], 3),
            "simulate": round(rs_sim["elapsed_ms"], 3),
            "total": round(rs_engine_ms, 3),
        },
        "throughput_matches_per_sec": {
            "python_fit": round(len(matches) / (t1 - t0), 1),
            "rust_fit_subprocess": round(len(matches) / (r1 - r0), 1),
            "rust_fit_in_engine": round(len(matches) / (rs_fit_res["elapsed_ms"] / 1000.0), 1),
        },
        "speedup": {
            "subprocess_end_to_end": round(subproc_speedup, 2),
            "in_engine_compute": round(engine_speedup, 2),
        },
        "parity": {
            "max_1x2_prob_diff": max_prob_diff,
            "log_likelihood_diff": ll_diff,
            "final_bankroll_diff": bankroll_diff,
            "py_iterations": py_fit_res["iterations"],
            "rs_iterations": rs_fit_res["iterations"],
        },
    }

    if verify:
        nan_nll, _ = _nll_and_grad(
            [0.0, 0.0, 0.0, 0.0, 0.0, math.nan],
            [{"home": 0, "away": 1, "home_goals": 0, "away_goals": 0, "days_ago": 0.0}],
            2,
            0.0,
            0.0,
        )
        if not math.isinf(nan_nll):
            raise AssertionError("NaN rho was not rejected by _nll_and_grad")
        if max_prob_diff > 1e-6:
            raise AssertionError(
                f"1X2 probability parity exceeded 1e-6: {max_prob_diff:.3e}"
            )
        if subproc_speedup < 10.0 and engine_speedup < 10.0:
            raise AssertionError(
                f"speedup below 10x: subproc={subproc_speedup:.2f}x engine={engine_speedup:.2f}x"
            )

    if write_results:
        out_dir = REPO_ROOT / "benchmarks" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest.json").write_text(json.dumps(report, indent=2) + "\n")
        md = (
            "# Benchmark Results\n\n"
            f"- **Platform:** `{report['platform']}`\n"
            f"- **Python:** `{report['python_version']}`\n"
            "- **Workload:** 1,000 matches (20 teams) MLE fit + 500 fixture 1X2 predictions + 500 virtual Kelly simulation events\n\n"
            "| Stage | Python (ms) | Rust Subprocess (ms) | Rust In-Engine (ms) |\n"
            "| --- | ---: | ---: | ---: |\n"
            f"| fit | {report['python_ms']['fit']:.3f} | {report['rust_subprocess_ms']['fit']:.3f} | {report['rust_in_engine_ms']['fit']:.3f} |\n"
            f"| predict | {report['python_ms']['predict']:.3f} | {report['rust_subprocess_ms']['predict']:.3f} | {report['rust_in_engine_ms']['predict']:.3f} |\n"
            f"| simulate | {report['python_ms']['simulate']:.3f} | {report['rust_subprocess_ms']['simulate']:.3f} | {report['rust_in_engine_ms']['simulate']:.3f} |\n"
            f"| **total** | **{report['python_ms']['total']:.3f}** | **{report['rust_subprocess_ms']['total']:.3f}** | **{report['rust_in_engine_ms']['total']:.3f}** |\n\n"
            f"- **End-to-end subprocess speedup:** **{report['speedup']['subprocess_end_to_end']:.2f}x**\n"
            f"- **In-engine compute speedup:** **{report['speedup']['in_engine_compute']:.2f}x**\n"
            f"- **Fit throughput (matches/s):** Python `{report['throughput_matches_per_sec']['python_fit']}` | "
            f"Rust subprocess `{report['throughput_matches_per_sec']['rust_fit_subprocess']}` | "
            f"Rust in-engine `{report['throughput_matches_per_sec']['rust_fit_in_engine']}`\n"
            f"- **Max 1X2 probability diff:** `{max_prob_diff:.3e}` (limit `1e-6`)\n"
            f"- **Log-likelihood diff:** `{ll_diff:.3e}`\n"
            f"- **Final bankroll diff:** `{bankroll_diff:.3e}`\n"
        )
        (out_dir / "README.md").write_text(md)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Python vs Rust Dixon-Coles engine")
    parser.add_argument("--verify", action="store_true", help="Assert parity <= 1e-6 and >= 10x speedup")
    parser.add_argument("--write", action="store_true", help="Write results under benchmarks/results/")
    args = parser.parse_args()
    report = run_benchmark(verify=args.verify, write_results=args.write)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
