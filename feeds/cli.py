"""Command-line interface for `python3 -m feeds`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .http_client import DEFAULT_CACHE_DIR, HttpClient
from .news import RSS_FEEDS, fetch_news
from .schema import normalize_sport, parse_seasons
from .sources import ADAPTERS, DEFAULT_SOURCE_BY_SPORT, EXCLUDED_LEADS, fetch_games


def _write_json_output(payload: dict[str, Any], out_path: str | None) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if out_path is None or out_path == "-":
        sys.stdout.write(serialized)
        return
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(serialized, encoding="utf-8")


def _cmd_list(args: argparse.Namespace) -> int:
    if args.json:
        payload = {
            "adapters": [
                {
                    "name": a.name,
                    "sports": list(a.sports),
                    "includes_odds": a.includes_odds,
                    "licence": a.licence,
                    "licence_url": a.licence_url,
                    "data_url": a.data_url,
                    "requires_env_key": a.requires_env_key,
                    "env_key_present": bool(os.environ.get(a.requires_env_key, "").strip())
                    if a.requires_env_key
                    else None,
                }
                for a in ADAPTERS.values()
            ],
            "defaults_by_sport": dict(DEFAULT_SOURCE_BY_SPORT),
            "excluded_leads": [
                {
                    "name": e.name,
                    "sport": e.sport,
                    "terms_url": e.terms_url,
                    "reason": e.reason,
                }
                for e in EXCLUDED_LEADS
            ],
            "rss_feeds": [
                {
                    "source": r.source,
                    "sport": r.sport,
                    "url": r.url,
                    "terms_url": r.terms_url,
                    "licence_note": r.licence_note,
                }
                for r in RSS_FEEDS
            ],
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    sys.stdout.write("Usable Game & Odds Adapters:\n")
    for adapter in ADAPTERS.values():
        sports_label = ",".join(adapter.sports)
        odds_label = "yes" if adapter.includes_odds else "no"
        extra = ""
        if adapter.requires_env_key:
            is_set = "set" if os.environ.get(adapter.requires_env_key, "").strip() else "unset"
            extra = f" [optional env {adapter.requires_env_key}: {is_set}]"
        sys.stdout.write(
            f"  - {adapter.name:18s} | sports={sports_label} | odds={odds_label:3s} | "
            f"licence={adapter.licence} ({adapter.licence_url}){extra}\n"
        )

    sys.stdout.write("\nExcluded Leads (not built due to terms/access/licence restrictions):\n")
    for lead in EXCLUDED_LEADS:
        sys.stdout.write(f"  - {lead.name:26s} | sport={lead.sport} | {lead.reason} ({lead.terms_url})\n")

    sys.stdout.write("\nVerified Public RSS News Feeds (headlines only):\n")
    seen_rss: set[tuple[str, str]] = set()
    for spec in RSS_FEEDS:
        key = (spec.source, spec.terms_url)
        if key in seen_rss:
            continue
        seen_rss.add(key)
        covered = sorted({s.sport for s in RSS_FEEDS if s.source == spec.source})
        sys.stdout.write(
            f"  - {spec.source:18s} | sports={','.join(covered)} | terms={spec.terms_url}\n"
        )
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    sport = normalize_sport(args.sport)
    seasons = parse_seasons(args.seasons)
    cache_dir = None if args.no_cache else Path(args.cache_dir)
    client = HttpClient(cache_dir=cache_dir)
    source_used = args.source if args.source is not None else DEFAULT_SOURCE_BY_SPORT[sport]
    games = fetch_games(client, sport=sport, seasons=seasons, source=source_used)
    rows_with_odds = sum(
        1
        for g in games
        if any(g.get(k) is not None for k in ("odds_home", "odds_draw", "odds_away"))
    )
    payload = {"games": games}
    _write_json_output(payload, args.out)
    if args.out and args.out != "-":
        sys.stdout.write(
            f"Fetched {len(games)} games ({rows_with_odds} with odds) "
            f"for sport={sport} source={source_used} -> {args.out}\n"
        )
    return 0


def _cmd_news(args: argparse.Namespace) -> int:
    sport = normalize_sport(args.sport) if args.sport else None
    cache_dir = None if args.no_cache else Path(args.cache_dir)
    client = HttpClient(cache_dir=cache_dir)
    items = fetch_news(client, sport=sport, source=args.source)
    tagged = sum(1 for it in items if it.get("tags"))
    payload = {"news": items}
    _write_json_output(payload, args.out)
    if args.out and args.out != "-":
        sys.stdout.write(
            f"Fetched {len(items)} headlines ({tagged} tagged) "
            f"for sport={sport or 'all'} -> {args.out}\n"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m feeds",
        description="Fetch freely licensed historical game results, odds, and public RSS sports headlines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List verified game/odds adapters, excluded leads, and RSS feeds.")
    p_list.add_argument("--json", action="store_true", help="Emit machine-readable JSON catalogue.")
    p_list.set_defaults(func=_cmd_list)

    p_fetch = sub.add_parser("fetch", help="Fetch normalized game results and odds in the shared JSON format.")
    p_fetch.add_argument("--sport", required=True, help="Sport name or alias (soccer, nba, nfl, nhl, mlb, tennis, cricket).")
    p_fetch.add_argument("--seasons", default="2023-2025", help="Season year or range, e.g. 2023-2025 or 2024.")
    p_fetch.add_argument("--source", default=None, help="Optional adapter name (defaults to primary adapter for --sport).")
    p_fetch.add_argument("--out", required=True, help="Output JSON file path (or '-' for stdout).")
    p_fetch.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Disk cache directory.")
    p_fetch.add_argument("--no-cache", action="store_true", help="Bypass on-disk HTTP cache.")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_news = sub.add_parser("news", help="Fetch public RSS sports headlines (titles, links, timestamps, and tags only).")
    p_news.add_argument("--sport", required=True, help="Sport name or alias (soccer, nba, nfl, nhl, mlb, tennis, cricket).")
    p_news.add_argument("--source", default=None, help="Optional RSS provider filter (bbc_sport_rss, guardian_sport_rss, espn_rss).")
    p_news.add_argument("--out", required=True, help="Output JSON file path (or '-' for stdout).")
    p_news.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Disk cache directory.")
    p_news.add_argument("--no-cache", action="store_true", help="Bypass on-disk HTTP cache.")
    p_news.set_defaults(func=_cmd_news)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
