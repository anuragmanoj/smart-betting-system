"""Shared game schema, sport normalization, tennis de-biasing, and validation."""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import math
import re
from typing import Any

CANONICAL_SPORTS: frozenset[str] = frozenset(
    {
        "soccer",
        "basketball",
        "american_football",
        "ice_hockey",
        "baseball",
        "tennis",
        "cricket",
    }
)

SPORT_ALIASES: dict[str, str] = {
    "soccer": "soccer",
    "football": "soccer",
    "epl": "soccer",
    "basketball": "basketball",
    "nba": "basketball",
    "american_football": "american_football",
    "american-football": "american_football",
    "nfl": "american_football",
    "ice_hockey": "ice_hockey",
    "ice-hockey": "ice_hockey",
    "hockey": "ice_hockey",
    "nhl": "ice_hockey",
    "baseball": "baseball",
    "mlb": "baseball",
    "tennis": "tennis",
    "atp": "tennis",
    "wta": "tennis",
    "cricket": "cricket",
    "ipl": "cricket",
    "odi": "cricket",
    "t20": "cricket",
}

VALID_RESULTS: frozenset[str | None] = frozenset({"home", "away", "draw", None})
# "fair" marks prices rebuilt from a margin-free probability. Nobody offered them, so
# they can score a forecast but must never be used for a bet.
VALID_ODDS_KINDS: frozenset[str | None] = frozenset({"closing", "opening", "unknown", "fair", None})
UTC_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

# Facts known before a game starts. Each is written only when a source has it.
VALID_STAGES: frozenset[str] = frozenset({"regular", "playoff"})
# pool names a group of leagues that share teams through promotion, tier 1 is the top.
CONTEXT_TEXT_FIELDS: tuple[str, ...] = (
    "local_date", "stage", "venue", "home_lead", "away_lead", "pool", "level", "surface",
)
# Opening prices, and the best price among many bookmakers at the close.
EXTRA_ODDS_FIELDS: tuple[str, ...] = (
    "open_home", "open_draw", "open_away", "best_home", "best_draw", "best_away",
)
# home_games and away_games count games won in a tennis match.
COUNT_FIELDS: tuple[str, ...] = ("tier", "home_games", "away_games")


def normalize_sport(raw: str) -> str:
    key = raw.strip().lower().replace(" ", "_")
    if key not in SPORT_ALIASES:
        allowed = ", ".join(sorted(CANONICAL_SPORTS))
        raise ValueError(f"Unsupported sport {raw!r}; expected one of: {allowed} (or nfl/nba/nhl/mlb)")
    return SPORT_ALIASES[key]


def parse_seasons(spec: str | None, default: tuple[int, int] = (2023, 2025)) -> set[int]:
    """Parse season range specifications like '2023-2025', '2024', or '2023,2025'."""
    if spec is None or not spec.strip():
        return set(range(default[0], default[1] + 1))
    seasons: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            start = int(pieces[0].strip())
            end = int(pieces[1].strip())
            if end < start or start < 1850 or end > 2100:
                raise ValueError(f"Invalid season range: {token!r}")
            seasons.update(range(start, end + 1))
        else:
            yr = int(token)
            if yr < 1850 or yr > 2100:
                raise ValueError(f"Invalid season year: {token!r}")
            seasons.add(yr)
    if not seasons:
        raise ValueError(f"Empty season specification: {spec!r}")
    return seasons


def parse_utc_datetime(ts: str) -> dt.datetime:
    if not isinstance(ts, str) or not UTC_TIMESTAMP_RE.match(ts):
        raise ValueError(f"Timestamp must match YYYY-MM-DDTHH:MM:SSZ, got {ts!r}")
    return dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def format_utc_datetime(value: dt.datetime) -> str:
    utc_val = value.astimezone(dt.timezone.utc)
    return utc_val.strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_iso_utc(raw: str) -> tuple[str, bool]:
    """Normalize an ISO-8601 date or timestamp into (YYYY-MM-DDTHH:MM:SSZ, time_known)."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty timestamp")
    if re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        dt.datetime.strptime(text, "%Y-%m-%d")
        return f"{text}T00:00:00Z", False
    if text.endswith("Z") or text.endswith("z"):
        body = text[:-1]
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                parsed = dt.datetime.strptime(body, fmt).replace(tzinfo=dt.timezone.utc)
                return format_utc_datetime(parsed), True
            except ValueError:
                continue
        if "." in body:
            parsed = dt.datetime.fromisoformat(body).replace(tzinfo=dt.timezone.utc)
            return format_utc_datetime(parsed), True
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return format_utc_datetime(parsed), True


def _price(value: float) -> float | None:
    """Four digits are kept. A price that rounds to 1 would pay nothing, so it is no price."""
    price = round(value, 4)
    return price if math.isfinite(price) and price > 1 else None


def parse_decimal_odds(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.upper() in {"NA", "N/A", "NULL", "NONE", "-"}:
            return None
        try:
            val = float(stripped)
        except ValueError:
            return None
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
    else:
        return None
    return _price(val)


def american_to_decimal(raw: Any) -> float | None:
    """Convert American moneyline odds (e.g. -110, +150) to decimal odds > 1."""
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.upper() in {"NA", "N/A", "NULL", "NONE"}:
            return None
        try:
            line = float(stripped)
        except ValueError:
            return None
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        line = float(raw)
    else:
        return None
    if not math.isfinite(line) or -100.0 < line < 100.0:
        return None
    if line >= 100.0:
        dec = 1.0 + (line / 100.0)
    else:
        dec = 1.0 + (100.0 / abs(line))
    return _price(dec)


def parse_score(raw: Any) -> int | float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        return int(raw) if raw.is_integer() else raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.upper() in {"NA", "N/A", "NULL", "NONE", "-"}:
            return None
        try:
            if "." in stripped:
                fval = float(stripped)
                if not math.isfinite(fval):
                    return None
                return int(fval) if fval.is_integer() else fval
            return int(stripped)
        except ValueError:
            return None
    return None


def compute_result_from_scores(
    home_score: int | float | None,
    away_score: int | float | None,
    allow_draw: bool = True,
) -> str | None:
    if home_score is None or away_score is None:
        return None
    if home_score > away_score:
        return "home"
    if away_score > home_score:
        return "away"
    return "draw" if allow_draw else None


def order_tennis_match(
    *,
    seed_key: str,
    player1: str,
    player2: str,
    score1: int | float | None,
    score2: int | float | None,
    odds1: float | None,
    odds2: float | None,
    result12: str | None,
) -> tuple[str, str, int | float | None, int | float | None, float | None, float | None, str | None]:
    """Order tennis players deterministically without revealing the match winner.

    The order depends strictly on pre-match metadata (`seed_key`) and the sorted
    pair of player names, so swapping winner/loser in the upstream table yields
    the exact same `(home, away)` assignment.
    """
    p1 = player1.strip()
    p2 = player2.strip()
    low, high = sorted((p1, p2))
    digest = hashlib.sha256(f"{seed_key}|{low}|{high}".encode("utf-8")).digest()
    target_home = low if (digest[0] & 1) == 0 else high
    if p1 == target_home:
        return p1, p2, score1, score2, odds1, odds2, result12
    flipped_result: str | None
    if result12 == "home":
        flipped_result = "away"
    elif result12 == "away":
        flipped_result = "home"
    else:
        flipped_result = result12
    return p2, p1, score2, score1, odds2, odds1, flipped_result


def make_game(
    *,
    sport: str,
    league: str,
    event_id: str,
    start_utc: str,
    home: str,
    away: str,
    neutral: bool,
    home_score: int | float | None,
    away_score: int | float | None,
    result: str | None,
    odds_home: float | None = None,
    odds_draw: float | None = None,
    odds_away: float | None = None,
    odds_kind: str | None = None,
    source: str,
    time_known: bool = True,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    has_any_odds = any(x is not None for x in (odds_home, odds_draw, odds_away))
    # "fair" also describes opening and best prices, so it stays without a last price.
    resolved_odds_kind = odds_kind if has_any_odds or odds_kind == "fair" else None
    if has_any_odds and resolved_odds_kind is None:
        resolved_odds_kind = "unknown"
    record: dict[str, Any] = {
        "sport": sport,
        "league": league.strip(),
        "event_id": str(event_id).strip(),
        "start_utc": start_utc,
        "home": home.strip(),
        "away": away.strip(),
        "neutral": True if sport == "tennis" else bool(neutral),
        "home_score": home_score,
        "away_score": away_score,
        "result": result,
        "odds_home": odds_home,
        "odds_draw": odds_draw,
        "odds_away": odds_away,
        "odds_kind": resolved_odds_kind,
        "source": source.strip(),
    }
    if not time_known:
        record["time_known"] = False
    for name, value in (context or {}).items():
        if name not in CONTEXT_TEXT_FIELDS + EXTRA_ODDS_FIELDS + COUNT_FIELDS:
            raise ValueError(f"Unknown context field {name!r}")
        value = value.strip() if isinstance(value, str) else value
        if value not in (None, ""):
            record[name] = value
    validate_game(record)
    return record


def validate_game(game: dict[str, Any]) -> None:
    if game.get("sport") not in CANONICAL_SPORTS:
        raise ValueError(f"Invalid sport: {game.get('sport')!r}")
    for str_field in ("league", "event_id", "home", "away", "source"):
        val = game.get(str_field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Field {str_field!r} must be a non-empty string, got {val!r}")
    if game["home"].strip() == game["away"].strip():
        raise ValueError(f"A side cannot play itself: {game['home']!r}")
    parse_utc_datetime(game.get("start_utc", ""))
    if game.get("time_known") is False and not game["start_utc"].endswith("T00:00:00Z"):
        raise ValueError(f"Date-only game must use T00:00:00Z, got {game['start_utc']!r}")
    if not isinstance(game.get("neutral"), bool):
        raise ValueError("Field 'neutral' must be a bool")
    if game["sport"] == "tennis" and not game["neutral"]:
        raise ValueError("Tennis matches must have neutral=True")
    for score_field in ("home_score", "away_score"):
        sc = game.get(score_field)
        if sc is not None and (isinstance(sc, bool) or not isinstance(sc, (int, float)) or not math.isfinite(sc)):
            raise ValueError(f"Invalid {score_field}: {sc!r}")
    if game.get("result") not in VALID_RESULTS:
        raise ValueError(f"Invalid result: {game.get('result')!r}")
    has_odds = False
    for odds_field in ("odds_home", "odds_draw", "odds_away"):
        od = game.get(odds_field)
        if od is not None:
            if isinstance(od, bool) or not isinstance(od, (int, float)) or not math.isfinite(od) or od <= 1.0:
                raise ValueError(f"Field {odds_field!r} must be decimal odds > 1 or null, got {od!r}")
            has_odds = True
    okind = game.get("odds_kind")
    if okind not in VALID_ODDS_KINDS:
        raise ValueError(f"Invalid odds_kind: {okind!r}")
    if not has_odds and okind not in (None, "fair"):
        raise ValueError("odds_kind must be null when all odds fields are null")
    for name in CONTEXT_TEXT_FIELDS:
        if name in game and (not isinstance(game[name], str) or not game[name].strip()):
            raise ValueError(f"Field {name!r} must be a non-empty string when present")
    if game.get("stage", "regular") not in VALID_STAGES:
        raise ValueError(f"Invalid stage: {game['stage']!r}")
    for name in COUNT_FIELDS:
        count = game.get(name, 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < (name == "tier"):
            raise ValueError(f"Field {name!r} must be a whole number, got {count!r}")
    if "local_date" in game:
        dt.date.fromisoformat(game["local_date"])
    for name in EXTRA_ODDS_FIELDS:
        if name in game:
            od = game[name]
            if isinstance(od, bool) or not isinstance(od, (int, float)) or not math.isfinite(od) or od <= 1.0:
                raise ValueError(f"Field {name!r} must be decimal odds > 1 when present, got {od!r}")


def drop_repeats(games: list[dict[str, Any]], events: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Keep one row per meeting. Only for sports where the same two sides cannot meet
    twice in a day.

    All rows of two sides on one date are one meeting. Its finished row wins, then one
    with a start time, then the lowest event id. `events` names the tournament of each
    event id. A match moved to the next day can stay listed on its old date, which would
    give the result away a day early. So a meeting does not count if the two sides also
    meet at the same tournament on the next day. The score plays no part, or the outcome
    would decide which games count.
    """
    meetings: dict[tuple[int, frozenset[str]], list[dict[str, Any]]] = collections.defaultdict(list)
    for game in sorted(games, key=lambda g: (g["result"] is None, g.get("time_known") is False, g["event_id"])):
        day = dt.date.fromisoformat(game["local_date"]).toordinal()
        meetings[day, frozenset((game["home"], game["away"]))].append(game)

    def tournaments(day: int, sides: frozenset[str]) -> set[str]:
        return {events[g["event_id"]] for g in meetings.get((day, sides), ())} if events else set()

    return [
        rows[0]
        for (day, sides), rows in meetings.items()
        if not tournaments(day, sides) & tournaments(day + 1, sides)
    ]


def sort_and_validate_games(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_ids: set[tuple[str, str]] = set()
    for game in games:
        validate_game(game)
        pair = (game["source"], game["event_id"])
        if pair in seen_ids:
            raise ValueError(f"Duplicate event_id {game['event_id']!r} within source {game['source']!r}")
        seen_ids.add(pair)
    return sorted(games, key=lambda g: (g["start_utc"], g["event_id"]))
