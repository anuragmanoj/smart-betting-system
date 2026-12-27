"""Public RSS sports news fetcher, headline tagger, and pre-game attachment helper."""
from __future__ import annotations

import datetime as dt
import email.utils
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

from .http_client import HttpClient, safe_parse_xml
from .schema import CANONICAL_SPORTS, format_utc_datetime, normalize_iso_utc, normalize_sport, parse_utc_datetime


@dataclass(frozen=True)
class RssFeedSpec:
    source: str
    sport: str
    url: str
    terms_url: str
    licence_note: str


RSS_FEEDS: tuple[RssFeedSpec, ...] = (
    # BBC Sport RSS — computer-readable syndication feeds for personal/non-commercial reader use
    RssFeedSpec("bbc_sport_rss", "soccer", "https://feeds.bbci.co.uk/sport/football/rss.xml", "https://www.bbc.co.uk/news/10628494", "BBC RSS syndication terms (personal/non-commercial reader use)"),
    RssFeedSpec("bbc_sport_rss", "basketball", "https://feeds.bbci.co.uk/sport/basketball/rss.xml", "https://www.bbc.co.uk/news/10628494", "BBC RSS syndication terms (personal/non-commercial reader use)"),
    RssFeedSpec("bbc_sport_rss", "american_football", "https://feeds.bbci.co.uk/sport/american-football/rss.xml", "https://www.bbc.co.uk/news/10628494", "BBC RSS syndication terms (personal/non-commercial reader use)"),
    RssFeedSpec("bbc_sport_rss", "ice_hockey", "https://feeds.bbci.co.uk/sport/ice-hockey/rss.xml", "https://www.bbc.co.uk/news/10628494", "BBC RSS syndication terms (personal/non-commercial reader use)"),
    RssFeedSpec("bbc_sport_rss", "baseball", "https://feeds.bbci.co.uk/sport/baseball/rss.xml", "https://www.bbc.co.uk/news/10628494", "BBC RSS syndication terms (personal/non-commercial reader use)"),
    RssFeedSpec("bbc_sport_rss", "tennis", "https://feeds.bbci.co.uk/sport/tennis/rss.xml", "https://www.bbc.co.uk/news/10628494", "BBC RSS syndication terms (personal/non-commercial reader use)"),
    RssFeedSpec("bbc_sport_rss", "cricket", "https://feeds.bbci.co.uk/sport/cricket/rss.xml", "https://www.bbc.co.uk/news/10628494", "BBC RSS syndication terms (personal/non-commercial reader use)"),
    # The Guardian Sport RSS — personal, non-commercial aggregator/reader use
    RssFeedSpec("guardian_sport_rss", "soccer", "https://www.theguardian.com/football/rss", "https://www.theguardian.com/help/feeds", "The Guardian RSS terms (personal, non-commercial aggregator use)"),
    RssFeedSpec("guardian_sport_rss", "basketball", "https://www.theguardian.com/sport/nba/rss", "https://www.theguardian.com/help/feeds", "The Guardian RSS terms (personal, non-commercial aggregator use)"),
    RssFeedSpec("guardian_sport_rss", "american_football", "https://www.theguardian.com/sport/nfl/rss", "https://www.theguardian.com/help/feeds", "The Guardian RSS terms (personal, non-commercial aggregator use)"),
    RssFeedSpec("guardian_sport_rss", "ice_hockey", "https://www.theguardian.com/sport/nhl/rss", "https://www.theguardian.com/help/feeds", "The Guardian RSS terms (personal, non-commercial aggregator use)"),
    RssFeedSpec("guardian_sport_rss", "baseball", "https://www.theguardian.com/sport/mlb/rss", "https://www.theguardian.com/help/feeds", "The Guardian RSS terms (personal, non-commercial aggregator use)"),
    RssFeedSpec("guardian_sport_rss", "tennis", "https://www.theguardian.com/sport/tennis/rss", "https://www.theguardian.com/help/feeds", "The Guardian RSS terms (personal, non-commercial aggregator use)"),
    RssFeedSpec("guardian_sport_rss", "cricket", "https://www.theguardian.com/sport/cricket/rss", "https://www.theguardian.com/help/feeds", "The Guardian RSS terms (personal, non-commercial aggregator use)"),
    # ESPN RSS — unmodified headlines with attribution & link back to espn.com
    RssFeedSpec("espn_rss", "soccer", "https://www.espn.com/espn/rss/soccer/news", "https://www.espn.com/espn/news/story?page=rssinfo", "ESPN RSS Terms (unmodified headlines + direct espn.com link + attribution)"),
    RssFeedSpec("espn_rss", "basketball", "https://www.espn.com/espn/rss/nba/news", "https://www.espn.com/espn/news/story?page=rssinfo", "ESPN RSS Terms (unmodified headlines + direct espn.com link + attribution)"),
    RssFeedSpec("espn_rss", "american_football", "https://www.espn.com/espn/rss/nfl/news", "https://www.espn.com/espn/news/story?page=rssinfo", "ESPN RSS Terms (unmodified headlines + direct espn.com link + attribution)"),
    RssFeedSpec("espn_rss", "ice_hockey", "https://www.espn.com/espn/rss/nhl/news", "https://www.espn.com/espn/news/story?page=rssinfo", "ESPN RSS Terms (unmodified headlines + direct espn.com link + attribution)"),
    RssFeedSpec("espn_rss", "baseball", "https://www.espn.com/espn/rss/mlb/news", "https://www.espn.com/espn/news/story?page=rssinfo", "ESPN RSS Terms (unmodified headlines + direct espn.com link + attribution)"),
)

_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "injury",
        re.compile(
            r"\b(injur(?:y|ed|ies)|hamstring|knee|ankle|concussion|sprain(?:ed)?|fracture(?:d)?|"
            r"surgery|ruled\s+out|doubtful|questionable|sidelined|calf|groin|achilles|acl|mcl|"
            r"shoulder|wrist|elbow|illness|out\s+for\s+season|injured\s+reserve)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "suspension",
        re.compile(
            r"\b(suspend(?:ed|s)?|suspension|ban|banned|fined|disciplinary|red\s+card|doping|ejected)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "transfer",
        re.compile(
            r"\b(transfer(?:s|red)?|trade[ds]?|trading|sign(?:s|ed|ing)?|contract|extension|"
            r"loan(?:ed)?|free\s+agent|waived|released|acquire[ds]?|buyout|portal)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "weather",
        re.compile(
            r"\b(rain(?:ed)?|weather|snow|wind|storm|washout|postponed|delayed|heatwave|fog|hurricane)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "lineup",
        re.compile(
            r"\b(lineup|line-up|starting|bench(?:ed)?|resting|rotation|squad|call-up|recalled|scratched)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "coaching",
        re.compile(
            r"\b(coach|manager|sacked|fired|dismissed|appointed|interim|head\s+coach)\b",
            re.IGNORECASE,
        ),
    ),
)

_STOPWORD_TOKENS: frozenset[str] = frozenset(
    {"fc", "cf", "sc", "ac", "afc", "club", "city", "united", "real", "sporting", "the", "and", "of"}
)


def tag_headline(title: str) -> list[str]:
    """Return sorted simple tags inferred strictly from the headline text."""
    tags = [name for name, pattern in _TAG_PATTERNS if pattern.search(title)]
    return sorted(tags)


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _parse_pub_date(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    try:
        parsed_rfc = email.utils.parsedate_to_datetime(text)
        if parsed_rfc.tzinfo is None:
            parsed_rfc = parsed_rfc.replace(tzinfo=dt.timezone.utc)
        return format_utc_datetime(parsed_rfc)
    except (TypeError, ValueError, IndexError):
        pass
    try:
        iso_ts, _ = normalize_iso_utc(text)
        return iso_ts
    except ValueError:
        return None


def parse_rss_xml(xml_bytes: bytes, *, sport: str, source: str) -> list[dict[str, Any]]:
    """Extract headline-only records from an RSS 2.0 or Atom XML document.

    Article bodies (`<description>`, `<summary>`, `<content:encoded>`) are
    intentionally ignored so only headlines and metadata are retained.
    """
    canonical_sport = normalize_sport(sport)
    root = safe_parse_xml(xml_bytes)
    items: list[dict[str, Any]] = []
    seen_links: set[str] = set()

    root_name = _local_tag(root.tag)
    item_nodes: list[ET.Element] = []
    if root_name == "rss" or root_name == "rdf":
        for elem in root.iter():
            if _local_tag(elem.tag) == "item":
                item_nodes.append(elem)
    elif root_name == "feed":
        for child in root:
            if _local_tag(child.tag) == "entry":
                item_nodes.append(child)
    else:
        for elem in root.iter():
            if _local_tag(elem.tag) in {"item", "entry"}:
                item_nodes.append(elem)

    for node in item_nodes:
        title: str | None = None
        link: str | None = None
        pub_raw: str | None = None
        for child in node:
            cname = _local_tag(child.tag)
            if cname == "title" and title is None:
                raw_title = (child.text or "").strip()
                if raw_title:
                    title = re.sub(r"\s+", " ", raw_title)
            elif cname == "link" and link is None:
                href = (child.attrib.get("href") or child.text or "").strip()
                if href.startswith(("https://", "http://")):
                    link = href
            elif cname in {"pubdate", "published", "updated", "date"} and pub_raw is None:
                txt = (child.text or "").strip()
                if txt:
                    pub_raw = txt

        if not title or not link or not pub_raw:
            continue
        published_utc = _parse_pub_date(pub_raw)
        if published_utc is None:
            continue
        if link in seen_links:
            continue
        seen_links.add(link)
        items.append(
            {
                "title": title,
                "link": link,
                "published_utc": published_utc,
                "sport": canonical_sport,
                "source": source,
                "tags": tag_headline(title),
            }
        )

    items.sort(key=lambda x: (x["published_utc"], x["link"]))
    return items


def fetch_news(
    client: HttpClient,
    *,
    sport: str | None = None,
    source: str | None = None,
    ttl_seconds: float = 900.0,
) -> list[dict[str, Any]]:
    target_sport = normalize_sport(sport) if sport else None
    selected = [
        spec
        for spec in RSS_FEEDS
        if (target_sport is None or spec.sport == target_sport)
        and (source is None or spec.source == source)
    ]
    if not selected:
        raise ValueError(f"No configured RSS feeds matched sport={sport!r}, source={source!r}")

    collected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for spec in selected:
        xml_bytes = client.get_bytes(spec.url, use_cache=True, ttl_seconds=ttl_seconds, max_bytes=2 * 1024 * 1024)
        parsed_items = parse_rss_xml(xml_bytes, sport=spec.sport, source=spec.source)
        for item in parsed_items:
            dedup_key = (item["sport"], item["link"])
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                collected.append(item)
    collected.sort(key=lambda x: (x["published_utc"], x["link"]))
    return collected


def _participant_tokens(name: str) -> list[str]:
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", name)]
    meaningful = [w for w in words if w not in _STOPWORD_TOKENS]
    return meaningful or words


def _mentions_game_participants(title: str, home: str, away: str) -> bool:
    lowered = title.lower()
    for side in (home, away):
        if side.lower() in lowered:
            return True
        for tok in _participant_tokens(side):
            if len(tok) >= 4 and re.search(rf"\b{re.escape(tok)}\b", lowered):
                return True
    return False


def attach_news_before_game(
    game: dict[str, Any],
    news_items: list[dict[str, Any]],
    *,
    require_participant_match: bool = False,
    max_age_hours: float | None = None,
) -> list[dict[str, Any]]:
    """Return only same-sport news items published strictly before `game['start_utc']`."""
    sport = game["sport"]
    if sport not in CANONICAL_SPORTS:
        raise ValueError(f"Invalid game sport: {sport!r}")
    game_start = parse_utc_datetime(game["start_utc"])
    earliest: dt.datetime | None = None
    if max_age_hours is not None:
        if max_age_hours < 0:
            raise ValueError("max_age_hours must be non-negative")
        earliest = game_start - dt.timedelta(hours=max_age_hours)

    attached: list[dict[str, Any]] = []
    for item in news_items:
        if item.get("sport") != sport:
            continue
        pub_raw = item.get("published_utc")
        if not isinstance(pub_raw, str):
            continue
        try:
            pub_dt = parse_utc_datetime(pub_raw)
        except ValueError:
            continue
        # Strict inequality prevents any in-play or post-game leakage.
        if pub_dt >= game_start:
            continue
        if earliest is not None and pub_dt < earliest:
            continue
        if require_participant_match and not _mentions_game_participants(
            str(item.get("title", "")), game["home"], game["away"]
        ):
            continue
        attached.append(dict(item))

    attached.sort(key=lambda x: (x["published_utc"], x.get("link", "")))
    return attached


def attach_news_to_games(
    games: list[dict[str, Any]],
    news_items: list[dict[str, Any]],
    *,
    require_participant_match: bool = False,
    max_age_hours: float | None = None,
) -> list[dict[str, Any]]:
    """Return copies of `games` with a `news` list of strictly pre-start headlines."""
    enriched: list[dict[str, Any]] = []
    for game in games:
        copy_game = dict(game)
        copy_game["news"] = attach_news_before_game(
            game,
            news_items,
            require_participant_match=require_participant_match,
            max_age_hours=max_age_hours,
        )
        enriched.append(copy_game)
    return enriched
