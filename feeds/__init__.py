"""Optional Python 3 standard-library sports results, odds, and RSS news feeds package."""
from __future__ import annotations

from .http_client import (
    DEFAULT_ALLOWED_HOSTS,
    DisallowedHostError,
    HttpClient,
    HttpClientError,
    ResponseTooLargeError,
    UnsafeContentError,
    UnsafeURLError,
    safe_iter_zip_members,
    safe_parse_xml,
)
from .news import (
    RSS_FEEDS,
    attach_news_before_game,
    attach_news_to_games,
    fetch_news,
    parse_rss_xml,
    tag_headline,
)
from .schema import (
    CANONICAL_SPORTS,
    SPORT_ALIASES,
    american_to_decimal,
    make_game,
    normalize_sport,
    order_tennis_match,
    parse_decimal_odds,
    parse_seasons,
    sort_and_validate_games,
    validate_game,
)
from .sources import ADAPTERS, DEFAULT_SOURCE_BY_SPORT, EXCLUDED_LEADS, fetch_games

__all__ = [
    "ADAPTERS",
    "CANONICAL_SPORTS",
    "DEFAULT_ALLOWED_HOSTS",
    "DEFAULT_SOURCE_BY_SPORT",
    "EXCLUDED_LEADS",
    "HttpClient",
    "HttpClientError",
    "DisallowedHostError",
    "RSS_FEEDS",
    "ResponseTooLargeError",
    "SPORT_ALIASES",
    "UnsafeContentError",
    "UnsafeURLError",
    "american_to_decimal",
    "attach_news_before_game",
    "attach_news_to_games",
    "fetch_games",
    "fetch_news",
    "make_game",
    "normalize_sport",
    "order_tennis_match",
    "parse_decimal_odds",
    "parse_rss_xml",
    "parse_seasons",
    "safe_iter_zip_members",
    "safe_parse_xml",
    "sort_and_validate_games",
    "tag_headline",
    "validate_game",
]
