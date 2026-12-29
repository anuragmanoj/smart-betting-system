"""Offline tests for RSS headline parsing, tagging, pre-game attachment, and CLI."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from feeds.cli import main
from feeds.http_client import HttpClient
from feeds.news import attach_news_before_game, attach_news_to_games, parse_rss_xml, tag_headline
from feeds.schema import make_game


class NewsAndAttachmentTests(unittest.TestCase):
    def test_parse_rss_keeps_headlines_only_and_tags_titles(self) -> None:
        rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
          <channel>
            <title>Synthetic Basketball Feed</title>
            <item>
              <title>Star guard ruled out with sprained ankle ahead of opener</title>
              <link>https://www.espn.com/nba/story/_/id/101</link>
              <pubDate>Thu, 23 Oct 2025 18:30:00 GMT</pubDate>
              <description>Full article body mentions trade rumours and rain storm that must be ignored.</description>
              <content:encoded><![CDATA[<p>Long article body text that must never be stored.</p>]]></content:encoded>
            </item>
            <item>
              <title>Midfielder suspended two matches after red card appeal</title>
              <link>https://www.espn.com/nba/story/_/id/102</link>
              <pubDate>Thu, 23 Oct 2025 19:00:00 GMT</pubDate>
              <description>Ignored body.</description>
            </item>
          </channel>
        </rss>
        """
        items = parse_rss_xml(rss_xml, sport="nba", source="espn_rss")
        self.assertEqual(len(items), 2)

        first = items[0]
        self.assertEqual(set(first.keys()), {"title", "link", "published_utc", "sport", "source", "tags"})
        self.assertEqual(first["sport"], "basketball")
        self.assertEqual(first["published_utc"], "2025-10-23T18:30:00Z")
        # Only "injury" from the title; "transfer"/"weather" words inside <description> are ignored.
        self.assertEqual(first["tags"], ["injury"])
        self.assertEqual(items[1]["tags"], ["suspension"])

    def test_headline_tagger_categories(self) -> None:
        self.assertEqual(tag_headline("Club signs free agent striker on two-year contract"), ["transfer"])
        self.assertEqual(tag_headline("Test match delayed by heavy rain and storm"), ["weather"])
        self.assertEqual(tag_headline("Head coach appointed on interim basis"), ["coaching"])
        self.assertEqual(tag_headline("Starting lineup named with veteran rested on bench"), ["lineup"])

    def test_attach_news_before_game_prevents_lookahead(self) -> None:
        game = make_game(
            sport="basketball",
            league="NBA",
            event_id="g1",
            start_utc="2025-10-24T00:00:00Z",
            home="Boston Celtics",
            away="New York Knicks",
            neutral=False,
            home_score=112,
            away_score=104,
            result="home",
            source="hoopr_nba",
        )
        news = [
            {
                "title": "Celtics forward questionable with knee soreness",
                "link": "https://example.org/pre",
                "published_utc": "2025-10-23T23:59:59Z",
                "sport": "basketball",
                "source": "espn_rss",
                "tags": ["injury"],
            },
            {
                "title": "Tip-off live updates: Celtics vs Knicks",
                "link": "https://example.org/exact-start",
                "published_utc": "2025-10-24T00:00:00Z",
                "sport": "basketball",
                "source": "espn_rss",
                "tags": [],
            },
            {
                "title": "Celtics defeat Knicks 112-104",
                "link": "https://example.org/post",
                "published_utc": "2025-10-24T02:30:00Z",
                "sport": "basketball",
                "source": "espn_rss",
                "tags": [],
            },
            {
                "title": "Pitcher placed on injured list",
                "link": "https://example.org/wrong-sport",
                "published_utc": "2025-10-23T12:00:00Z",
                "sport": "baseball",
                "source": "espn_rss",
                "tags": ["injury"],
            },
        ]
        attached = attach_news_before_game(game, news)
        self.assertEqual([n["link"] for n in attached], ["https://example.org/pre"])

        enriched = attach_news_to_games([game], news, require_participant_match=True, max_age_hours=6.0)
        self.assertEqual(len(enriched[0]["news"]), 1)
        self.assertEqual(enriched[0]["news"][0]["link"], "https://example.org/pre")


class CliOfflineTests(unittest.TestCase):
    def test_cli_list_fetch_and_news_offline(self) -> None:
        nfl_csv = (
            "game_id,season,gameday,gametime,away_team,away_score,home_team,home_score,location,away_moneyline,home_moneyline\n"
            "2024_01_BUF_MIA,2024,2024-09-12,20:15,BUF,31,MIA,10,Home,115,-135\n"
        ).encode("utf-8")
        nba_rss = (
            b'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>'
            b"<item><title>Knicks trade for backup center</title>"
            b"<link>https://www.espn.com/nba/story/_/id/500</link>"
            b"<pubDate>Fri, 24 Oct 2025 12:00:00 GMT</pubDate></item>"
            b"</channel></rss>"
        )

        def fake_transport(req, timeout, allowed):
            if req.full_url.endswith("games.csv"):
                return 200, {}, io.BytesIO(nfl_csv)
            return 200, {}, io.BytesIO(nba_rss)

        def build_mock_client(*args, **kwargs):
            return HttpClient(cache_dir=None, min_delay_seconds=0.0, transport=fake_transport)

        with tempfile.TemporaryDirectory() as tmp:
            games_out = Path(tmp) / "nfl.json"
            news_out = Path(tmp) / "nba_news.json"

            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc_list = main(["list", "--json"])
            self.assertEqual(rc_list, 0)
            catalogue = json.loads(buf.getvalue())
            self.assertGreaterEqual(len(catalogue["adapters"]), 8)

            client = mock.patch("feeds.cli.HttpClient", side_effect=build_mock_client)
            with client, mock.patch("sys.stdout", io.StringIO()):
                rc_fetch = main(["fetch", "--sport", "nfl", "--seasons", "2023-2025", "--out", str(games_out)])
                rc_news = main(["news", "--sport", "nba", "--source", "espn_rss", "--out", str(news_out)])

            self.assertEqual(rc_fetch, 0)
            self.assertEqual(rc_news, 0)

            games_doc = json.loads(games_out.read_text(encoding="utf-8"))
            self.assertEqual(len(games_doc["games"]), 1)
            self.assertEqual(games_doc["games"][0]["sport"], "american_football")

            news_doc = json.loads(news_out.read_text(encoding="utf-8"))
            self.assertEqual(len(news_doc["news"]), 1)
            self.assertEqual(news_doc["news"][0]["tags"], ["transfer"])


if __name__ == "__main__":
    unittest.main()
