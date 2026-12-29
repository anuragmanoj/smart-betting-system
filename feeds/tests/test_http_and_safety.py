"""Offline tests for the HTTPS client, redirect guard, cache, and safe ZIP/XML parsers."""
from __future__ import annotations

import io
import stat
import tempfile
import unittest
import urllib.request
import zipfile
from pathlib import Path

from feeds.http_client import (
    USER_AGENT,
    DisallowedHostError,
    HttpClient,
    HttpClientError,
    ResponseTooLargeError,
    SafeZip,
    UnsafeContentError,
    UnsafeURLError,
    _AllowlistRedirectHandler,
    safe_parse_xml,
)
from feeds.sources import parse_cricsheet_zip


class HttpClientSecurityTests(unittest.TestCase):
    def test_rejects_non_https_and_credentials_and_unlisted_hosts(self) -> None:
        client = HttpClient(allowed_hosts={"example.org"}, cache_dir=None, min_delay_seconds=0.0)
        with self.assertRaises(UnsafeURLError):
            client.get_bytes("http://example.org/games.csv")
        with self.assertRaises(UnsafeURLError):
            client.get_bytes("file:///etc/passwd")
        with self.assertRaises(UnsafeURLError):
            client.get_bytes("https://alice:secret@example.org/games.csv")
        with self.assertRaises(DisallowedHostError):
            client.get_bytes("https://evil.example.com/games.csv")

    def test_redirect_handler_blocks_off_allowlist_and_http_downgrade(self) -> None:
        handler = _AllowlistRedirectHandler(frozenset({"allowed.example", "cdn.allowed.example"}))
        req = urllib.request.Request("https://allowed.example/data.csv")
        fp = io.BytesIO(b"")

        # Allowed HTTPS redirect within allowlist succeeds
        next_req = handler.redirect_request(req, fp, 302, "Found", {}, "https://cdn.allowed.example/file.csv")
        self.assertIsNotNone(next_req)
        self.assertEqual(next_req.get_header("User-agent"), USER_AGENT)

        # Redirect off allowlist is blocked before connecting
        with self.assertRaises(DisallowedHostError):
            handler.redirect_request(req, fp, 302, "Found", {}, "https://untrusted.example/file.csv")

        # Redirect downgrading to http:// on an allowed host is blocked
        with self.assertRaises(UnsafeURLError):
            handler.redirect_request(req, fp, 301, "Moved", {}, "http://allowed.example/file.csv")

    def test_size_limits_and_generic_user_agent(self) -> None:
        seen_ua: list[str | None] = []

        def fake_transport(req: urllib.request.Request, timeout: float, allowed: frozenset[str]):
            seen_ua.append(req.get_header("User-agent"))
            body = b"x" * 2048
            return 200, {"content-length": str(len(body))}, io.BytesIO(body)

        client = HttpClient(
            allowed_hosts={"example.org"},
            cache_dir=None,
            max_bytes=1024,
            min_delay_seconds=0.0,
            transport=fake_transport,
        )
        with self.assertRaises(ResponseTooLargeError):
            client.get_bytes("https://example.org/too-big")
        self.assertEqual(seen_ua, ["smart-betting-feeds/0.1"])

        # Streaming body exceeding max_bytes without Content-Length header
        def chunked_transport(req: urllib.request.Request, timeout: float, allowed: frozenset[str]):
            return 200, {}, io.BytesIO(b"y" * 1500)

        client2 = HttpClient(
            allowed_hosts={"example.org"},
            cache_dir=None,
            max_bytes=1024,
            min_delay_seconds=0.0,
            transport=chunked_transport,
        )
        with self.assertRaises(ResponseTooLargeError):
            client2.get_bytes("https://example.org/stream-too-big")

    def test_disk_cache_and_polite_delay(self) -> None:
        now = [100.0]
        sleeps: list[float] = []
        calls = [0]

        def clock() -> float:
            return now[0]

        def sleeper(seconds: float) -> None:
            sleeps.append(round(seconds, 3))
            now[0] += seconds

        def transport(req: urllib.request.Request, timeout: float, allowed: frozenset[str]):
            calls[0] += 1
            return 200, {}, io.BytesIO(f"payload-{calls[0]}".encode("utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            client = HttpClient(
                allowed_hosts={"example.org"},
                cache_dir=Path(tmp),
                min_delay_seconds=0.75,
                clock=clock,
                sleeper=sleeper,
                transport=transport,
            )
            first = client.get_text("https://example.org/a")
            now[0] += 0.25
            # Cached hit must not sleep or hit transport
            cached = client.get_text("https://example.org/a")
            self.assertEqual(first, "payload-1")
            self.assertEqual(cached, "payload-1")
            self.assertEqual(calls[0], 1)
            self.assertEqual(sleeps, [])

            # Second distinct URL on same host triggers polite delay (0.75 - 0.25 = 0.5s)
            second = client.get_text("https://example.org/b")
            self.assertEqual(second, "payload-2")
            self.assertEqual(calls[0], 2)
            self.assertEqual(sleeps, [0.5])

    def test_redacts_secret_params_and_skips_cache(self) -> None:
        def failing_transport(req: urllib.request.Request, timeout: float, allowed: frozenset[str]):
            return 401, {}, io.BytesIO(b"unauthorized")

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            client = HttpClient(
                allowed_hosts={"api.the-odds-api.com"},
                cache_dir=cache_dir,
                min_delay_seconds=0.0,
                transport=failing_transport,
            )
            with self.assertRaises(HttpClientError) as ctx:
                client.get_text(
                    "https://api.the-odds-api.com/v4/sports/basketball_nba/odds?apiKey=SUPER_SECRET_123&regions=us",
                    redact_params=frozenset({"apiKey"}),
                )
            self.assertNotIn("SUPER_SECRET_123", str(ctx.exception))
            self.assertIn("apiKey=REDACTED", str(ctx.exception))
            self.assertEqual(list(cache_dir.iterdir()), [])


class SafeUntrustedParsersTests(unittest.TestCase):
    def test_safe_zip_rejects_traversal_symlinks_and_bombs(self) -> None:
        # Path traversal
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../escape.txt", "bad")
        with self.assertRaises(UnsafeContentError):
            SafeZip(buf.getvalue())

        # Symlink entry
        buf2 = io.BytesIO()
        with zipfile.ZipFile(buf2, "w") as zf:
            info = zipfile.ZipInfo("link.txt")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
        with self.assertRaises(UnsafeContentError):
            SafeZip(buf2.getvalue())

        # These methods ignore the byte limit while they unpack.
        for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            packed = io.BytesIO()
            with zipfile.ZipFile(packed, "w", compression=method) as zf:
                zf.writestr("small.txt", "small")
            with self.assertRaises(UnsafeContentError):
                SafeZip(packed.getvalue())

        # Uncompressed byte limit enforcement
        buf3 = io.BytesIO()
        with zipfile.ZipFile(buf3, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("huge.txt", "A" * 5000)
            zf.writestr("huge2.txt", "B" * 5000)
        self.assertEqual(SafeZip(buf3.getvalue(), max_member_bytes=5000).read("huge.txt"), b"A" * 5000)
        with self.assertRaises(ResponseTooLargeError):
            SafeZip(buf3.getvalue(), max_member_bytes=4999).read("huge.txt")
        # Both members fit on their own, but not together.
        archive = SafeZip(buf3.getvalue(), max_total_bytes=9999)
        archive.read("huge.txt")
        with self.assertRaises(ResponseTooLargeError):
            archive.read("huge2.txt")

        buf4 = io.BytesIO()
        with zipfile.ZipFile(buf4, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("README.txt", "0" * (2 * 1024 * 1024))
        with self.assertRaises(UnsafeContentError):
            SafeZip(buf4.getvalue()).read("README.txt")
        with self.assertRaises(UnsafeContentError):
            parse_cricsheet_zip(buf4.getvalue(), default_league="IPL", seasons={2024})

    def test_safe_xml_rejects_doctype_and_entities(self) -> None:
        billion_laughs = b"""<?xml version="1.0"?>
        <!DOCTYPE lolz [
          <!ENTITY lol "lol">
          <!ENTITY lol2 "&lol;&lol;&lol;&lol;">
        ]>
        <rss><channel><title>&lol2;</title></channel></rss>
        """
        # Without a byte order mark, UTF-16 would hide the forbidden words.
        for encoding in ("utf-8", "utf-16", "utf-16-le", "utf-16-be"):
            with self.assertRaises(UnsafeContentError):
                safe_parse_xml(billion_laughs.decode().encode(encoding))

        clean = b'<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel><title>OK</title></channel></rss>'
        root = safe_parse_xml(clean)
        self.assertEqual(root.tag, "rss")


if __name__ == "__main__":
    unittest.main()
