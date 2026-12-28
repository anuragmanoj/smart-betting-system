"""HTTPS-only stdlib HTTP client with host allowlist, disk cache, and safe parsers."""
from __future__ import annotations

import hashlib
import io
import os
import stat
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Callable, Iterator

USER_AGENT = "smart-betting-feeds/0.1"

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "raw.githubusercontent.com",
        "www.retrosheet.org",
        "cricsheet.org",
        "feeds.bbci.co.uk",
        "www.espn.com",
        "www.theguardian.com",
        "api.the-odds-api.com",
        "www.valuebetennis.com",
        "huggingface.co",
        "betfair-datascientists.github.io",
        # The soccer archive is served through a redirect to Google storage.
        "www.kaggle.com",
        "storage.googleapis.com",
    }
)

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


class HttpClientError(RuntimeError):
    """Base error raised by the restricted HTTP client."""


class UnsafeURLError(HttpClientError):
    """Raised when a URL is non-HTTPS or contains embedded credentials."""


class DisallowedHostError(HttpClientError):
    """Raised when a request or redirect targets a host outside the allowlist."""


class ResponseTooLargeError(HttpClientError):
    """Raised when a response or archive exceeds configured byte bounds."""


class UnsafeContentError(HttpClientError):
    """Raised when downloaded ZIP or XML content fails safety checks."""


def validate_url(url: str, allowed_hosts: frozenset[str]) -> urllib.parse.SplitResult:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise UnsafeURLError(f"Only https:// URLs are permitted, got scheme {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise UnsafeURLError("Embedded URL credentials are not permitted")
    host = (parsed.hostname or "").lower()
    if not host:
        raise UnsafeURLError("URL is missing a hostname")
    if host not in allowed_hosts:
        raise DisallowedHostError(f"Host {host!r} is not in the allowlist")
    return parsed


def redact_url(url: str, redact_params: frozenset[str]) -> str:
    if not redact_params:
        return url
    parsed = urllib.parse.urlsplit(url)
    if not parsed.query:
        return url
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    cleaned = [(k, "REDACTED" if k in redact_params else v) for k, v in pairs]
    new_query = urllib.parse.urlencode(cleaned)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment))


class _AllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_hosts: frozenset[str], max_redirects: int = 5) -> None:
        super().__init__()
        self._allowed_hosts = allowed_hosts
        self._max_redirects = max_redirects
        self._redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        self._redirect_count += 1
        if self._redirect_count > self._max_redirects:
            raise HttpClientError(f"Too many redirects (> {self._max_redirects})")
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_url(resolved, self._allowed_hosts)
        redirected = super().redirect_request(req, fp, code, msg, headers, resolved)
        if redirected is not None:
            redirected.add_unredirected_header("User-Agent", USER_AGENT)
        return redirected


class HttpClient:
    """Small HTTPS-only client with allowlist, size limit, polite delay, and disk cache."""

    def __init__(
        self,
        *,
        allowed_hosts: frozenset[str] | set[str] = DEFAULT_ALLOWED_HOSTS,
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        timeout_seconds: float = 25.0,
        max_bytes: int = 64 * 1024 * 1024,
        min_delay_seconds: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        transport: Callable[[urllib.request.Request, float, frozenset[str]], tuple[int, dict[str, str], io.BufferedIOBase]] | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if min_delay_seconds < 0:
            raise ValueError("min_delay_seconds cannot be negative")
        self.allowed_hosts: frozenset[str] = frozenset(h.lower() for h in allowed_hosts)
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.min_delay_seconds = min_delay_seconds
        self._clock = clock
        self._sleep = sleeper
        self._transport = transport
        self._last_request_by_host: dict[str, float] = {}

    def _cache_path(self, url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.bin"

    def _read_cache(self, url: str, ttl_seconds: float | None) -> bytes | None:
        path = self._cache_path(url)
        if path is None or not path.is_file():
            return None
        try:
            st = path.stat()
            if st.st_size > self.max_bytes:
                raise ResponseTooLargeError(f"Cached response exceeds max_bytes ({st.st_size} > {self.max_bytes})")
            if ttl_seconds is not None and (time.time() - st.st_mtime) > ttl_seconds:
                return None
            return path.read_bytes()
        except OSError:
            return None

    def _write_cache(self, url: str, payload: bytes) -> None:
        path = self._cache_path(url)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _enforce_polite_delay(self, host: str) -> None:
        if self.min_delay_seconds <= 0:
            return
        now = self._clock()
        prev = self._last_request_by_host.get(host)
        if prev is not None:
            elapsed = now - prev
            if elapsed < self.min_delay_seconds:
                self._sleep(self.min_delay_seconds - elapsed)
        self._last_request_by_host[host] = self._clock()

    def get_bytes(
        self,
        url: str,
        *,
        use_cache: bool = True,
        ttl_seconds: float | None = None,
        max_bytes: int | None = None,
        redact_params: frozenset[str] = frozenset(),
    ) -> bytes:
        parsed = validate_url(url, self.allowed_hosts)
        host = (parsed.hostname or "").lower()
        effective_max = self.max_bytes if max_bytes is None else min(max_bytes, self.max_bytes)
        safe_display_url = redact_url(url, redact_params)

        # Never persist responses from requests carrying secret parameters on disk.
        allow_disk_cache = use_cache and not redact_params
        if allow_disk_cache:
            cached = self._read_cache(url, ttl_seconds)
            if cached is not None:
                if len(cached) > effective_max:
                    raise ResponseTooLargeError(
                        f"Cached payload for {safe_display_url} exceeds limit ({len(cached)} > {effective_max})"
                    )
                return cached

        self._enforce_polite_delay(host)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "*/*",
            },
            method="GET",
        )

        try:
            if self._transport is not None:
                status, headers, stream = self._transport(req, self.timeout_seconds, self.allowed_hosts)
                with stream:
                    data = self._read_bounded(stream, headers, effective_max, safe_display_url)
            else:
                handler = _AllowlistRedirectHandler(self.allowed_hosts)
                opener = urllib.request.build_opener(handler)
                with opener.open(req, timeout=self.timeout_seconds) as resp:
                    status = getattr(resp, "status", 200)
                    final_url = resp.geturl()
                    validate_url(final_url, self.allowed_hosts)
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    data = self._read_bounded(resp, headers, effective_max, safe_display_url)
            if status >= 400:
                raise HttpClientError(f"HTTP {status} when fetching {safe_display_url}")
        except (UnsafeURLError, DisallowedHostError, ResponseTooLargeError, HttpClientError):
            raise
        except urllib.error.HTTPError as exc:
            raise HttpClientError(f"HTTP {exc.code} when fetching {safe_display_url}") from None
        except urllib.error.URLError as exc:
            raise HttpClientError(f"Network error fetching {safe_display_url}: {exc.reason}") from None

        if allow_disk_cache:
            self._write_cache(url, data)
        return data

    def get_text(
        self,
        url: str,
        *,
        encoding: str = "utf-8-sig",
        use_cache: bool = True,
        ttl_seconds: float | None = None,
        max_bytes: int | None = None,
        redact_params: frozenset[str] = frozenset(),
    ) -> str:
        raw = self.get_bytes(
            url,
            use_cache=use_cache,
            ttl_seconds=ttl_seconds,
            max_bytes=max_bytes,
            redact_params=redact_params,
        )
        return raw.decode(encoding, errors="replace")

    @staticmethod
    def _read_bounded(
        stream: io.BufferedIOBase,
        headers: dict[str, str],
        max_bytes: int,
        display_url: str,
    ) -> bytes:
        cl_raw = headers.get("content-length") or headers.get("Content-Length")
        if cl_raw is not None:
            try:
                declared = int(cl_raw)
            except ValueError:
                declared = -1
            if declared > max_bytes:
                raise ResponseTooLargeError(
                    f"Content-Length {declared} exceeds limit {max_bytes} for {display_url}"
                )
        chunks: list[bytes] = []
        total = 0
        chunk_size = 65536
        while True:
            piece = stream.read(chunk_size)
            if not piece:
                break
            total += len(piece)
            if total > max_bytes:
                raise ResponseTooLargeError(
                    f"Response body exceeded limit {max_bytes} bytes for {display_url}"
                )
            chunks.append(piece)
        return b"".join(chunks)


def safe_iter_zip_members(
    archive_bytes: bytes,
    *,
    suffix_filter: str | None = None,
    max_members: int = 6000,
    max_member_bytes: int = 32 * 1024 * 1024,
    max_total_uncompressed_bytes: int = 128 * 1024 * 1024,
    max_compression_ratio: float = 200.0,
) -> Iterator[tuple[str, bytes]]:
    """Read untrusted ZIP archives purely in memory with zip-bomb and path protections."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise UnsafeContentError(f"Invalid ZIP archive: {exc}") from None

    with zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise UnsafeContentError(f"ZIP archive has too many entries ({len(infos)} > {max_members})")

        total_uncompressed = 0
        for info in infos:
            name = info.filename
            norm = name.replace("\\", "/")
            parts = [p for p in norm.split("/") if p]
            if norm.startswith("/") or ":" in norm or ".." in parts:
                raise UnsafeContentError(f"Unsafe path in ZIP archive: {name!r}")
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if unix_mode and stat.S_ISLNK(unix_mode):
                raise UnsafeContentError(f"Symlink entry rejected in ZIP archive: {name!r}")
            if info.is_dir():
                continue
            if suffix_filter is not None and not name.lower().endswith(suffix_filter.lower()):
                continue
            if info.file_size > max_member_bytes:
                raise ResponseTooLargeError(
                    f"ZIP member {name!r} declared size {info.file_size} exceeds {max_member_bytes}"
                )
            if info.compress_size > 0 and (info.file_size / info.compress_size) > max_compression_ratio and info.file_size > 1024 * 1024:
                raise UnsafeContentError(f"Suspicious compression ratio on ZIP member {name!r}")

            chunks: list[bytes] = []
            member_bytes = 0
            with zf.open(info, "r") as handle:
                while True:
                    block = handle.read(65536)
                    if not block:
                        break
                    member_bytes += len(block)
                    total_uncompressed += len(block)
                    if member_bytes > max_member_bytes:
                        raise ResponseTooLargeError(
                            f"ZIP member {name!r} exceeded uncompressed limit {max_member_bytes}"
                        )
                    if total_uncompressed > max_total_uncompressed_bytes:
                        raise ResponseTooLargeError(
                            f"ZIP archive exceeded total uncompressed limit {max_total_uncompressed_bytes}"
                        )
                    chunks.append(block)
            compressed = max(info.compress_size, 1)
            if member_bytes > 1024 * 1024 and (member_bytes / compressed) > max_compression_ratio:
                raise UnsafeContentError(f"Decompressed ratio on {name!r} exceeded safety threshold")
            yield name, b"".join(chunks)


def safe_parse_xml(xml_bytes: bytes, *, max_bytes: int = 2 * 1024 * 1024) -> ET.Element:
    """Parse untrusted RSS/Atom XML safely, rejecting DTDs, entities, and oversized inputs."""
    if len(xml_bytes) > max_bytes:
        raise ResponseTooLargeError(f"XML document size {len(xml_bytes)} exceeds limit {max_bytes}")
    # Reject UTF-16/UTF-32 BOMs that could hide DTD declarations from byte scans,
    # or decode first before scanning.
    for bom in (b"\xff\xfe", b"\xfe\xff", b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"):
        if xml_bytes.startswith(bom):
            raise UnsafeContentError("UTF-16/UTF-32 XML encodings are not permitted")
    upper_probe = xml_bytes.upper()
    if b"<!DOCTYPE" in upper_probe or b"<!ENTITY" in upper_probe:
        raise UnsafeContentError("XML DTD and ENTITY declarations are forbidden")
    try:
        return ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise UnsafeContentError(f"Malformed XML: {exc}") from None
