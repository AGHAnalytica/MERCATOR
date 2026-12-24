"""Offline tests for source registry validation and scraper enforcement."""

import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from analytica_mercator.config import SourceEntry, config, load_sources
from analytica_mercator.config._hyperparams.scraping import (
    HTMLHubScraperConfig,
    RSSScraperConfig,
)
from analytica_mercator.scraping import (
    BaseScraper,
    HTMLHubScraper,
    SourceNotAllowedError,
)
from tests.helpers import make_source_entry

ARTICLE_TARGET_HOSTS = {
    "www.bbc.co.uk",
    "www.bbc.com",
    "www.marketwatch.com",
}


def _configured_scraping_hosts() -> set[str]:
    """Collect all hostnames configured across declarative scraper sources."""
    configured_urls: list[str] = []
    for source_cfg in config.hyperparams.scraping.sources.values():
        if isinstance(source_cfg, RSSScraperConfig):
            configured_urls.extend(source_cfg.rss_feeds)
        elif isinstance(source_cfg, HTMLHubScraperConfig):
            configured_urls.append(source_cfg.base_url)
            configured_urls.extend(source_cfg.hub_urls)
    return {BaseScraper._extract_hostname(url) for url in configured_urls} | (
        ARTICLE_TARGET_HOSTS
    )


class _MinimalScraper(BaseScraper):
    """Concrete scraper used to exercise the base-class request guards."""

    def run(self) -> pd.DataFrame:
        """Return an empty frame; these tests exercise fetch methods directly."""
        return pd.DataFrame(columns=self.ARTICLE_COLUMNS)


def _source_document(
    domain: str = "example.com", **entry_overrides: Any
) -> dict[str, Any]:
    """Build a minimal valid YAML document for one source.

    Args:
        domain: Source hostname stored in the entry.
        **entry_overrides: Fields replacing the minimal entry's defaults.

    Returns:
        A versioned source-registry document.
    """
    entry: dict[str, Any] = {
        "name": "Example",
        "domain": domain,
        "status": "allowed",
        "method": "scraping",
        "robots": {
            "url": "https://example.com/robots.txt",
            "browser_checked": False,
        },
        "tos": {},
        "paywall": False,
        "checked_by": "test",
        "checked_at": "2026-01-01",
    }
    entry.update(entry_overrides)
    return {"version": 1, "sources": {"example": entry}}


def _write_yaml(path: Path, document: Any) -> Path:
    """Write a YAML test document to ``path`` and return the path."""
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _make_scraper(
    tmp_path: Path, source_registry: dict[str, SourceEntry] | None = None
) -> _MinimalScraper:
    """Create a scraper with isolated history and a mocked sync network layer."""
    scraper = _MinimalScraper(
        history_file=str(tmp_path / "history.parquet"),
        source_registry=source_registry,
    )
    scraper.session.get = MagicMock()
    return scraper


def _entry(
    domain: str,
    status: str = "allowed",
    *,
    method: str | None = None,
    fetch_delay: float | None = None,
    user_agent: str | None = None,
) -> SourceEntry:
    """Create a valid source entry for scraper-guard tests."""
    return make_source_entry(
        domain,
        status=status,
        method=method,
        fetch_delay=fetch_delay,
        user_agent=user_agent,
    )


def test_repository_registry_loads_and_matches_config() -> None:
    """Load the checked-in registry and verify its active scraper hosts."""
    sources = load_sources()

    assert sources == config.source_registry
    assert sources.keys() >= _configured_scraping_hosts()
    for hostname in sources:
        parsed = urlsplit(f"https://{hostname}")
        assert hostname == hostname.lower()
        assert "://" not in hostname
        assert "/" not in hostname
        assert ":" not in hostname
        assert parsed.hostname == hostname
        assert not parsed.path
        assert parsed.port is None


def test_custom_yaml_loads_and_normalizes_domain_key(tmp_path: Path) -> None:
    """Normalize a valid custom registry's uppercase hostname."""
    registry_path = _write_yaml(
        tmp_path / "custom.yaml", _source_document(domain="EXAMPLE.COM")
    )

    sources = load_sources(registry_path)

    assert list(sources) == ["example.com"]
    assert sources["example.com"].domain == "example.com"


def test_loader_rejects_invalid_status(tmp_path: Path) -> None:
    """Reject status values outside the schema's configured literal values."""
    registry_path = _write_yaml(
        tmp_path / "invalid-status.yaml",
        _source_document(status="pending_approval"),
    )

    with pytest.raises(ValidationError, match="status"):
        load_sources(registry_path)


@pytest.mark.parametrize(
    "domain",
    [
        "https://example.com",
        "example.com/news",
        "example.com\\news",
        "example.com.",
        "example.com:8443",
        "",
        "   ",
        "[invalid",
    ],
)
def test_loader_rejects_malformed_domains(tmp_path: Path, domain: str) -> None:
    """Reject URLs, non-hostname values, and empty registry domains."""
    registry_path = _write_yaml(
        tmp_path / "invalid-domain.yaml", _source_document(domain=domain)
    )

    with pytest.raises(ValidationError):
        load_sources(registry_path)


def test_loader_rejects_case_insensitive_duplicate_domains(tmp_path: Path) -> None:
    """Reject duplicate hostnames even when their source keys differ by case."""
    first = _source_document(domain="Example.com")["sources"]["example"]
    second = _source_document(domain="example.COM")["sources"]["example"]
    registry_path = _write_yaml(
        tmp_path / "duplicates.yaml",
        {"version": 1, "sources": {"first": first, "second": second}},
    )

    with pytest.raises(ValidationError, match="Duplicate source domains"):
        load_sources(registry_path)


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "- not a mapping",
        "version: 1\n",
        "version: 1\nsources: []\n",
    ],
)
def test_loader_rejects_invalid_yaml_roots(tmp_path: Path, contents: str) -> None:
    """Reject empty, non-mapping, or structurally incomplete YAML roots."""
    registry_path = tmp_path / "invalid-root.yaml"
    registry_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValidationError):
        load_sources(registry_path)


@pytest.mark.parametrize("missing_field", ["checked_by", "checked_at"])
def test_loader_rejects_missing_required_fields(
    tmp_path: Path, missing_field: str
) -> None:
    """Require the registry audit fields on every source."""
    document = _source_document()
    del document["sources"]["example"][missing_field]
    registry_path = _write_yaml(tmp_path / "missing-field.yaml", document)

    with pytest.raises(ValidationError, match=missing_field):
        load_sources(registry_path)


@pytest.mark.parametrize(
    "field_overrides",
    [
        {"robots": {"url": None, "browser_checked": False}},
        {"fetch_delay": -0.1},
        {"method": "none", "status": "allowed"},
        {"user_agent": "   "},
        {"unexpected_extra_field": True},
    ],
)
def test_loader_rejects_invalid_policy_values(
    tmp_path: Path, field_overrides: dict[str, Any]
) -> None:
    """Reject invalid robots types, negative delays, blank UA, and extra fields."""
    registry_path = _write_yaml(
        tmp_path / "invalid-policy.yaml", _source_document(**field_overrides)
    )

    with pytest.raises(ValidationError):
        load_sources(registry_path)


def test_loader_rejects_unsupported_version(tmp_path: Path) -> None:
    """Reject registry files whose schema version is not 1."""
    document = _source_document()
    document["version"] = 2
    registry_path = _write_yaml(tmp_path / "unsupported-version.yaml", document)

    with pytest.raises(ValidationError, match="version"):
        load_sources(registry_path)


def test_loader_raises_for_missing_registry(tmp_path: Path) -> None:
    """Raise ``FileNotFoundError`` for a missing custom registry path."""
    with pytest.raises(FileNotFoundError):
        load_sources(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("hostname", "status"),
    [
        ("missing.example", None),
        ("forbidden.example", "forbidden"),
        ("licensed.example", "license_required"),
        ("unreviewed.example", "unknown"),
    ],
)
def test_fetch_html_rejects_unregistered_or_non_allowed_sources(
    tmp_path: Path, hostname: str, status: str | None
) -> None:
    """Raise before any HTTP request when the source is not allowed."""
    registry = {} if status is None else {hostname: _entry(hostname, status)}
    scraper = _make_scraper(tmp_path, registry)

    with pytest.raises(SourceNotAllowedError) as error:
        scraper.fetch_html(f"https://{hostname}/article")

    assert hostname in str(error.value)
    assert ("not registered" if status is None else status) in str(error.value)
    scraper.session.get.assert_not_called()


def test_default_scraper_rejects_real_non_allowed_source(tmp_path: Path) -> None:
    """Use the repository registry by default and reject CNBC without HTTP."""
    scraper = _make_scraper(tmp_path)

    with pytest.raises(SourceNotAllowedError, match="forbidden"):
        scraper.fetch_html("https://www.cnbc.com/2026/01/01/example.html")

    scraper.session.get.assert_not_called()


@pytest.mark.parametrize(
    ("hostname", "status"),
    [
        ("missing.example", None),
        ("blocked.example", "forbidden"),
    ],
)
@pytest.mark.asyncio
async def test_concurrent_fetch_rejects_batch_before_opening_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hostname: str, status: str | None
) -> None:
    """Validate every URL before constructing an asynchronous HTTP session."""
    registry = (
        {"allowed.example": _entry("allowed.example")}
        if status is None
        else {
            "allowed.example": _entry("allowed.example"),
            hostname: _entry(hostname, status),
        }
    )
    scraper = _make_scraper(tmp_path, registry)
    client_session = MagicMock()
    monkeypatch.setattr(
        "analytica_mercator.scraping.base_scraper.aiohttp.ClientSession",
        client_session,
    )
    urls = [
        "https://allowed.example/first",
        f"https://{hostname}/second",
    ]

    with pytest.raises(SourceNotAllowedError, match=hostname):
        await scraper.fetch_urls_concurrently(urls)

    client_session.assert_not_called()


@pytest.mark.parametrize(
    ("hostname", "status"),
    [
        ("missing.example", None),
        ("blocked.example", "forbidden"),
    ],
)
def test_rss_pipeline_rejects_feed_before_fetching(
    tmp_path: Path, hostname: str, status: str | None
) -> None:
    """Reject unregistered or non-allowed feeds before calling ``fetch_html``."""
    registry = {} if status is None else {hostname: _entry(hostname, status)}
    scraper = _make_scraper(tmp_path, registry)
    scraper.fetch_html = MagicMock()
    scraper.session.get = MagicMock()

    with pytest.raises(SourceNotAllowedError, match=hostname):
        scraper._run_rss_pipeline([f"https://{hostname}/feed.xml"], "Example")

    scraper.fetch_html.assert_not_called()
    scraper.session.get.assert_not_called()


@pytest.mark.parametrize(
    ("hostname", "status"),
    [
        ("missing.example", None),
        ("blocked.example", "forbidden"),
    ],
)
def test_html_hub_scraper_rejects_hub_before_fetching(
    tmp_path: Path, hostname: str, status: str | None
) -> None:
    """Reject unregistered or non-allowed HTML hubs before calling ``fetch_html``."""
    registry = {} if status is None else {hostname: _entry(hostname, status)}
    scraper = HTMLHubScraper(
        source_name="ExampleHub",
        base_url=f"https://{hostname}",
        hub_urls=[f"https://{hostname}/business"],
        history_file=str(tmp_path / "history.parquet"),
        source_registry=registry,
    )
    scraper.fetch_html = MagicMock()
    scraper.session.get = MagicMock()

    with pytest.raises(SourceNotAllowedError, match=hostname):
        scraper.run()

    scraper.fetch_html.assert_not_called()
    scraper.session.get.assert_not_called()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://EXAMPLE.COM:8443/news", "example.com"),
        ("WWW.Example.com", "www.example.com"),
    ],
)
def test_extract_hostname_normalizes_inputs(value: str, expected: str) -> None:
    """Normalize URL and bare-hostname inputs to lowercase hostnames."""
    assert BaseScraper._extract_hostname(value) == expected


@pytest.mark.parametrize("value", ["", "   ", "https://", "https://[invalid"])
def test_extract_hostname_rejects_unparseable_inputs(value: str) -> None:
    """Raise ``ValueError`` when an input has no parseable hostname."""
    with pytest.raises(ValueError):
        BaseScraper._extract_hostname(value)


def test_robots_parser_cache_uses_hostname_not_netloc(tmp_path: Path) -> None:
    """Share one parser across scheme and port variations of a hostname."""
    scraper = _make_scraper(tmp_path, {"example.com": _entry("example.com")})
    scraper.session.get = MagicMock(
        return_value=MagicMock(
            status_code=200,
            text="User-agent: *\nDisallow:\n",
        )
    )

    first = scraper._get_robots_parser("https://Example.com:443/a")
    second = scraper._get_robots_parser("http://example.com/b")

    assert first is second
    assert set(scraper._robots_parsers) == {"example.com"}
    scraper.session.get.assert_called_once_with(
        "https://example.com:443/robots.txt", timeout=scraper.request_timeout
    )


def test_robots_parser_429_warns_and_disallows_all(tmp_path: Path, caplog: Any) -> None:
    """Log a warning and deny URLs when the robots endpoint rate-limits."""
    scraper = _make_scraper(tmp_path, {"example.com": _entry("example.com")})
    scraper.session.get = MagicMock(return_value=MagicMock(status_code=429, text=""))
    caplog.set_level(logging.WARNING, logger="analytica_mercator.scraping.base_scraper")

    parser = scraper._get_robots_parser("https://example.com/article")

    assert any(record.levelno == logging.WARNING for record in caplog.records)
    assert "429" in caplog.text
    assert not parser.can_fetch("test-agent", "https://example.com/article")


def test_source_registry_di_normalizes_keys_and_is_source_allowed(
    tmp_path: Path,
) -> None:
    """Normalize injected registry keys and expose non-raising allowance checks."""
    scraper = _make_scraper(
        tmp_path,
        {
            "EXAMPLE.COM": _entry("example.com"),
            "blocked.example": _entry("blocked.example", "forbidden"),
        },
    )

    assert scraper.is_source_allowed("https://example.com/news")
    assert scraper.is_source_allowed("EXAMPLE.COM")
    assert not scraper.is_source_allowed("https://blocked.example/news")
    assert not scraper.is_source_allowed("https://unknown.example/news")
    assert not scraper.is_source_allowed("https://")


@patch("analytica_mercator.scraping.base_scraper.time.sleep")
def test_fetch_html_applies_registry_fetch_delay_and_user_agent(
    mock_sleep: MagicMock, tmp_path: Path
) -> None:
    """Apply per-source ``fetch_delay`` and ``user_agent`` overrides on fetch."""
    custom_ua = "MERCATOR-SEC/1.0 (contact: analytica@agh.edu.pl)"
    entry = _entry(
        "allowed.example",
        method="api",
        fetch_delay=2.5,
        user_agent=custom_ua,
    )
    scraper = _MinimalScraper(
        history_file=str(tmp_path / "history.parquet"),
        fetch_delay=0.1,
        source_registry={"allowed.example": entry},
    )

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/robots.txt"):
            return MagicMock(status_code=200, text="User-agent: *\nDisallow:\n")
        return MagicMock(status_code=200, text="<html>ok</html>", headers={})

    scraper.session.get = MagicMock(side_effect=fake_get)

    body = scraper.fetch_html("https://allowed.example/data")

    assert body == "<html>ok</html>"
    mock_sleep.assert_called_once_with(2.5)
    assert scraper.session.get.call_count == 2
    for call in scraper.session.get.call_args_list:
        assert call.kwargs["headers"] == {"User-Agent": custom_ua}


@patch("analytica_mercator.scraping.base_scraper.time.sleep")
def test_fetch_html_blocks_cross_host_redirect_to_forbidden_source(
    mock_sleep: MagicMock, tmp_path: Path
) -> None:
    """Reject a 302 redirect to a forbidden host before contacting that host."""
    scraper = _MinimalScraper(
        history_file=str(tmp_path / "history.parquet"),
        fetch_delay=0.0,
        source_registry={
            "allowed.example": _entry("allowed.example"),
            "blocked.example": _entry("blocked.example", "forbidden"),
        },
    )

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/robots.txt"):
            return MagicMock(status_code=200, text="User-agent: *\nDisallow:\n")
        if url == "https://allowed.example/start":
            return MagicMock(
                status_code=302,
                text="",
                headers={"Location": "https://blocked.example/secret"},
            )
        raise AssertionError(f"Unexpected request to disallowed URL: {url}")

    scraper.session.get = MagicMock(side_effect=fake_get)

    with pytest.raises(SourceNotAllowedError, match="blocked.example"):
        scraper.fetch_html("https://allowed.example/start")

    requested = [call.args[0] for call in scraper.session.get.call_args_list]
    assert "https://blocked.example/secret" not in requested


@patch("analytica_mercator.scraping.base_scraper.time.sleep")
def test_fetch_html_follows_allowed_relative_redirect(
    mock_sleep: MagicMock, tmp_path: Path
) -> None:
    """Follow a relative 301 redirect on the same allowed host."""
    scraper = _MinimalScraper(
        history_file=str(tmp_path / "history.parquet"),
        fetch_delay=0.0,
        source_registry={"allowed.example": _entry("allowed.example")},
    )

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/robots.txt"):
            return MagicMock(status_code=200, text="User-agent: *\nDisallow:\n")
        if url == "https://allowed.example/old":
            return MagicMock(status_code=301, text="", headers={"Location": "/new"})
        return MagicMock(status_code=200, text="<html>new</html>", headers={})

    scraper.session.get = MagicMock(side_effect=fake_get)

    assert scraper.fetch_html("https://allowed.example/old") == "<html>new</html>"


@pytest.mark.asyncio
async def test_concurrent_fetch_applies_registry_policy_and_blocks_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce registry ``fetch_delay``, ``user_agent``, and redirect blocking async."""
    custom_ua = "MERCATOR-Async/1.0"
    scraper = _make_scraper(
        tmp_path,
        {
            "allowed.example": _entry(
                "allowed.example", fetch_delay=1.5, user_agent=custom_ua
            ),
            "blocked.example": _entry("blocked.example", "forbidden"),
        },
    )
    scraper.session.get = MagicMock(
        return_value=MagicMock(status_code=200, text="User-agent: *\nDisallow:\n")
    )
    seen_calls: list[tuple[str, dict[str, Any]]] = []

    class _RedirectResponse:
        def __init__(self, status: int, headers: dict[str, str], body: str) -> None:
            self.status = status
            self.headers = headers
            self._body = body

        async def __aenter__(self) -> "_RedirectResponse":
            return self

        async def __aexit__(self, *exc_info: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        async def text(self) -> str:
            return self._body

    class _FakeSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *exc_info: Any) -> None:
            return None

        def get(self, url: str, **kwargs: Any) -> _RedirectResponse:
            seen_calls.append((url, kwargs))
            if url.endswith("/redirect"):
                return _RedirectResponse(
                    302, {"Location": "https://blocked.example/article"}, ""
                )
            return _RedirectResponse(200, {}, "<html>ok</html>")

    monkeypatch.setattr(
        "analytica_mercator.scraping.base_scraper.aiohttp.ClientSession", _FakeSession
    )

    with patch(
        "analytica_mercator.scraping.base_scraper.asyncio.sleep", new=AsyncMock()
    ) as mock_sleep:
        results = await scraper.fetch_urls_concurrently(["https://allowed.example/ok"])
        assert results == [("https://allowed.example/ok", "<html>ok</html>")]
        mock_sleep.assert_awaited_once_with(1.5)
        assert seen_calls[0][1]["headers"] == {"User-Agent": custom_ua}
        assert seen_calls[0][1]["allow_redirects"] is False

        with pytest.raises(SourceNotAllowedError, match="blocked.example"):
            await scraper.fetch_urls_concurrently(["https://allowed.example/redirect"])

    assert all("blocked.example" not in url for url, _ in seen_calls)
