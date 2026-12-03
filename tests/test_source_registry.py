"""Offline tests for source registry validation and scraper enforcement."""

import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import urlsplit

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from analytica_mercator.config import SourceEntry, config, load_sources
from analytica_mercator.scraping import BaseScraper, SourceNotAllowedError

ACTIVE_SCRAPER_HOSTS = {
    "www.cnbc.com",
    "apnews.com",
    "feeds.bbci.co.uk",
    "www.bbc.co.uk",
    "www.bbc.com",
    "feeds.content.dowjones.io",
    "www.marketwatch.com",
    "biznes.pap.pl",
    "www.bankier.pl",
}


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


def _entry(domain: str, status: str = "allowed") -> SourceEntry:
    """Create a valid source entry for scraper-guard tests."""
    document = _source_document(domain)
    source = document["sources"]["example"]
    source["status"] = status
    return SourceEntry.model_validate(source)


def test_repository_registry_loads_and_matches_config() -> None:
    """Load the checked-in registry and verify its active scraper hosts."""
    sources = load_sources()

    assert sources == config.source_registry
    assert sources.keys() >= ACTIVE_SCRAPER_HOSTS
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
    ],
)
def test_loader_rejects_invalid_policy_values(
    tmp_path: Path, field_overrides: dict[str, Any]
) -> None:
    """Reject an invalid robots URL type and a negative fetch delay."""
    registry_path = _write_yaml(
        tmp_path / "invalid-policy.yaml", _source_document(**field_overrides)
    )

    with pytest.raises(ValidationError):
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

    with pytest.raises(SourceNotAllowedError, match=hostname):
        scraper._run_rss_pipeline([f"https://{hostname}/feed.xml"], "Example")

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
