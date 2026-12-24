"""Tests for BaseScraper modularity, deduplication and robots.txt compliance."""

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
import requests
from pydantic import ValidationError

from analytica_mercator.config._hyperparams.scraping import (
    CustomScraperConfig,
    HTMLHubScraperConfig,
    RSSScraperConfig,
    ScrapingHyperparams,
)
from analytica_mercator.scraping import (
    BaseScraper,
    HTMLHubScraper,
    RSSScraper,
    SourceNotAllowedError,
    build_scraper,
    build_scrapers_from_config,
    register_scraper,
    run_real_scrapers,
)
from tests.helpers import make_source_entry

ROBOTS_TXT = "User-agent: *\nDisallow: /private/\nCrawl-delay: 3\n"


class _DummySocialScraper(BaseScraper):
    """Example non-HTML scraper (e.g., Twitter/X or wire feed) using
    process_text_item.
    """

    def __init__(self, history_file: str, posts: list[dict[str, str]]) -> None:
        super().__init__(
            history_file=history_file, min_content_length=20, fetch_delay=0.0
        )
        self.posts = posts

    def run(self) -> pd.DataFrame:
        rows = []
        for post in self.posts:
            item = self.process_text_item(
                source=post["source"],
                url=post["url"],
                raw_title=post["title"],
                raw_date=post["date"],
                raw_text=post["text"],
            )
            if item:
                rows.append(item)
        self.save_history()
        if not rows:
            return pd.DataFrame(columns=self.ARTICLE_COLUMNS)
        return pd.DataFrame(rows)[self.ARTICLE_COLUMNS]


def test_text_scraper_pipeline_and_deduplication(tmp_path):
    history_path = str(tmp_path / "scraped_history.parquet")
    posts = [
        {
            "source": "Twitter",
            "url": "https://x.com/fed/status/1",
            "title": "Fed announcement",
            "date": "2026-06-04T12:00:00Z",
            "text": "Federal Reserve signals rate cut expectations in Q3.",
        },
        # Duplicate content under a different URL -> skipped by doc_hash
        {
            "source": "Twitter",
            "url": "https://x.com/repost/status/2",
            "title": "Repost",
            "date": "2026-06-04T12:05:00Z",
            "text": "Federal Reserve signals rate cut expectations in Q3!",
        },
        # Too short (< 20 chars) -> skipped
        {
            "source": "Twitter",
            "url": "https://x.com/short/status/3",
            "title": "Short",
            "date": "2026-06-04T12:10:00Z",
            "text": "Too short.",
        },
    ]

    scraper = _DummySocialScraper(history_file=history_path, posts=posts)
    df = scraper.run()

    assert len(df) == 1
    assert list(df.columns) == BaseScraper.ARTICLE_COLUMNS
    assert df.iloc[0]["source"] == "Twitter"
    assert df.iloc[0]["url"] == "https://x.com/fed/status/1"

    # Re-running with the same history file skips already-seen items
    scraper_second = _DummySocialScraper(history_file=history_path, posts=posts)
    assert scraper_second.run().empty


def test_scrapers_sharing_history_file_keep_each_others_rows(tmp_path):
    history_path = str(tmp_path / "scraped_history.parquet")
    post = {
        "source": "WireAPI",
        "title": "Headline",
        "date": "2026-06-04T10:00:00Z",
    }
    # Both instances are created before either runs, as in run_real_scrapers
    first = _DummySocialScraper(
        history_file=history_path,
        posts=[
            {
                **post,
                "url": "https://first.example.com/1",
                "text": "ECB keeps deposit rate unchanged at 2 percent.",
            }
        ],
    )
    second = _DummySocialScraper(
        history_file=history_path,
        posts=[
            {
                **post,
                "url": "https://second.example.com/1",
                "text": "OPEC+ announces deep crude oil production cuts.",
            }
        ],
    )

    first.run()
    second.run()

    saved_urls = set(pd.read_parquet(history_path)["url"])
    assert saved_urls == {
        "https://first.example.com/1",
        "https://second.example.com/1",
    }


def test_run_real_scrapers_accepts_custom_scrapers(tmp_path):
    history_path = str(tmp_path / "scraped_history.parquet")
    posts = [
        {
            "source": "WireAPI",
            "url": "https://wire.example.com/1",
            "title": "OPEC output cut",
            "date": "2026-06-04T10:00:00Z",
            "text": "OPEC+ unexpectedly announces deep crude oil production cuts.",
        }
    ]
    custom = _DummySocialScraper(history_file=history_path, posts=posts)
    combined = run_real_scrapers(scrapers=[custom])

    assert len(combined) == 1
    assert combined.iloc[0]["source"] == "WireAPI"


def _scraper_with_robots(
    tmp_path, robots_status: int = 200, robots_text: str = ROBOTS_TXT
) -> _DummySocialScraper:
    """Build a scraper whose session serves a canned robots.txt and page body."""
    scraper = _DummySocialScraper(
        history_file=str(tmp_path / "history.parquet"), posts=[]
    )
    scraper.source_registry = {
        domain: make_source_entry(domain) for domain in ("example.com", "other.com")
    }

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/robots.txt"):
            return MagicMock(status_code=robots_status, text=robots_text)
        return MagicMock(status_code=200, text=f"<html>{url}</html>", headers={})

    scraper.session.get = MagicMock(side_effect=fake_get)
    return scraper


def _requested_urls(scraper: BaseScraper) -> list[str]:
    """Return every URL passed to the scraper's mocked ``session.get``."""
    return [call.args[0] for call in scraper.session.get.call_args_list]


@patch("analytica_mercator.scraping.base_scraper.time.sleep")
def test_fetch_html_skips_disallowed_urls(mock_sleep, tmp_path):
    scraper = _scraper_with_robots(tmp_path)

    assert scraper.fetch_html("https://example.com/private/page") is None
    assert scraper.fetch_html("https://example.com/public/page") == (
        "<html>https://example.com/public/page</html>"
    )
    assert "https://example.com/private/page" not in _requested_urls(scraper)


@patch("analytica_mercator.scraping.base_scraper.time.sleep")
def test_robots_txt_is_fetched_once_per_domain(mock_sleep, tmp_path):
    scraper = _scraper_with_robots(tmp_path)

    scraper.fetch_html("https://example.com/a")
    scraper.fetch_html("https://example.com/b")
    scraper.fetch_html("https://other.com/c")

    robots_requests = [
        url for url in _requested_urls(scraper) if url.endswith("/robots.txt")
    ]
    assert robots_requests == [
        "https://example.com/robots.txt",
        "https://other.com/robots.txt",
    ]


def test_robots_txt_client_error_allows_all(tmp_path):
    scraper = _scraper_with_robots(tmp_path, robots_status=403, robots_text="")

    parser = scraper._get_robots_parser("https://example.com/private/page")

    assert parser.can_fetch("any-agent", "https://example.com/private/page")


def test_robots_txt_server_error_disallows_all(tmp_path):
    scraper = _scraper_with_robots(tmp_path, robots_status=503, robots_text="")

    parser = scraper._get_robots_parser("https://example.com/page")

    assert not parser.can_fetch("any-agent", "https://example.com/page")


def test_robots_txt_too_many_requests_disallows_all(tmp_path):
    scraper = _scraper_with_robots(tmp_path, robots_status=429, robots_text="")

    parser = scraper._get_robots_parser("https://example.com/page")

    assert not parser.can_fetch("any-agent", "https://example.com/page")


def test_robots_txt_client_error_logs_warning(tmp_path, caplog):
    scraper = _scraper_with_robots(tmp_path, robots_status=403, robots_text="")

    scraper._get_robots_parser("https://example.com/private/page")

    assert "treating as no restrictions" in caplog.text


def test_robots_txt_network_error_disallows_all(tmp_path):
    scraper = _scraper_with_robots(tmp_path)
    scraper.session.get = MagicMock(side_effect=requests.exceptions.ConnectionError)

    parser = scraper._get_robots_parser("https://example.com/page")

    assert not parser.can_fetch("any-agent", "https://example.com/page")


@patch("analytica_mercator.scraping.base_scraper.time.sleep")
def test_robots_txt_cache_is_case_insensitive(mock_sleep, tmp_path):
    scraper = _scraper_with_robots(tmp_path)

    scraper.fetch_html("https://Example.com/a")
    scraper.fetch_html("https://example.com/b")

    robots_requests = [
        url for url in _requested_urls(scraper) if url.endswith("/robots.txt")
    ]

    assert len(robots_requests) == 1


@patch("analytica_mercator.scraping.base_scraper.time.sleep")
def test_fetch_html_waits_for_crawl_delay(mock_sleep, tmp_path):
    scraper = _scraper_with_robots(tmp_path)

    scraper.fetch_html("https://example.com/public/page")

    mock_sleep.assert_called_once_with(3.0)


class _FakeAiohttpResponse:
    """Minimal async context manager mimicking an ``aiohttp`` 200 response."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.status = 200
        self.headers: dict[str, str] = {}

    async def __aenter__(self) -> "_FakeAiohttpResponse":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    async def text(self) -> str:
        return f"<html>{self.url}</html>"


class _FakeAiohttpSession:
    """Minimal ``aiohttp.ClientSession`` replacement recording requested URLs."""

    requested: list[str] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _FakeAiohttpSession.requested = []

    async def __aenter__(self) -> "_FakeAiohttpSession":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        return None

    def get(self, url: str, **kwargs: Any) -> _FakeAiohttpResponse:
        _FakeAiohttpSession.requested.append(url)
        return _FakeAiohttpResponse(url)


@patch(
    "analytica_mercator.scraping.base_scraper.aiohttp.ClientSession",
    _FakeAiohttpSession,
)
async def test_fetch_urls_concurrently_honors_robots_and_crawl_delay(tmp_path):
    scraper = _scraper_with_robots(tmp_path)
    urls = [
        "https://example.com/private/page",
        "https://example.com/public/1",
        "https://example.com/public/2",
    ]

    with patch(
        "analytica_mercator.scraping.base_scraper.asyncio.sleep", new=AsyncMock()
    ) as mock_async_sleep:
        results = await scraper.fetch_urls_concurrently(urls)

    assert [url for url, _ in results] == urls[1:]
    assert _FakeAiohttpSession.requested == urls[1:]
    assert mock_async_sleep.await_count == 2
    mock_async_sleep.assert_awaited_with(3.0)


def test_run_real_scrapers_logs_warning_for_disallowed_source(tmp_path, caplog):
    class _BlockedScraper(BaseScraper):
        def run(self) -> pd.DataFrame:
            raise SourceNotAllowedError(
                "Source 'blocked.example' has status 'forbidden'"
            )

    scraper = _BlockedScraper(history_file=str(tmp_path / "history.parquet"))
    caplog.set_level(
        logging.WARNING, logger="analytica_mercator.scraping.scrape_runner"
    )

    result = run_real_scrapers(scrapers=[scraper])

    assert result.empty
    assert any(record.levelno == logging.WARNING for record in caplog.records)
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)
    assert "Skipping _BlockedScraper" in caplog.text


def test_rss_scraper_applies_exclude_url_patterns_from_config(tmp_path):
    cfg = RSSScraperConfig(
        source_name="ExampleWire",
        rss_feeds=["https://wire.test/rss.xml"],
        exclude_url_patterns=["/video/", "/sponsored/"],
        fetch_full_article=False,
        min_content_length=20,
    )
    rss_xml = (
        '<?xml version="1.0"?><rss><channel>'
        "<item><title>Skip video</title>"
        "<link>https://wire.test/video/clip-1</link>"
        "<pubDate>Wed, 18 Nov 2026 12:00:00 GMT</pubDate>"
        "<description>Video clip summary long enough to pass.</description></item>"
        "<item><title>Skip ad</title>"
        "<link>https://wire.test/sponsored/deal-2</link>"
        "<pubDate>Wed, 18 Nov 2026 12:05:00 GMT</pubDate>"
        "<description>Sponsored summary long enough to pass.</description></item>"
        "<item><title>Keep markets</title>"
        "<link>https://wire.test/markets/rates-3</link>"
        "<pubDate>Wed, 18 Nov 2026 12:10:00 GMT</pubDate>"
        "<description>Central bank signals steady rates in Q4.</description></item>"
        "</channel></rss>"
    )
    scraper = RSSScraper.from_config(
        cfg,
        history_file=str(tmp_path / "h.parquet"),
        source_registry={"wire.test": make_source_entry("wire.test")},
    )
    with patch.object(scraper, "fetch_html", return_value=rss_xml):
        df = scraper.run()

    assert len(df) == 1
    assert df.iloc[0]["source"] == "ExampleWire"
    assert df.iloc[0]["url"] == "https://wire.test/markets/rates-3"


def test_html_hub_scraper_filters_excluded_and_strips_query_strings(tmp_path):
    cfg = HTMLHubScraperConfig(
        source_name="GlobalHub",
        base_url="https://hub.test",
        hub_urls=["https://hub.test/markets"],
        article_url_pattern="/story/",
        exclude_url_patterns=["/story/live-blog"],
        strip_query_string=True,
        min_content_length=20,
    )
    hub_html = """
    <html><body>
        <a href="/story/oil-surge-1?utm_source=home">Oil surge</a>
        <a href="/story/oil-surge-1?utm_source=sidebar">Duplicate oil surge</a>
        <a href="/story/live-blog-2">Excluded live blog</a>
        <a href="/markets/overview">Not an article</a>
    </body></html>
    """
    article_html = (
        "<html><head>"
        '<meta property="og:title" content="Crude oil rallies 4%"/>'
        '<meta property="article:published_time" content="2026-06-04T15:00:00Z"/>'
        "</head><body><article><p>"
        "Brent crude rose sharply after supply disruptions in key shipping lanes."
        "</p></article></body></html>"
    )
    fetched: list[str] = []

    async def fake_fetch(urls, max_concurrent=None):
        fetched.extend(urls)
        return [(url, article_html) for url in urls]

    scraper = HTMLHubScraper.from_config(
        cfg,
        history_file=str(tmp_path / "h.parquet"),
        source_registry={"hub.test": make_source_entry("hub.test")},
    )
    with (
        patch.object(scraper, "fetch_html", return_value=hub_html),
        patch.object(scraper, "fetch_urls_concurrently", fake_fetch),
    ):
        df = scraper.run()

    assert fetched == ["https://hub.test/story/oil-surge-1"]
    assert len(df) == 1
    assert df.iloc[0]["source"] == "GlobalHub"
    assert df.iloc[0]["title"] == "Crude oil rallies 4%"


def test_custom_scraper_registry_dispatch_and_validation(tmp_path):
    class _FakeAPIScraper(BaseScraper):
        def __init__(
            self,
            history_file: str | None = None,
            min_content_length: int = 20,
            fetch_delay: float | None = None,
            ticker_filter: str = "ALL",
        ) -> None:
            super().__init__(
                history_file=history_file,
                min_content_length=min_content_length,
                fetch_delay=fetch_delay,
            )
            self.ticker_filter = ticker_filter

        def run(self) -> pd.DataFrame:
            return pd.DataFrame(columns=self.ARTICLE_COLUMNS)

    cfg = CustomScraperConfig(
        type="api",
        source_name="Tiingo",
        scraper_class="tiingo_api",
        min_content_length=30,
        fetch_delay=0.2,
        options={"ticker_filter": "SPY"},
    )
    scraper = build_scraper(
        cfg,
        history_file=str(tmp_path / "h.parquet"),
        custom_registry={"tiingo_api": _FakeAPIScraper},
    )
    assert isinstance(scraper, _FakeAPIScraper)
    assert scraper.min_content_length == 30
    assert scraper.fetch_delay == 0.2
    assert scraper.ticker_filter == "SPY"

    with pytest.raises(KeyError, match="missing_api"):
        build_scraper(
            CustomScraperConfig(
                type="custom",
                source_name="Missing",
                scraper_class="missing_api",
            ),
            custom_registry={},
        )

    with pytest.raises(TypeError, match="BaseScraper subclass"):
        register_scraper("not_a_scraper", object)  # type: ignore[arg-type]


def test_build_scrapers_from_config_skips_disabled_sources(tmp_path):
    sources = {
        "enabled_rss": RSSScraperConfig(
            enabled=True,
            source_name="EnabledRSS",
            rss_feeds=["https://enabled.test/rss"],
        ),
        "disabled_rss": RSSScraperConfig(
            enabled=False,
            source_name="DisabledRSS",
            rss_feeds=["https://disabled.test/rss"],
        ),
        "enabled_hub": HTMLHubScraperConfig(
            enabled=True,
            source_name="EnabledHub",
            base_url="https://hub.test",
            hub_urls=["https://hub.test/business"],
        ),
    }

    built = build_scrapers_from_config(
        sources=sources, history_file=str(tmp_path / "h.parquet")
    )

    assert len(built) == 2
    assert isinstance(built[0], RSSScraper)
    assert built[0].source_name == "EnabledRSS"
    assert isinstance(built[1], HTMLHubScraper)
    assert built[1].source_name == "EnabledHub"


def test_run_real_scrapers_config_driven_shares_dedup_and_single_flush(tmp_path):
    history_path = str(tmp_path / "shared_history.parquet")
    sources = {
        "feed_one": RSSScraperConfig(
            source_name="FeedOne",
            rss_feeds=["https://feed1.test/rss"],
            fetch_full_article=False,
            min_content_length=20,
        ),
        "feed_two": RSSScraperConfig(
            source_name="FeedTwo",
            rss_feeds=["https://feed2.test/rss"],
            fetch_full_article=False,
            min_content_length=20,
        ),
    }
    shared_text = "Federal Reserve keeps benchmark interest rate unchanged."
    canned = {
        "https://feed1.test/rss": (
            '<?xml version="1.0"?><rss><channel>'
            "<item><title>Fed decision</title>"
            "<link>https://news.test/fed-1</link>"
            "<pubDate>Wed, 18 Nov 2026 12:00:00 GMT</pubDate>"
            f"<description>{shared_text}</description></item>"
            "</channel></rss>"
        ),
        "https://feed2.test/rss": (
            '<?xml version="1.0"?><rss><channel>'
            "<item><title>Fed decision</title>"
            "<link>https://news.test/fed-1-mirror</link>"
            "<pubDate>Wed, 18 Nov 2026 12:01:00 GMT</pubDate>"
            f"<description>{shared_text}</description></item>"
            "<item><title>ECB update</title>"
            "<link>https://news.test/ecb-2</link>"
            "<pubDate>Wed, 18 Nov 2026 12:02:00 GMT</pubDate>"
            "<description>European Central Bank signals stable policy outlook."
            "</description></item>"
            "</channel></rss>"
        ),
    }

    flush_count = 0
    original_save = BaseScraper.save_history

    def counting_save(self: BaseScraper) -> None:
        nonlocal flush_count
        flush_count += 1
        original_save(self)

    test_registry = {
        "feed1.test": make_source_entry("feed1.test"),
        "feed2.test": make_source_entry("feed2.test"),
    }

    with (
        patch.object(BaseScraper, "fetch_html", side_effect=canned.get),
        patch.object(BaseScraper, "save_history", counting_save),
    ):
        df = run_real_scrapers(
            sources=sources,
            history_file=history_path,
            source_registry=test_registry,
        )

    # Identical content in feed_two is deduplicated in-tick; only 1 Parquet flush occurs
    assert flush_count == 1
    assert len(df) == 2
    assert set(df["url"]) == {"https://news.test/fed-1", "https://news.test/ecb-2"}
    persisted = pd.read_parquet(history_path)
    assert set(persisted["url"]) == {
        "https://news.test/fed-1",
        "https://news.test/ecb-2",
    }


def test_scraping_hyperparams_rejects_invalid_source_configs():
    with pytest.raises(ValidationError):
        ScrapingHyperparams.model_validate(
            {
                "sources": {
                    "bad": {
                        "type": "unsupported_engine",
                        "source_name": "Bad",
                    }
                }
            }
        )

    with pytest.raises(ValidationError):
        ScrapingHyperparams.model_validate(
            {
                "sources": {
                    "empty_rss": {
                        "type": "rss",
                        "source_name": "Empty",
                        "rss_feeds": [],
                    }
                }
            }
        )

    with pytest.raises(ValidationError):
        ScrapingHyperparams.model_validate(
            {
                "sources": {
                    "extra_field": {
                        "type": "rss",
                        "source_name": "Extra",
                        "rss_feeds": ["https://example.test/rss"],
                        "unknown_option": True,
                    }
                }
            }
        )

    with pytest.raises(ValidationError):
        RSSScraperConfig(
            source_name="BlankPattern",
            rss_feeds=["https://example.test/rss"],
            exclude_url_patterns=[""],
        )

    with pytest.raises(ValidationError):
        RSSScraperConfig(
            source_name="   ",
            rss_feeds=["https://example.test/rss"],
        )

    with pytest.raises(ValidationError):
        RSSScraperConfig(
            source_name="BadURL",
            rss_feeds=["ftp://example.test/rss"],
        )

    with pytest.raises(TypeError, match="concrete BaseScraper"):
        register_scraper("abstract_base", BaseScraper)

    with pytest.raises(TypeError, match="concrete BaseScraper"):
        build_scraper(
            CustomScraperConfig(
                type="custom",
                source_name="Abstract",
                scraper_class="analytica_mercator.scraping.base_scraper:BaseScraper",
            ),
            custom_registry={},
        )


def test_custom_scraper_resolves_dotted_import_path_and_blocks_external_modules(
    tmp_path,
):
    cfg = CustomScraperConfig(
        type="api",
        source_name="DynamicRSS",
        scraper_class="analytica_mercator.scraping.rss_scraper:RSSScraper",
        max_concurrent=3,
        options={
            "source_name": "DynamicRSS",
            "rss_feeds": ["https://dynamic.test/rss"],
        },
    )
    scraper = build_scraper(
        cfg,
        history_file=str(tmp_path / "h.parquet"),
        custom_registry={},
    )
    assert isinstance(scraper, RSSScraper)
    assert scraper.source_name == "DynamicRSS"
    assert scraper.max_concurrent == 3

    with pytest.raises(ValueError, match="analytica_mercator"):
        build_scraper(
            CustomScraperConfig(
                type="custom",
                source_name="Unsafe",
                scraper_class="os:system",
            ),
            custom_registry={},
        )

    with pytest.raises(TypeError, match="BaseScraper subclass"):
        build_scraper(
            CustomScraperConfig(
                type="custom",
                source_name="NotAScraper",
                scraper_class="analytica_mercator.scraping.scrape_runner:run_real_scrapers",
            ),
            custom_registry={},
        )


def test_html_hub_scraper_supports_meta_name_and_time_datetime_fallback(tmp_path):
    cfg = HTMLHubScraperConfig(
        source_name="AltHub",
        base_url="https://althub.test",
        hub_urls=["https://althub.test/news"],
        article_url_pattern="/post/",
        title_meta_property="headline",
        date_meta_property="publish-date",
        min_content_length=20,
        max_concurrent=4,
    )
    hub_html = '<html><body><a href="/post/cpi-report">CPI</a></body></html>'
    article_html = (
        "<html><head>"
        '<meta name="headline" content="CPI cools below forecast"/>'
        "</head><body>"
        '<time datetime="2026-06-04T16:30:00Z">June 4</time>'
        "<article><p>Core consumer inflation eased more than expected in May.</p>"
        "</article></body></html>"
    )

    async def fake_fetch(urls, max_concurrent=None):
        assert max_concurrent == 4
        return [(url, article_html) for url in urls]

    scraper = HTMLHubScraper.from_config(
        cfg,
        history_file=str(tmp_path / "h.parquet"),
        source_registry={"althub.test": make_source_entry("althub.test")},
    )
    with (
        patch.object(scraper, "fetch_html", return_value=hub_html),
        patch.object(scraper, "fetch_urls_concurrently", fake_fetch),
    ):
        df = scraper.run()

    assert len(df) == 1
    assert df.iloc[0]["title"] == "CPI cools below forecast"
    assert df.iloc[0]["date"] is not None
