"""Offline tests for config-driven RSS and HTML hub scrapers and orchestration."""

from collections.abc import Sequence
from unittest.mock import MagicMock, patch

import pandas as pd

from analytica_mercator.config import config
from analytica_mercator.scraping import (
    BaseScraper,
    HTMLHubScraper,
    RSSScraper,
    build_scraper,
    build_scrapers_from_config,
)
from tests.helpers import make_source_entry

BANKIER_ARTICLE_URL = "https://www.bankier.pl/wiadomosc/KNF-odpowiada-9230843.html"
MARKETWATCH_ARTICLE_URL = "https://www.marketwatch.com/story/oracle-stock-630d30ec"
PAP_ARTICLE_URL = "https://biznes.pap.pl/wiadomosci/firmy/kghm-ebitda-w-iii-kw"

ARTICLE_HTML = (
    "<html><body><article><h1>KNF odpowiada</h1><p>"
    + "Komisja Nadzoru Finansowego odniosła się do spadku kursu akcji XTB "
    "na Giełdzie Papierów Wartościowych w Warszawie. "
    * 4
    + "</p></article></body></html>"
)


def _rss(items: Sequence[dict[str, str]]) -> str:
    """Build an RSS 2.0 document from ``title``/``link``/``date``/``description``."""
    item_xml = "".join(
        f"<item><title>{item['title']}</title><link>{item['link']}</link>"
        f"<pubDate>{item['date']}</pubDate>"
        f"<description>{item.get('description', '')}</description></item>"
        for item in items
    )
    return f'<?xml version="1.0"?><rss><channel>{item_xml}</channel></rss>'


def _serve_feeds(scraper: RSSScraper, feeds: dict[str, str]):
    """Patch ``fetch_html`` so each feed URL returns its canned RSS document."""
    scraper.rss_feeds = list(feeds)
    scraper.source_registry = {}
    for feed_url in feeds:
        hostname = scraper._extract_hostname(feed_url)
        scraper.source_registry[hostname] = make_source_entry(hostname)
    return patch.object(scraper, "fetch_html", side_effect=feeds.get)


def _configured_scraper(source_key: str, history_file: str) -> BaseScraper:
    """Instantiate one configured publisher scraper with an isolated history file."""
    return build_scraper(
        config.hyperparams.scraping.sources[source_key],
        history_file=history_file,
    )


def test_strip_query_string_removes_tracking_params():
    tracked = f"{BANKIER_ARTICLE_URL}?utm_source=RSS&utm_campaign=Gielda"
    assert BaseScraper.strip_query_string(tracked) == BANKIER_ARTICLE_URL
    assert BaseScraper.strip_query_string(BANKIER_ARTICLE_URL) == BANKIER_ARTICLE_URL


def test_scrapers_read_feeds_and_thresholds_from_config(tmp_path):
    scraping_cfg = config.hyperparams.scraping
    history = str(tmp_path / "history.parquet")

    bankier = _configured_scraper("bankier", history)
    marketwatch = _configured_scraper("marketwatch", history)
    pap = _configured_scraper("pap_biznes", history)
    apnews = _configured_scraper("apnews", history)

    assert isinstance(bankier, RSSScraper)
    assert isinstance(marketwatch, RSSScraper)
    assert isinstance(pap, RSSScraper)
    assert isinstance(apnews, HTMLHubScraper)

    assert bankier.rss_feeds == scraping_cfg.sources["bankier"].rss_feeds
    assert marketwatch.rss_feeds == scraping_cfg.sources["marketwatch"].rss_feeds
    assert pap.rss_feeds == scraping_cfg.sources["pap_biznes"].rss_feeds
    assert apnews.hub_urls == scraping_cfg.sources["apnews"].hub_urls
    assert bankier.min_content_length == scraping_cfg.min_article_length
    assert marketwatch.min_content_length == scraping_cfg.feed_only_min_length
    assert pap.min_content_length == scraping_cfg.feed_only_min_length


def test_bankier_fetches_article_shared_by_two_feeds_once(tmp_path):
    item = {
        "title": "KNF odpowiada na zarzuty. &amp;quot;Mamy świadomość&amp;quot;",
        "date": "Wed, 18 Nov 2026 12:50:00 +0100",
    }
    feeds = {
        "https://bankier.test/wiadomosci.xml": _rss(
            [{**item, "link": f"{BANKIER_ARTICLE_URL}?utm_campaign=Wiadomosci"}]
        ),
        "https://bankier.test/gielda.xml": _rss(
            [{**item, "link": f"{BANKIER_ARTICLE_URL}?utm_campaign=Gielda"}]
        ),
    }
    fetched_urls: list[str] = []

    async def fake_fetch_pages(urls, max_concurrent=None):
        fetched_urls.extend(urls)
        return [(url, ARTICLE_HTML) for url in urls]

    scraper = _configured_scraper("bankier", str(tmp_path / "history.parquet"))
    assert isinstance(scraper, RSSScraper)
    with (
        _serve_feeds(scraper, feeds),
        patch.object(scraper, "fetch_urls_concurrently", fake_fetch_pages),
    ):
        df = scraper.run()

    assert fetched_urls == [BANKIER_ARTICLE_URL]
    assert len(df) == 1
    assert list(df.columns) == BaseScraper.ARTICLE_COLUMNS
    assert df.iloc[0]["source"] == "Bankier.pl"
    assert df.iloc[0]["url"] == BANKIER_ARTICLE_URL
    assert df.iloc[0]["title"] == 'KNF odpowiada na zarzuty. "Mamy świadomość"'
    assert "Komisja Nadzoru Finansowego" in df.iloc[0]["content"]


def test_marketwatch_builds_content_from_feed_without_fetching_pages(tmp_path):
    feeds = {
        "https://mw.test/topstories": _rss(
            [
                {
                    "title": "Oracle stock is cheap, analyst says.",
                    "link": f"{MARKETWATCH_ARTICLE_URL}?mod=mw_rss_topstories",
                    "date": "Wed, 18 Nov 2026 15:57:00 GMT",
                    "description": "Bernstein sees upside even in a gloomy case.",
                },
                {
                    "title": "Too short",
                    "link": "https://www.marketwatch.com/story/short-1",
                    "date": "Wed, 18 Nov 2026 15:00:00 GMT",
                },
            ]
        )
    }
    scraper = _configured_scraper("marketwatch", str(tmp_path / "history.parquet"))
    assert isinstance(scraper, RSSScraper)
    with (
        _serve_feeds(scraper, feeds),
        patch.object(scraper, "fetch_urls_concurrently") as fetch_pages,
    ):
        df = scraper.run()

    fetch_pages.assert_not_called()
    assert len(df) == 1
    assert df.iloc[0]["source"] == "MarketWatch"
    assert df.iloc[0]["url"] == MARKETWATCH_ARTICLE_URL
    assert df.iloc[0]["content"] == (
        "Oracle stock is cheap, analyst says. "
        "Bernstein sees upside even in a gloomy case."
    )


def test_pap_biznes_strips_html_from_description_without_duplicating_title(tmp_path):
    title = "Skorygowana EBITDA grupy KGHM wyniosła w III kw. 3,996 mld zł"
    description = (
        f"&lt;span property=&quot;schema:name&quot;&gt;{title}&lt;/span&gt;"
        "&lt;span&gt;admin&lt;/span&gt;"
    )
    feeds = {
        "https://pap.test/rss": _rss(
            [
                {
                    "title": title,
                    "link": PAP_ARTICLE_URL,
                    "date": "Wed, 18 Nov 2026 16:21:14 +0000",
                    "description": description,
                }
            ]
        )
    }
    scraper = _configured_scraper("pap_biznes", str(tmp_path / "history.parquet"))
    assert isinstance(scraper, RSSScraper)
    with _serve_feeds(scraper, feeds):
        df = scraper.run()

    assert len(df) == 1
    assert df.iloc[0]["source"] == "PAP Biznes"
    assert df.iloc[0]["content"] == f"{title} admin"
    assert df.iloc[0]["content"].count(title) == 1


def test_feed_only_items_are_deduplicated_across_runs(tmp_path):
    history = str(tmp_path / "history.parquet")
    feeds = {
        "https://mw.test/topstories": _rss(
            [
                {
                    "title": "Fed holds rates steady",
                    "link": MARKETWATCH_ARTICLE_URL,
                    "date": "Wed, 18 Nov 2026 15:57:00 GMT",
                    "description": "Powell signals patience on further cuts.",
                }
            ]
        )
    }
    first = _configured_scraper("marketwatch", history)
    assert isinstance(first, RSSScraper)
    with _serve_feeds(first, feeds):
        assert len(first.run()) == 1

    second = _configured_scraper("marketwatch", history)
    assert isinstance(second, RSSScraper)
    with _serve_feeds(second, feeds):
        assert second.run().empty


def test_every_scraper_source_has_a_weight():
    configured_names = {
        source_cfg.source_name
        for source_cfg in config.hyperparams.scraping.sources.values()
    }
    assert configured_names <= set(config.sources)


def test_apnews_html_hub_discovers_links_and_extracts_articles(tmp_path):
    history = str(tmp_path / "ap_history.parquet")
    scraper = _configured_scraper("apnews", history)
    assert isinstance(scraper, HTMLHubScraper)
    scraper.source_registry = {"apnews.com": make_source_entry("apnews.com")}
    scraper.hub_urls = ["https://apnews.com/hub/business"]

    hub_html = """
    <html><body>
        <a href="/article/fed-interest-rates-12345">Fed story</a>
        <a href="https://apnews.com/article/missing-meta-99999">Incomplete story</a>
        <a href="/hub/other">Non-article link</a>
    </body></html>
    """
    valid_article_html = (
        "<html><head>"
        '<meta property="og:title" content="Fed signals steady interest rates"/>'
        '<meta property="article:published_time" content="2026-06-04T14:00:00Z"/>'
        "</head><body><article><p>"
        + (
            "Federal Reserve officials indicated that benchmark interest rates will "
            "remain steady as inflation gradually moderates toward target. " * 4
        )
        + "</p></article></body></html>"
    )
    incomplete_html = "<html><head></head><body><p>No og:title meta</p></body></html>"

    async def fake_concurrent_fetch(urls, max_concurrent=None):
        results = []
        for u in urls:
            if "12345" in u:
                results.append((u, valid_article_html))
            else:
                results.append((u, incomplete_html))
        return results

    with (
        patch.object(scraper, "fetch_html", return_value=hub_html),
        patch.object(scraper, "fetch_urls_concurrently", fake_concurrent_fetch),
    ):
        df = scraper.run()

    assert len(df) == 1
    assert list(df.columns) == BaseScraper.ARTICLE_COLUMNS
    assert df.iloc[0]["source"] == "AP News"
    assert df.iloc[0]["title"] == "Fed signals steady interest rates"
    assert "Federal Reserve officials" in df.iloc[0]["content"]

    # Second run sees the URL in history and skips fetching
    with patch.object(scraper, "fetch_html", return_value=hub_html):
        assert scraper.run().empty


def test_bbc_and_cnbc_rss_configs_exclude_configured_patterns(tmp_path):
    bbc = _configured_scraper("bbc", str(tmp_path / "bbc.parquet"))
    cnbc = _configured_scraper("cnbc", str(tmp_path / "cnbc.parquet"))
    assert isinstance(bbc, RSSScraper)
    assert isinstance(cnbc, RSSScraper)

    with patch.object(
        bbc, "_run_rss_pipeline", return_value=pd.DataFrame()
    ) as mock_bbc:
        assert bbc.run().empty
        mock_bbc.assert_called_once()
        bbc_skip = mock_bbc.call_args.kwargs["skip_url"]
        assert bbc_skip is not None
        assert bbc_skip("https://www.bbc.co.uk/news/av/business-123")
        assert bbc_skip("https://www.bbc.co.uk/sounds/play/m001")
        assert not bbc_skip("https://www.bbc.co.uk/news/business-999")

    with patch.object(
        cnbc, "_run_rss_pipeline", return_value=pd.DataFrame()
    ) as mock_cnbc:
        assert cnbc.run().empty
        mock_cnbc.assert_called_once()
        cnbc_skip = mock_cnbc.call_args.kwargs["skip_url"]
        assert cnbc_skip is not None
        assert not cnbc_skip("https://www.cnbc.com/2026/06/04/markets.html")
        assert cnbc_skip("https://www.cnbc.com/pro/2026/06/04/picks.html")


def test_build_scrapers_from_config_builds_all_default_sources(tmp_path):
    from analytica_mercator.config._hyperparams.scraping import (
        HTMLHubScraperConfig,
        RSSScraperConfig,
    )

    enabled_sources = [
        cfg for cfg in config.hyperparams.scraping.sources.values() if cfg.enabled
    ]
    scrapers = build_scrapers_from_config(history_file=str(tmp_path / "h.parquet"))

    assert len(scrapers) == len(enabled_sources)
    assert sum(isinstance(s, RSSScraper) for s in scrapers) == sum(
        isinstance(cfg, RSSScraperConfig) for cfg in enabled_sources
    )
    assert sum(isinstance(s, HTMLHubScraper) for s in scrapers) == sum(
        isinstance(cfg, HTMLHubScraperConfig) for cfg in enabled_sources
    )


def test_main_entry_point_orchestration(tmp_path, monkeypatch):
    from analytica_mercator import main as main_mod

    scraped_df = pd.DataFrame(
        [
            {
                "doc_hash": "h1",
                "source": "Reuters",
                "url": "https://reuters.com/1",
                "date": "2026-06-04T12:00:00Z",
                "title": "Market rally",
                "content": "Stocks rallied across major indices today.",
            }
        ]
    )
    signals_df = pd.DataFrame(
        [
            {
                "variant": "dcim_16h",
                "instrument": "AAPL",
                "signal": "UP",
                "confidence": 0.82,
                "macro_context": "AGREE",
            }
        ]
    )

    latest_articles_path = tmp_path / "nested_cache" / "latest_articles.parquet"
    monkeypatch.setattr(main_mod, "run_real_scrapers", lambda: scraped_df)
    monkeypatch.setattr(
        main_mod.config.paths.live, "latest_articles", latest_articles_path
    )
    monkeypatch.setattr(main_mod, "FeatureStore", lambda: MagicMock())
    monkeypatch.setattr(
        main_mod.UpperPathAnalyzer, "build_default", lambda: MagicMock()
    )
    monkeypatch.setattr(
        main_mod.LowerPathAnalyzer, "build_default", lambda: MagicMock()
    )
    monkeypatch.setattr(main_mod.TopicExtractor, "build_default", lambda: MagicMock())
    monkeypatch.setattr(
        main_mod.MacroOverlayAnalyzer, "build_default", lambda: MagicMock()
    )
    monkeypatch.setattr(main_mod.SignalGenerator, "build_default", lambda: MagicMock())
    monkeypatch.setattr(main_mod, "SignalLog", lambda: MagicMock())

    mock_ingestor = MagicMock()
    monkeypatch.setattr(main_mod, "FeatureIngestor", lambda **kw: mock_ingestor)

    mock_runner = MagicMock()
    mock_runner.run.return_value = signals_df
    monkeypatch.setattr(main_mod, "TickRunner", lambda **kw: mock_runner)

    main_mod.main()
    assert latest_articles_path.exists()
    cached_df = pd.read_parquet(latest_articles_path)
    assert len(cached_df) == 1
    assert cached_df.iloc[0]["source_name"] == "Reuters"
    mock_ingestor.ingest.assert_called_once()
    mock_runner.run.assert_called_once()
