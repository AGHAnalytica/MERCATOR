"""Generic config-driven HTML hub and OpenGraph article scraper engine."""

import asyncio
import logging
from collections.abc import Sequence
from typing import Any
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

from analytica_mercator.config import SourceEntry, config
from analytica_mercator.config._hyperparams.scraping import HTMLHubScraperConfig
from analytica_mercator.scraping.base_scraper import BaseScraper

logger = logging.getLogger(__name__)


class HTMLHubScraper(BaseScraper):
    """Config-driven scraper for HTML section hubs using OpenGraph metadata.

    Fetches hub pages, extracts ``<a href>`` links matching
    ``article_url_pattern``, downloads unseen articles concurrently, and
    parses configurable ``<meta>`` tags (defaulting to ``og:title`` and
    ``article:published_time``) with ``<time datetime>`` fallback.
    """

    def __init__(
        self,
        source_name: str,
        base_url: str,
        hub_urls: Sequence[str],
        *,
        article_url_pattern: str = "/article/",
        exclude_url_patterns: Sequence[str] = (),
        strip_query_string: bool = False,
        title_meta_property: str = "og:title",
        date_meta_property: str = "article:published_time",
        history_file: str | None = None,
        min_content_length: int | None = None,
        fetch_delay: float | None = None,
        max_concurrent: int | None = None,
        persist_history: bool = True,
        source_registry: dict[str, SourceEntry] | None = None,
    ) -> None:
        """Initialize the HTML hub scraper with declarative discovery rules.

        Args:
            source_name: Publisher label stored in the ``source`` column.
            base_url: Base origin used to resolve relative article links.
            hub_urls: Sequence of category or section hub URLs to scan.
            article_url_pattern: Substring that candidate article URLs must
                contain to be collected.
            exclude_url_patterns: Substrings identifying candidate URLs to skip.
            strip_query_string: If ``True``, strip query strings from candidate
                article URLs before deduplication.
            title_meta_property: ``<meta>`` ``property`` or ``name`` carrying
                the article title.
            date_meta_property: ``<meta>`` ``property`` or ``name`` carrying
                the publication timestamp.
            history_file: Optional Parquet path for deduplication history.
            min_content_length: Minimum cleaned character count; defaults to
                ``min_article_length`` from configuration.
            fetch_delay: Optional politeness delay in seconds for sync fetches.
            max_concurrent: Optional per-source concurrency override.
            persist_history: If ``True``, flush deduplication history to disk
                at the end of :meth:`run`.
            source_registry: Optional hostname-keyed source registry override.
        """
        resolved_min_length = (
            min_content_length
            if min_content_length is not None
            else int(config.hyperparams.scraping.min_article_length)
        )
        super().__init__(
            history_file=history_file,
            min_content_length=resolved_min_length,
            fetch_delay=fetch_delay,
            source_registry=source_registry,
        )
        if max_concurrent is not None:
            self.max_concurrent = int(max_concurrent)
        self.source_name = source_name
        self.base_url = base_url
        self.hub_urls = list(hub_urls)
        self.article_url_pattern = article_url_pattern
        self.exclude_url_patterns = tuple(exclude_url_patterns)
        self.should_strip_query_string = strip_query_string
        self.title_meta_property = title_meta_property
        self.date_meta_property = date_meta_property
        self.persist_history = persist_history

    @classmethod
    def from_config(
        cls,
        source_cfg: HTMLHubScraperConfig,
        *,
        history_file: str | None = None,
        persist_history: bool = True,
        source_registry: dict[str, SourceEntry] | None = None,
    ) -> "HTMLHubScraper":
        """Build an :class:`HTMLHubScraper` directly from a validated YAML entry.

        Args:
            source_cfg: Declarative HTML hub source configuration.
            history_file: Optional Parquet path overriding the default history.
            persist_history: Whether :meth:`run` flushes history immediately.
            source_registry: Optional hostname-keyed source registry override.

        Returns:
            Configured :class:`HTMLHubScraper` instance.
        """
        return cls(
            source_name=source_cfg.source_name,
            base_url=source_cfg.base_url,
            hub_urls=source_cfg.hub_urls,
            article_url_pattern=source_cfg.article_url_pattern,
            exclude_url_patterns=source_cfg.exclude_url_patterns,
            strip_query_string=source_cfg.strip_query_string,
            title_meta_property=source_cfg.title_meta_property,
            date_meta_property=source_cfg.date_meta_property,
            history_file=history_file,
            min_content_length=source_cfg.min_content_length,
            fetch_delay=source_cfg.fetch_delay,
            max_concurrent=source_cfg.max_concurrent,
            persist_history=persist_history,
            source_registry=source_registry,
        )

    def _should_include_url(self, url: str) -> bool:
        """Return ``True`` if ``url`` matches the article pattern and is not
        excluded.
        """
        if self.article_url_pattern and self.article_url_pattern not in url:
            return False
        return not any(pattern in url for pattern in self.exclude_url_patterns)

    @staticmethod
    def _extract_meta_content(soup: BeautifulSoup, key: str) -> str:
        """Read ``content`` from a ``<meta property=key>`` or ``<meta name=key>``."""
        tag = soup.find("meta", property=key) or soup.find("meta", attrs={"name": key})
        if tag and tag.has_attr("content"):
            return str(tag["content"]).strip()
        return ""

    def _extract_article_metadata(self, article_html: str) -> tuple[str, str]:
        """Extract ``(raw_title, raw_date)`` from OpenGraph/meta tags or ``<time>``."""
        article_soup = BeautifulSoup(article_html, "html.parser")
        raw_title = self._extract_meta_content(article_soup, self.title_meta_property)
        raw_date = self._extract_meta_content(article_soup, self.date_meta_property)
        if not raw_date:
            time_tag = article_soup.find("time", attrs={"datetime": True})
            if time_tag and time_tag.has_attr("datetime"):
                raw_date = str(time_tag["datetime"]).strip()
        return raw_title, raw_date

    def run(self) -> pd.DataFrame:
        """Discover article links across configured hubs, fetch HTML, and clean
        articles.

        Returns:
            DataFrame of newly scraped articles with :attr:`ARTICLE_COLUMNS`.
        """
        for hub_url in self.hub_urls:
            self._ensure_source_allowed(hub_url)

        articles_data: list[dict[str, Any]] = []
        found_links: set[str] = set()

        for hub_url in self.hub_urls:
            logger.info(f"Fetching {self.source_name} hub: {hub_url}")
            hub_html = self.fetch_html(hub_url)
            if not hub_html:
                continue

            soup = BeautifulSoup(hub_html, "html.parser")
            for a_tag in soup.find_all("a", href=True):
                href = str(a_tag["href"]).strip()
                if not href:
                    continue
                full_url = urljoin(self.base_url, href)
                if self.should_strip_query_string:
                    full_url = self.strip_query_string(full_url)
                if self._should_include_url(full_url):
                    found_links.add(full_url)

        logger.info(
            f"Found {len(found_links)} unique article links on {self.source_name} hubs."
        )

        urls_to_fetch = [
            url
            for url in sorted(found_links)
            if not self.is_duplicate(doc_hash="", url=url)
        ]

        if not urls_to_fetch:
            logger.info(f"No new {self.source_name} articles found. Skipping.")
            return pd.DataFrame(columns=self.ARTICLE_COLUMNS)

        logger.info(
            f"Starting concurrent fetching for {len(urls_to_fetch)} "
            f"{self.source_name} URLs..."
        )
        html_results = asyncio.run(
            self.fetch_urls_concurrently(
                urls_to_fetch, max_concurrent=self.max_concurrent
            )
        )

        for article_url, article_html in html_results:
            if not article_html:
                continue

            raw_title, raw_date = self._extract_article_metadata(article_html)
            if not raw_title or not raw_date:
                logger.warning(
                    f"Could not extract metadata for {article_url}. Skipping."
                )
                continue

            processed = self.process_article(
                source=self.source_name,
                url=article_url,
                raw_title=raw_title,
                raw_date=raw_date,
                raw_html=article_html,
            )
            if processed:
                articles_data.append(processed)

        if self.persist_history:
            self.save_history()
        logger.info(
            f"{self.__class__.__name__} ({self.source_name}) finished. "
            f"Fetched {len(articles_data)} new articles."
        )

        if not articles_data:
            return pd.DataFrame(columns=self.ARTICLE_COLUMNS)

        return pd.DataFrame(articles_data)[self.ARTICLE_COLUMNS]
