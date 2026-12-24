"""Generic config-driven XML/RSS feed scraper engine."""

from collections.abc import Sequence

import pandas as pd

from analytica_mercator.config import SourceEntry, config
from analytica_mercator.config._hyperparams.scraping import RSSScraperConfig
from analytica_mercator.scraping.base_scraper import BaseScraper


class RSSScraper(BaseScraper):
    """Config-driven XML/RSS scraper supporting full-article and feed-only modes.

    Replaces per-publisher RSS subclasses (BBC, CNBC, Bankier.pl, MarketWatch,
    PAP Biznes) via declarative ``RSSScraperConfig`` parameters.
    """

    def __init__(
        self,
        source_name: str,
        rss_feeds: Sequence[str],
        *,
        exclude_url_patterns: Sequence[str] = (),
        strip_query_string: bool = False,
        fetch_full_article: bool = True,
        history_file: str | None = None,
        min_content_length: int | None = None,
        fetch_delay: float | None = None,
        max_concurrent: int | None = None,
        persist_history: bool = True,
        source_registry: dict[str, SourceEntry] | None = None,
    ) -> None:
        """Initialize the RSS scraper with declarative feed and filtering rules.

        Args:
            source_name: Publisher label stored in the ``source`` column.
            rss_feeds: Sequence of RSS XML feed URLs to poll.
            exclude_url_patterns: Substrings identifying article URLs to skip.
            strip_query_string: If ``True``, strip query strings before
                deduplication and fetching.
            fetch_full_article: If ``False``, build content from RSS title and
                ``description`` only without downloading article HTML.
            history_file: Optional Parquet path for deduplication history.
            min_content_length: Minimum cleaned character count; defaults to
                ``feed_only_min_length`` when ``fetch_full_article`` is
                ``False`` and ``min_article_length`` otherwise.
            fetch_delay: Optional politeness delay in seconds for sync fetches.
            max_concurrent: Optional per-source concurrency override.
            persist_history: If ``True``, flush deduplication history to disk
                at the end of :meth:`run`.
            source_registry: Optional hostname-keyed source registry override.
        """
        scraping_cfg = config.hyperparams.scraping
        resolved_min_length = (
            min_content_length
            if min_content_length is not None
            else (
                int(scraping_cfg.min_article_length)
                if fetch_full_article
                else int(scraping_cfg.feed_only_min_length)
            )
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
        self.rss_feeds = list(rss_feeds)
        self.exclude_url_patterns = tuple(exclude_url_patterns)
        self.should_strip_query_string = strip_query_string
        self.fetch_full_article = fetch_full_article
        self.persist_history = persist_history

    @classmethod
    def from_config(
        cls,
        source_cfg: RSSScraperConfig,
        *,
        history_file: str | None = None,
        persist_history: bool = True,
        source_registry: dict[str, SourceEntry] | None = None,
    ) -> "RSSScraper":
        """Build an :class:`RSSScraper` directly from a validated YAML entry.

        Args:
            source_cfg: Declarative RSS source configuration.
            history_file: Optional Parquet path overriding the default history.
            persist_history: Whether :meth:`run` flushes history immediately.
            source_registry: Optional hostname-keyed source registry override.

        Returns:
            Configured :class:`RSSScraper` instance.
        """
        return cls(
            source_name=source_cfg.source_name,
            rss_feeds=source_cfg.rss_feeds,
            exclude_url_patterns=source_cfg.exclude_url_patterns,
            strip_query_string=source_cfg.strip_query_string,
            fetch_full_article=source_cfg.fetch_full_article,
            history_file=history_file,
            min_content_length=source_cfg.min_content_length,
            fetch_delay=source_cfg.fetch_delay,
            max_concurrent=source_cfg.max_concurrent,
            persist_history=persist_history,
            source_registry=source_registry,
        )

    def _should_skip_url(self, url: str) -> bool:
        """Return ``True`` when ``url`` matches any excluded substring."""
        return any(pattern in url for pattern in self.exclude_url_patterns)

    def run(self) -> pd.DataFrame:
        """Fetch configured RSS feeds and return newly collected articles.

        Returns:
            DataFrame conforming to :attr:`ARTICLE_COLUMNS`.
        """
        return self._run_rss_pipeline(
            rss_feeds=self.rss_feeds,
            source_name=self.source_name,
            skip_url=self._should_skip_url if self.exclude_url_patterns else None,
            canonicalize_url=(
                self.strip_query_string if self.should_strip_query_string else None
            ),
            max_concurrent=self.max_concurrent,
            fetch_full_article=self.fetch_full_article,
            persist_history=self.persist_history,
        )
