"""Config-driven orchestrator building and executing live news scrapers."""

import importlib
import inspect
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from analytica_mercator.config import SourceEntry, config
from analytica_mercator.config._hyperparams.scraping import (
    CustomScraperConfig,
    HTMLHubScraperConfig,
    RSSScraperConfig,
    ScraperSourceConfig,
)
from analytica_mercator.scraping.base_scraper import (
    BaseScraper,
    SourceNotAllowedError,
)
from analytica_mercator.scraping.html_hub_scraper import HTMLHubScraper
from analytica_mercator.scraping.rss_scraper import RSSScraper

logger = logging.getLogger(__name__)

CUSTOM_SCRAPER_REGISTRY: dict[str, type[BaseScraper]] = {}
_ALLOWED_IMPORT_PREFIX = "analytica_mercator."


def register_scraper(name: str, scraper_cls: type[BaseScraper]) -> None:
    """Register an API or custom :class:`BaseScraper` subclass by config key.

    Args:
        name: Lookup key referenced by ``CustomScraperConfig.scraper_class``.
        scraper_cls: Concrete subclass of :class:`BaseScraper`.

    Raises:
        TypeError: If ``scraper_cls`` is not a :class:`BaseScraper` subclass.
    """
    if (
        not isinstance(scraper_cls, type)
        or not issubclass(scraper_cls, BaseScraper)
        or inspect.isabstract(scraper_cls)
    ):
        raise TypeError(
            f"Registered scraper '{name}' must be a concrete BaseScraper subclass, "
            f"got {scraper_cls!r}."
        )
    CUSTOM_SCRAPER_REGISTRY[name] = scraper_cls


def _resolve_custom_scraper_class(
    identifier: str, custom_registry: Mapping[str, type[BaseScraper]]
) -> type[BaseScraper]:
    """Resolve a custom/API scraper class from the registry or import path.

    Args:
        identifier: Key in ``custom_registry`` or a dotted import path
            ``"analytica_mercator.<module>:<ClassName>"``.
        custom_registry: Mapping of registered short names to classes.

    Returns:
        Concrete :class:`BaseScraper` subclass.

    Raises:
        KeyError: If ``identifier`` is not registered and not a dotted path.
        ValueError: If a dotted path points outside ``analytica_mercator``.
        TypeError: If the imported attribute is not a :class:`BaseScraper`
            subclass.
    """
    if identifier in custom_registry:
        return custom_registry[identifier]
    if ":" not in identifier:
        raise KeyError(
            f"Unknown custom scraper '{identifier}'. Register it via "
            "register_scraper() or use 'analytica_mercator.<module>:<ClassName>'."
        )
    module_path, class_name = identifier.split(":", 1)
    if not module_path.startswith(_ALLOWED_IMPORT_PREFIX) or not class_name:
        raise ValueError(
            f"Custom scraper import path '{identifier}' must live under "
            f"'{_ALLOWED_IMPORT_PREFIX}'."
        )
    module = importlib.import_module(module_path)
    candidate = getattr(module, class_name)
    if (
        not isinstance(candidate, type)
        or not issubclass(candidate, BaseScraper)
        or inspect.isabstract(candidate)
    ):
        raise TypeError(
            f"Imported scraper '{identifier}' must be a concrete BaseScraper "
            f"subclass, got {candidate!r}."
        )
    return candidate


def build_scraper(
    source_cfg: ScraperSourceConfig,
    *,
    history_file: str | None = None,
    persist_history: bool = True,
    custom_registry: Mapping[str, type[BaseScraper]] | None = None,
    source_registry: dict[str, SourceEntry] | None = None,
) -> BaseScraper:
    """Instantiate the appropriate scraper engine for one source config entry.

    Args:
        source_cfg: Validated RSS, HTML hub, or API/custom source config.
        history_file: Optional Parquet path overriding the default history.
        persist_history: Whether generic engines flush history at the end of
            :meth:`BaseScraper.run`.
        custom_registry: Optional registry mapping ``scraper_class`` names to
            :class:`BaseScraper` subclasses (defaults to
            :data:`CUSTOM_SCRAPER_REGISTRY`).
        source_registry: Optional hostname-keyed source registry override.

    Returns:
        Instantiated :class:`BaseScraper` ready to run.

    Raises:
        KeyError: If a ``custom``/``api`` source references an unregistered
            ``scraper_class``.
    """
    if isinstance(source_cfg, RSSScraperConfig):
        return RSSScraper.from_config(
            source_cfg,
            history_file=history_file,
            persist_history=persist_history,
            source_registry=source_registry,
        )
    if isinstance(source_cfg, HTMLHubScraperConfig):
        return HTMLHubScraper.from_config(
            source_cfg,
            history_file=history_file,
            persist_history=persist_history,
            source_registry=source_registry,
        )
    if isinstance(source_cfg, CustomScraperConfig):
        registry = (
            custom_registry if custom_registry is not None else CUSTOM_SCRAPER_REGISTRY
        )
        scraper_cls = _resolve_custom_scraper_class(source_cfg.scraper_class, registry)
        kwargs: dict[str, Any] = dict(source_cfg.options)
        if history_file is not None:
            kwargs.setdefault("history_file", history_file)
        if source_cfg.min_content_length is not None:
            kwargs.setdefault("min_content_length", source_cfg.min_content_length)
        if source_cfg.fetch_delay is not None:
            kwargs.setdefault("fetch_delay", source_cfg.fetch_delay)
        if source_registry is not None:
            kwargs.setdefault("source_registry", source_registry)
        scraper = scraper_cls(**kwargs)
        if source_cfg.max_concurrent is not None:
            scraper.max_concurrent = int(source_cfg.max_concurrent)
        return scraper

    raise TypeError(f"Unsupported scraper configuration type: {type(source_cfg)!r}")


def build_scrapers_from_config(
    sources: Mapping[str, ScraperSourceConfig] | None = None,
    *,
    history_file: str | None = None,
    persist_history: bool = True,
    custom_registry: Mapping[str, type[BaseScraper]] | None = None,
    source_registry: dict[str, SourceEntry] | None = None,
) -> list[BaseScraper]:
    """Instantiate all enabled scrapers declared in configuration.

    Args:
        sources: Optional mapping of source keys to configs; defaults to
            ``config.hyperparams.scraping.sources``.
        history_file: Optional shared Parquet history file override.
        persist_history: Whether generic scrapers flush history on each run.
        custom_registry: Optional registry override for ``api``/``custom``
            sources.
        source_registry: Optional hostname-keyed source registry override.

    Returns:
        Ordered list of enabled :class:`BaseScraper` instances.
    """
    source_map = sources if sources is not None else config.hyperparams.scraping.sources
    built: list[BaseScraper] = []
    for source_key, source_cfg in source_map.items():
        if not source_cfg.enabled:
            logger.debug(f"Skipping disabled scraper source '{source_key}'.")
            continue
        built.append(
            build_scraper(
                source_cfg,
                history_file=history_file,
                persist_history=persist_history,
                custom_registry=custom_registry,
                source_registry=source_registry,
            )
        )
    return built


def _share_history_state(scrapers: Sequence[BaseScraper]) -> list[BaseScraper]:
    """Share in-memory deduplication sets and buffer per ``history_file``.

    All scrapers targeting the same ``history_file`` share one set of known
    hashes, URLs, and buffered rows so cross-source duplicates are caught
    within the same tick and persisted in a single Parquet write.

    Args:
        scrapers: Managed scrapers to wire together.

    Returns:
        Lead scraper per distinct ``history_file`` responsible for flushing.
    """
    leads: dict[str, BaseScraper] = {}
    for scraper in scrapers:
        lead = leads.get(scraper.history_file)
        if lead is None:
            leads[scraper.history_file] = scraper
        else:
            scraper._known_hashes = lead._known_hashes
            scraper._known_urls = lead._known_urls
            scraper._new_history_rows = lead._new_history_rows
    return list(leads.values())


def run_real_scrapers(
    scrapers: Sequence[BaseScraper] | None = None,
    *,
    sources: Mapping[str, ScraperSourceConfig] | None = None,
    history_file: str | None = None,
    custom_registry: Mapping[str, type[BaseScraper]] | None = None,
    source_registry: dict[str, SourceEntry] | None = None,
) -> pd.DataFrame:
    """Run all enabled configured scrapers and concatenate newly discovered items.

    When ``scrapers`` is omitted, enabled sources from configuration are
    instantiated dynamically into :class:`RSSScraper`, :class:`HTMLHubScraper`,
    or registered API/custom subclasses, executed sequentially, and flushed to
    the deduplication history Parquet file in a single shared write.

    Args:
        scrapers: Optional pre-built sequence of :class:`BaseScraper` instances.
        sources: Optional source config mapping overriding
            ``config.hyperparams.scraping.sources`` when ``scrapers`` is
            ``None``.
        history_file: Optional shared deduplication history Parquet path when
            building scrapers from configuration.
        custom_registry: Optional registry mapping for ``api``/``custom``
            source configs.
        source_registry: Optional hostname-keyed source registry override.

    Returns:
        Combined DataFrame conforming to :attr:`BaseScraper.ARTICLE_COLUMNS`.
    """
    logger.info("Starting real article extraction (Group 1)...")

    if scrapers is not None:
        active_scrapers = list(scrapers)
        history_leads: list[BaseScraper] = []
    else:
        active_scrapers = build_scrapers_from_config(
            sources=sources,
            history_file=history_file,
            persist_history=False,
            custom_registry=custom_registry,
            source_registry=source_registry,
        )
        history_leads = _share_history_state(active_scrapers)

    collected_dfs: list[pd.DataFrame] = []
    try:
        for scraper in active_scrapers:
            try:
                df = scraper.run()
                if not df.empty:
                    collected_dfs.append(df)
            except SourceNotAllowedError as e:
                logger.warning(f"Skipping {scraper.__class__.__name__}: {e}")
            except Exception as e:
                logger.error(f"Critical error in {scraper.__class__.__name__}: {e}")
    finally:
        for lead in history_leads:
            if lead._new_history_rows:
                lead.save_history()

    if collected_dfs:
        return pd.concat(collected_dfs, ignore_index=True)

    return pd.DataFrame(columns=BaseScraper.ARTICLE_COLUMNS)
