"""Config-driven news and content scraping package."""

from .base_scraper import BaseScraper, SourceNotAllowedError
from .html_hub_scraper import HTMLHubScraper
from .rss_scraper import RSSScraper
from .scrape_runner import (
    CUSTOM_SCRAPER_REGISTRY,
    build_scraper,
    build_scrapers_from_config,
    register_scraper,
    run_real_scrapers,
)

__all__ = [
    "BaseScraper",
    "CUSTOM_SCRAPER_REGISTRY",
    "HTMLHubScraper",
    "RSSScraper",
    "SourceNotAllowedError",
    "build_scraper",
    "build_scrapers_from_config",
    "register_scraper",
    "run_real_scrapers",
]
