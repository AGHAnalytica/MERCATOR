"""Hyperparameters and declarative source definitions for live news scrapers."""

from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _require_non_blank(value: str, field_name: str) -> str:
    """Strip and require a non-empty string field."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"'{field_name}' cannot be empty or whitespace.")
    return cleaned


def _require_http_url(value: str, field_name: str) -> str:
    """Validate that a configured endpoint is a non-empty HTTP(S) URL."""
    cleaned = _require_non_blank(value, field_name)
    parsed = urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"'{field_name}' must be a valid http(s) URL with a hostname: {value!r}"
        )
    return cleaned


def _require_non_blank_patterns(values: list[str]) -> list[str]:
    """Validate that exclude URL patterns contain no empty or blank entries."""
    return [_require_non_blank(item, "exclude_url_patterns") for item in values]


class BaseScraperSourceConfig(BaseModel):
    """Shared declarative fields for a configured live scraper source."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    source_name: str
    min_content_length: int | None = Field(default=None, ge=1)
    fetch_delay: float | None = Field(default=None, ge=0.0)
    max_concurrent: int | None = Field(default=None, ge=1)

    @field_validator("source_name")
    @classmethod
    def _validate_source_name(cls, value: str) -> str:
        return _require_non_blank(value, "source_name")


class RSSScraperConfig(BaseScraperSourceConfig):
    """Configuration for the generic XML/RSS scraper engine."""

    type: Literal["rss"] = "rss"
    rss_feeds: list[str] = Field(min_length=1)
    exclude_url_patterns: list[str] = Field(default_factory=list)
    strip_query_string: bool = False
    fetch_full_article: bool = True

    @field_validator("rss_feeds")
    @classmethod
    def _validate_rss_feeds(cls, values: list[str]) -> list[str]:
        return [_require_http_url(url, "rss_feeds") for url in values]

    @field_validator("exclude_url_patterns")
    @classmethod
    def _validate_exclude_patterns(cls, values: list[str]) -> list[str]:
        return _require_non_blank_patterns(values)


class HTMLHubScraperConfig(BaseScraperSourceConfig):
    """Configuration for the generic HTML hub + OpenGraph scraper engine."""

    type: Literal["html_hub"] = "html_hub"
    base_url: str
    hub_urls: list[str] = Field(min_length=1)
    article_url_pattern: str = "/article/"
    exclude_url_patterns: list[str] = Field(default_factory=list)
    strip_query_string: bool = False
    title_meta_property: str = "og:title"
    date_meta_property: str = "article:published_time"

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return _require_http_url(value, "base_url")

    @field_validator("hub_urls")
    @classmethod
    def _validate_hub_urls(cls, values: list[str]) -> list[str]:
        return [_require_http_url(url, "hub_urls") for url in values]

    @field_validator("exclude_url_patterns")
    @classmethod
    def _validate_exclude_patterns(cls, values: list[str]) -> list[str]:
        return _require_non_blank_patterns(values)

    @field_validator("title_meta_property", "date_meta_property")
    @classmethod
    def _validate_meta_property(cls, value: str) -> str:
        return _require_non_blank(value, "meta_property")


class CustomScraperConfig(BaseScraperSourceConfig):
    """Configuration for a registered API or custom BaseScraper subclass.

    ``scraper_class`` accepts either a key registered via
    ``register_scraper()`` or an import path within ``analytica_mercator``
    formatted as ``"analytica_mercator.module:ClassName"``. Extra constructor
    keyword arguments can be supplied via ``options``.
    """

    type: Literal["api", "custom"]
    scraper_class: str
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("scraper_class")
    @classmethod
    def _validate_scraper_class(cls, value: str) -> str:
        return _require_non_blank(value, "scraper_class")


ScraperSourceConfig = Annotated[
    RSSScraperConfig | HTMLHubScraperConfig | CustomScraperConfig,
    Field(discriminator="type"),
]


class ScrapingHyperparams(BaseModel):
    """Global scraper thresholds, HTTP settings, and declarative source configs."""

    min_article_length: int = 200
    feed_only_min_length: int = 40
    history_retention_hours: float = 4.0
    fetch_delay: float = 0.5
    max_concurrent: int = 15
    request_timeout: int = 15
    user_agent: str = "AGH_Analytica_scraper/1.0 (contact: agh_analytica@gmail.com)"
    sources: dict[str, ScraperSourceConfig] = Field(default_factory=dict)
