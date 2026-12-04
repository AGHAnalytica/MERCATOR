"""Pydantic schemas and loader for the versioned source legal registry."""

from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

SourceStatus = Literal["allowed", "forbidden", "unknown", "license_required"]
AccessMethod = Literal["scraping", "api", "rss", "dataset", "none"]
AlternativeType = Literal["api", "rss", "dataset", "license"]

DEFAULT_SOURCE_REGISTRY_PATH = (
    Path(__file__).resolve().parents[4] / "configs" / "source_registry.yaml"
)


class RobotsPolicy(BaseModel):
    """Robots.txt policy fields for a registered source."""

    model_config = ConfigDict(extra="forbid")

    url: str
    http_status: int | None = Field(default=None, ge=100, le=599)
    browser_checked: bool
    disallowed_paths: list[str] = Field(default_factory=list)
    crawl_delay: float | None = Field(default=None, ge=0.0)


class TosPolicy(BaseModel):
    """Terms-of-service restrictions for a registered source."""

    model_config = ConfigDict(extra="forbid")

    url: str | None = None
    forbids_automated_access: bool | None = None
    notes: str = ""


class SourceAlternative(BaseModel):
    """Alternative access route for a registered source."""

    model_config = ConfigDict(extra="forbid")

    type: AlternativeType
    notes: str


class SourceEntry(BaseModel):
    """Audited access policy for one external data source."""

    model_config = ConfigDict(extra="forbid")

    name: str
    domain: str
    status: SourceStatus = "unknown"
    method: AccessMethod = "none"
    robots: RobotsPolicy
    tos: TosPolicy
    alternatives: list[SourceAlternative] = Field(default_factory=list)
    paywall: bool
    fetch_delay: float | None = Field(default=None, ge=0.0)
    user_agent: str | None = None
    checked_by: str
    checked_at: date
    notes: str = ""

    @field_validator("domain")
    @classmethod
    def validate_domain(cls, value: str) -> str:
        """Normalize and validate a bare lowercase source hostname.

        Args:
            value: Raw domain string.

        Returns:
            Normalized lowercase hostname.

        Raises:
            ValueError: If the value is empty or is not a bare hostname.
        """
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("Source domain cannot be empty.")
        if any(character.isspace() for character in normalized):
            raise ValueError("Source domain cannot contain whitespace.")
        if "://" in normalized:
            raise ValueError("Source domain must not contain a URL scheme.")
        if ":" in normalized:
            raise ValueError("Source domain must not contain a port.")
        if "/" in normalized or "\\" in normalized:
            raise ValueError("Source domain must not contain slashes.")
        if normalized.endswith("."):
            raise ValueError("Source domain must not have a trailing dot.")
        hostname = urlsplit(f"https://{normalized}").hostname
        if hostname != normalized:
            raise ValueError(f"Source domain must be a bare hostname: {normalized}")
        return normalized

    @field_validator("user_agent")
    @classmethod
    def validate_user_agent(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only custom ``User-Agent`` overrides.

        Args:
            value: Optional custom user-agent string.

        Returns:
            Trimmed user-agent string or ``None``.

        Raises:
            ValueError: If a provided user-agent string is blank.
        """
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Source user_agent cannot be blank.")
        return trimmed

    @model_validator(mode="after")
    def validate_allowed_method(self) -> "SourceEntry":
        """Require a concrete access method whenever a source is ``allowed``.

        Returns:
            The validated source entry.

        Raises:
            ValueError: If ``status`` is ``allowed`` while ``method`` is ``none``.
        """
        if self.status == "allowed" and self.method == "none":
            raise ValueError(
                "Allowed sources must specify an access method other than 'none'."
            )
        return self


class SourceRegistryConfig(BaseModel):
    """Versioned container for all audited source entries."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    sources: dict[str, SourceEntry]

    @model_validator(mode="after")
    def validate_unique_domains(self) -> "SourceRegistryConfig":
        """Reject duplicate source domains across registry keys.

        Returns:
            The validated registry.

        Raises:
            ValueError: If any two entries use the same normalized domain.
        """
        seen: dict[str, str] = {}
        duplicates: set[str] = set()
        for key, entry in self.sources.items():
            if entry.domain in seen:
                duplicates.add(entry.domain)
            else:
                seen[entry.domain] = key
        if duplicates:
            duplicate_domains = ", ".join(sorted(duplicates))
            raise ValueError(
                f"Duplicate source domains in source registry: {duplicate_domains}"
            )
        return self


def load_sources(path: Path | None = None) -> dict[str, SourceEntry]:
    """Load and validate the source registry from YAML.

    Args:
        path: Optional registry path; uses the default repository path otherwise.

    Returns:
        Source entries keyed by normalized bare hostname.

    Raises:
        FileNotFoundError: If the registry file does not exist.
    """
    target_path = path or DEFAULT_SOURCE_REGISTRY_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Source registry not found: {target_path}")
    with target_path.open(encoding="utf-8") as registry_file:
        raw = yaml.safe_load(registry_file)
    registry = SourceRegistryConfig.model_validate(raw)
    return {entry.domain: entry for entry in registry.sources.values()}
