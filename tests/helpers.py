"""Shared offline test builders for source registry entries."""

from datetime import date
from typing import Any

from analytica_mercator.config import SourceEntry


def make_source_entry(
    domain: str,
    *,
    status: str = "allowed",
    method: str | None = None,
    fetch_delay: float | None = None,
    user_agent: str | None = None,
    **overrides: Any,
) -> SourceEntry:
    """Build a valid ``SourceEntry`` for offline scraper and registry tests.

    Args:
        domain: Bare lowercase source hostname.
        status: Registry status (defaults to ``"allowed"``).
        method: Access method; defaults to ``"scraping"`` when
            ``status == "allowed"`` and ``"none"`` otherwise.
        fetch_delay: Optional per-source delay override in seconds.
        user_agent: Optional per-source ``User-Agent`` header override.
        **overrides: Extra field overrides passed to
            ``SourceEntry.model_validate``.

    Returns:
        Validated ``SourceEntry`` instance.
    """
    resolved_method = (
        method
        if method is not None
        else ("scraping" if status == "allowed" else "none")
    )
    payload: dict[str, Any] = {
        "name": domain,
        "domain": domain,
        "status": status,
        "method": resolved_method,
        "robots": {
            "url": f"https://{domain}/robots.txt",
            "browser_checked": False,
        },
        "tos": {},
        "paywall": False,
        "fetch_delay": fetch_delay,
        "user_agent": user_agent,
        "checked_by": "test",
        "checked_at": date(2026, 1, 1),
    }
    payload.update(overrides)
    return SourceEntry.model_validate(payload)
