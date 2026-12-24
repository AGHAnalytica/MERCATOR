"""Text cleaning, timestamp normalization, and document hashing utilities."""

import hashlib
import logging
import re
import unicodedata
from datetime import UTC, datetime
from typing import cast

import dateparser
import pandas as pd
import trafilatura

from analytica_mercator.config import config

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"\W+")
# Markup requires a letter, "/", "!" or "?" right after "<", so comparisons in plain
# text ("margin < 40%, revenue > $35 billion") are not mistaken for tags.
_HTML_TAG_RE = re.compile(r"<[A-Za-z/!?][^>]*>")
MIN_ARTICLE_LENGTH = int(config.hyperparams.scraping.min_article_length)


def normalize_date_to_utc(raw_date_str: str) -> datetime | None:
    """Parse an arbitrary date string into a timezone-aware UTC datetime.

    Args:
        raw_date_str: Raw publication timestamp string from article metadata.

    Returns:
        UTC-aware ``datetime`` instance, or ``None`` if empty or unparseable.
    """
    if not raw_date_str:
        return None

    parsed_date = dateparser.parse(
        raw_date_str, settings={"TIMEZONE": "UTC", "RETURN_AS_TIMEZONE_AWARE": True}
    )
    if parsed_date:
        return cast(datetime, parsed_date.astimezone(UTC))
    return None


def normalize_plain_text(raw_text: str) -> str:
    """Normalize Unicode (NFKC) and collapse runs of whitespace in plain text.

    Args:
        raw_text: Unstructured plain text.

    Returns:
        Normalized single-spaced string, or ``""`` if empty.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", raw_text)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def clean_html_content(raw_html: str) -> str:
    """Extract main article body from raw HTML via Trafilatura and normalize whitespace.

    Args:
        raw_html: Raw HTML markup of the article page.

    Returns:
        Cleaned plain-text body, or ``""`` if extraction fails.
    """
    if not raw_html or not isinstance(raw_html, str):
        return ""
    try:
        text = trafilatura.extract(
            raw_html, include_comments=False, include_tables=False
        )
    except Exception as e:
        logger.warning(f"Trafilatura error during extraction: {e}")
        return ""
    if not text:
        return ""
    return normalize_plain_text(text)


def strip_html_fragments(raw_html: str) -> str:
    """Fast regex-based HTML tag stripper for pre-extracted HTML snippets/fragments.

    Comparison signs in plain text (``"< 40%"``) are preserved.

    Args:
        raw_html: HTML fragment or plain text string.

    Returns:
        Normalized plain text without HTML tags.
    """
    if not raw_html or not isinstance(raw_html, str):
        return ""
    stripped = _HTML_TAG_RE.sub(" ", raw_html)
    return normalize_plain_text(stripped)


def is_valid_article(clean_text: str, min_length: int = MIN_ARTICLE_LENGTH) -> bool:
    """Return whether cleaned text meets the minimum character length threshold.

    Args:
        clean_text: Normalized article text.
        min_length: Minimum required character count (defaults to 200).

    Returns:
        ``True`` if ``len(clean_text) >= min_length``, ``False`` otherwise.
    """
    if not clean_text:
        return False
    return len(clean_text) >= min_length


def generate_doc_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest over alphanumeric-normalized text.

    Args:
        text: Cleaned article or post text.

    Returns:
        64-character hex SHA-256 digest, or ``""`` if input contains no alphanumeric
        chars.
    """
    if not text:
        return ""

    standardized_text = _NON_ALNUM_RE.sub("", text.lower())
    if not standardized_text:
        return ""

    return hashlib.sha256(standardized_text.encode("utf-8")).hexdigest()


_URL_DOMAIN_TO_SOURCE: dict[str, str] = {
    "sec.gov": "SEC EDGAR",
    "bloomberg.com": "Bloomberg",
    "reuters.com": "Reuters",
    "wsj.com": "Wall Street Journal",
    "ft.com": "Financial Times",
    "apnews.com": "AP News",
    "bbc.com": "BBC",
    "bbc.co.uk": "BBC",
    "biznes.pap.pl": "PAP Biznes",
    "cnbc.com": "CNBC",
    "benzinga.com": "Benzinga",
    "bankier.pl": "Bankier.pl",
    "marketwatch.com": "MarketWatch",
    "finance.yahoo.com": "Yahoo Finance",
    "yahoo.com": "Yahoo Finance",
    "seekingalpha.com": "Seeking Alpha",
    "fool.com": "Motley Fool",
    "investing.com": "Investing.com",
}


def _infer_source_from_url(url: object) -> str:
    """Infer a canonical publisher name from an article URL when ``source`` is blank."""
    if not isinstance(url, str) or not url:
        return "unknown"
    lower_url = url.lower()
    for domain, canonical in _URL_DOMAIN_TO_SOURCE.items():
        if domain in lower_url:
            return canonical
    return "unknown"


def normalize_source_column(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize the publisher column name to ``source_name`` across pipelines.

    Normalizes publishers to canonical display names (e.g. ``"benzinga"`` ->
    ``"Benzinga"``) and infers the publisher from the ``url`` column when
    ``source_name`` is blank or null so credibility weights and DCIM per-source
    echo-chamber penalties remain consistent.

    Args:
        df: Articles DataFrame that may use either ``source`` or ``source_name``.

    Returns:
        DataFrame copy guaranteed to use ``source_name`` with canonical values.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    if "source_name" not in out.columns and "source" in out.columns:
        out = out.rename(columns={"source": "source_name"})
    if "source_name" in out.columns:
        cleaned = out["source_name"].fillna("").astype(str).str.strip()
        blank_mask = cleaned == ""
        if blank_mask.any():
            if "url" in out.columns:
                inferred = out.loc[blank_mask, "url"].apply(_infer_source_from_url)
                cleaned = cleaned.where(~blank_mask, inferred)
            else:
                cleaned = cleaned.where(~blank_mask, "unknown")
        canonical_map = {
            **{domain.lower(): name for domain, name in _URL_DOMAIN_TO_SOURCE.items()},
            **{str(k).strip().lower(): str(k).strip() for k in config.sources},
        }
        lower_cleaned = cleaned.str.lower().str.removeprefix("www.")
        mapped = lower_cleaned.map(canonical_map)
        out["source_name"] = mapped.fillna(cleaned)
    return out
