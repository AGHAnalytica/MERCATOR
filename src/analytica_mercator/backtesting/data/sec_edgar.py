"""Fetch SEC EDGAR Form 8-K material-event filings for historical backtesting.

Queries the EDGAR submissions API per company, keeps 8-K filings with configured
item codes, and stores them as Parquet for the historical news pipeline.
"""

import logging
import os
from typing import Any

import pandas as pd
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

FILING_COLUMNS = [
    "cik",
    "accession_number",
    "items",
    "acceptance_datetime",
    "filing_date",
    "primary_document",
]


def _build_user_agent() -> str:
    """Return the SEC-compliant ``User-Agent`` header value from the environment.

    Returns:
        Contact string from ``SEC_USER_AGENT``
        (e.g. ``"AGH Analytica name@agh.edu.pl"``).

    Raises:
        ValueError: If ``SEC_USER_AGENT`` is missing or blank.
    """

    load_dotenv()
    user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise ValueError(
            "SEC_USER_AGENT is not set. Add it to .env, e.g. "
            'SEC_USER_AGENT="AGH Analytica name@agh.edu.pl".'
        )
    return user_agent


def _parse_ticker_cik_map(payload: dict[str, Any]) -> dict[str, str]:
    """Map tickers to zero-padded CIKs from SEC ``company_tickers.json`` payload.

    Args:
        payload: Raw JSON dict keyed by row index, each value holding
            ``cik_str`` (int) and ``ticker`` (str).

    Returns:
        Mapping of uppercase ticker to 10-digit zero-padded CIK string,
        e.g. ``{"AAPL": "0000320193"}``.
    """

    return {
        str(row["ticker"]).upper(): str(row["cik_str"]).zfill(10)
        for row in payload.values()
    }


def _filter_8k_filings(
    submissions: dict[str, Any], target_items: list[str]
) -> pd.DataFrame:
    """Select Form 8-K filings with target item codes from an EDGAR submissions payload.

    Args:
        submissions: Parsed ``CIK{cik}.json`` response; filings are read from
            ``filings.recent`` (parallel per-field lists).
        target_items: 8-K item codes to keep (e.g. ``["1.01", "2.02"]``); a filing
            matches if any of its items is in this list.

    Returns:
        DataFrame with one row per matching filing and columns ``cik`` (10-digit),
        ``accession_number``, ``items``, ``acceptance_datetime`` (UTC),
        ``filing_date``, ``primary_document``. Amendments (``8-K/A``) are excluded.
    """

    filings = pd.DataFrame(submissions["filings"]["recent"])
    filings = filings[filings["form"] == "8-K"]

    if filings.empty:
        return pd.DataFrame(columns=FILING_COLUMNS)

    target = set(target_items)
    has_target_item = (
        filings["items"].str.split(",").map(lambda codes: bool(target & set(codes)))
    )
    filings = filings[has_target_item]

    filings = filings.copy()
    filings["cik"] = str(submissions["cik"]).zfill(10)
    filings = filings.rename(
        columns={
            "accessionNumber": "accession_number",
            "acceptanceDateTime": "acceptance_datetime",
            "filingDate": "filing_date",
            "primaryDocument": "primary_document",
        }
    )

    filings = filings[FILING_COLUMNS]

    filings["acceptance_datetime"] = pd.to_datetime(
        filings["acceptance_datetime"], utc=True
    )
    return filings.reset_index(drop=True)
