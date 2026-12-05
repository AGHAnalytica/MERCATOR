"""Fetch SEC EDGAR Form 8-K material-event filings for historical backtesting.

Queries the EDGAR submissions API per company, keeps 8-K filings with configured
item codes, and stores them as Parquet for the historical news pipeline.
"""

import logging
import os
import time
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from analytica_mercator.config import config
from analytica_mercator.config._backtesting import SecEdgarConfig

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


def _select_archive_pages(submissions: dict[str, Any], start_date: str) -> list[str]:
    """Return names of older EDGAR filings pages that reach ``start_date`` or later.

    Args:
        submissions: Parsed ``CIK{cik}.json`` response with ``filings.files``.
        start_date: Earliest needed filing date (``YYYY-MM-DD``).

    Returns:
        Page filenames (``name``) whose ``filingTo`` is on or after ``start_date``.
    """
    pages = submissions["filings"].get("files", [])
    names = []
    for page in pages:
        if page["filingTo"] >= start_date:
            names.append(page["name"])
    return names


class SecEdgarFetcher:
    """Download SEC EDGAR Form 8-K filings within the fair-access rate limit."""

    def __init__(self, session: requests.Session, settings: SecEdgarConfig) -> None:
        """Initialize the fetcher with an HTTP session and SEC EDGAR settings.

        Args:
            session: HTTP session with the SEC ``User-Agent`` header already set.
            settings: Endpoints, rate limit, retries and target 8-K items.
        """
        self.session = session
        self.settings = settings
        self._min_interval = 1.0 / settings.max_requests_per_second
        self._last_request_at = 0.0

    @classmethod
    def build_default(cls) -> "SecEdgarFetcher":
        """Build a fetcher from ``config.backtesting.sec_edgar`` and ``SEC_USER_AGENT``.

        Returns:
            Fetcher with a ``requests.Session`` carrying the SEC ``User-Agent``.

        Raises:
            ValueError: If ``SEC_USER_AGENT`` is missing or blank.
        """
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": _build_user_agent(),
                "Accept-Encoding": "gzip, deflate",
            }
        )
        return cls(session=session, settings=config.backtesting.sec_edgar)

    def _wait_for_rate_limit(self) -> None:
        """Sleep so consecutive requests are at least ``_min_interval`` apart."""
        time_passed = time.monotonic() - self._last_request_at
        if time_passed < self._min_interval:
            sleep_time = self._min_interval - time_passed
            time.sleep(sleep_time)
        self._last_request_at = time.monotonic()

    def _get(self, url: str) -> requests.Response:
        """GET ``url`` within the rate limit, retrying transient failures.

        Retries HTTP 429, 5xx and network errors with exponential backoff
        (``2 ** attempt`` seconds) up to ``settings.max_retries`` times.

        Args:
            url: Fully formatted SEC URL (JSON API or Archives document).

        Returns:
            Successful HTTP response.

        Raises:
            requests.HTTPError: On non-retryable 4xx responses (e.g. 404).
            RuntimeError: If all retries are exhausted.
        """
        for attempt in range(1, self.settings.max_retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self.session.get(url, timeout=self.settings.request_timeout)
            except requests.RequestException as error:
                logger.warning(f"SEC request failed ({error}); retry {attempt}: {url}")
                time.sleep(2**attempt)
                continue

            if response.status_code == 429 or response.status_code >= 500:
                logger.warning(
                    f"SEC returned {response.status_code}; retry {attempt}: {url}"
                )
                time.sleep(2**attempt)
                continue

            response.raise_for_status()
            return response

        raise RuntimeError(
            f"SEC request failed after {self.settings.max_retries} attempts: {url}"
        )

    def _get_json(self, url: str) -> dict[str, Any]:
        """GET ``url`` via :meth:`_get` and return the decoded JSON body.

        Args:
            url: Fully formatted SEC JSON endpoint URL.

        Returns:
            Parsed JSON response body.
        """
        return self._get(url).json()

    def fetch_ticker_cik_map(self) -> dict[str, str]:
        """Download SEC ``company_tickers.json`` and map tickers to padded CIKs.

        Returns:
            Mapping of uppercase ticker to 10-digit CIK, e.g.``{"AAPL": "0000320193"}``.
        """
        payload = self._get_json(self.settings.tickers_url)
        return _parse_ticker_cik_map(payload)

    def fetch_company_filings(
        self, cik: str, start_date: str | None = None
    ) -> pd.DataFrame:
        """Download one company's 8-K filings, including archive pages since a date.

        Reads ``filings.recent`` plus every ``filings.files`` page whose
        ``filingTo`` reaches ``start_date``, so long backtests are not cut off at
        the ~1000 most recent filings.

        Args:
            cik: 10-digit zero-padded company CIK.
            start_date: Earliest needed filing date (``YYYY-MM-DD``); defaults to
                ``config.backtesting.timeframe.start_date``.

        Returns:
            DataFrame with :data:`FILING_COLUMNS`, one row per matching 8-K.
        """
        url = self.settings.submissions_url.format(cik=cik)
        submissions = self._get_json(url)
        start = start_date or config.backtesting.timeframe.start_date
        frames = [_filter_8k_filings(submissions, self.settings.target_items)]
        for name in _select_archive_pages(submissions, start):
            url = self.settings.submissions_file_url.format(name=name)
            page = self._get_json(url)
            archived = {"cik": submissions["cik"], "filings": {"recent": page}}
            frames.append(_filter_8k_filings(archived, self.settings.target_items))

        combined = pd.concat(frames, ignore_index=True)
        combined["acceptance_datetime"] = pd.to_datetime(
            combined["acceptance_datetime"], utc=True
        )
        return combined

    def fetch_filings(self, tickers: list[str]) -> pd.DataFrame:
        """Fetch target 8-K filings for each ticker and combine them into one frame.

        Tickers are matched to SEC CIKs with dots replaced by dashes
        (``BRK.B`` -> ``BRK-B``); tickers unknown to SEC are logged and skipped.

        Args:
            tickers: Instrument tickers, e.g. from the backtest universe.

        Returns:
            DataFrame with ``ticker`` followed by :data:`FILING_COLUMNS`.
        """
        cik_map = self.fetch_ticker_cik_map()
        frames: list[pd.DataFrame] = []
        for ticker in tickers:
            sec_ticker = ticker.upper().replace(".", "-")
            cik = cik_map.get(sec_ticker)
            if cik is None:
                logger.warning(f"No SEC CIK for ticker {ticker}; skipping.")
                continue
            filings = self.fetch_company_filings(cik)
            filings["ticker"] = ticker
            frames.append(filings)

        if not frames:
            return pd.DataFrame(columns=["ticker", *FILING_COLUMNS])
        combined = pd.concat(frames, ignore_index=True)
        return combined[["ticker", *FILING_COLUMNS]]
