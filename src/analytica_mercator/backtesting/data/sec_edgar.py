"""Fetch SEC EDGAR Form 8-K material-event filings for historical backtesting.

Queries the EDGAR submissions API per company, keeps 8-K filings with configured
item codes, downloads the filing text (primary document plus Exhibit 99 press
releases), and stores it as Hive-partitioned Parquet in the historical news schema.
"""

import html
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from analytica_mercator.config import config
from analytica_mercator.config._backtesting import SecEdgarConfig
from analytica_mercator.preprocessing.clean_data import (
    clean_html_content,
    generate_doc_hash,
    normalize_plain_text,
    strip_html_fragments,
)

logger = logging.getLogger(__name__)

PROVIDER = "sec_edgar"
SOURCE_NAME = "SEC EDGAR"

FILING_COLUMNS = [
    "cik",
    "accession_number",
    "items",
    "acceptance_datetime",
    "filing_date",
    "primary_document",
]
NEWS_COLUMNS = ["doc_hash", "provider", "source", "url", "date", "title", "content"]

ITEM_TITLES = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "2.02": "Results of Operations and Financial Condition",
    "4.02": "Non-Reliance on Previously Issued Financial Statements",
}
EXHIBIT_99_PATTERN = re.compile(r"ex(?:hibit)?[-_]?99", re.IGNORECASE)
HTML_SUFFIXES = (".htm", ".html")
HTML_START_PATTERN = re.compile(r"<html[\s>]", re.IGNORECASE)
IX_HEADER_PATTERN = re.compile(r"<ix:header>.*?</ix:header>", re.IGNORECASE | re.DOTALL)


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


def _build_document_url(
    template: str, cik: str, accession_number: str, document: str
) -> str:
    """Format the EDGAR Archives URL of a file inside a filing folder.

    Args:
        template: ``archives_url`` with ``{cik}``, ``{accession}``, ``{document}``.
        cik: Zero-padded CIK, e.g. ``"0000320193"``.
        accession_number: Dashed accession, e.g. ``"0000320193-24-000120"``.
        document: Filename inside the filing folder, e.g. ``"aapl-20241031.htm"``
            or ``"index.json"``.

    Returns:
        Absolute URL with the CIK unpadded and the accession number undashed.
    """
    return template.format(
        cik=str(int(cik)),
        accession=accession_number.replace("-", ""),
        document=document,
    )


def _select_exhibit_99_documents(
    filing_index: dict[str, Any], primary_document: str
) -> list[str]:
    """Pick Exhibit 99 HTML files (press releases) from a filing ``index.json``.

    Args:
        filing_index: Parsed ``index.json`` with ``directory.item`` file entries.
        primary_document: Primary 8-K filename, excluded from the result.

    Returns:
        Sorted Exhibit 99 filenames, e.g. ``["aapl-20241031xex991.htm"]``.
    """
    names = [item["name"] for item in filing_index["directory"].get("item", [])]
    return sorted(
        name
        for name in names
        if name != primary_document
        and name.lower().endswith(HTML_SUFFIXES)
        and EXHIBIT_99_PATTERN.search(name)
    )


def _prepare_filing_html(raw_html: str) -> str:
    """Strip EDGAR wrappers that break HTML parsing or leak machine-readable data.

    Drops everything before the first ``<html`` tag (XML declarations and SGML
    ``<DOCUMENT>``/``<TYPE>`` headers on exhibits) and removes hidden inline XBRL
    ``<ix:header>`` blocks, whose contexts would otherwise appear as text.

    Args:
        raw_html: Raw EDGAR document markup.

    Returns:
        Plain HTML document ready for text extraction.
    """
    html_start = HTML_START_PATTERN.search(raw_html)
    document = raw_html[html_start.start() :] if html_start else raw_html
    return IX_HEADER_PATTERN.sub("", document)


def _html_to_text(raw_html: str) -> str:
    """Convert filing HTML to plain text, falling back to tag stripping.

    Trafilatura targets article layouts and may return nothing for table-heavy
    filings; the regex stripper then keeps the full document text with HTML
    entities (e.g. ``&#160;``) decoded.

    Args:
        raw_html: Raw HTML of an EDGAR document.

    Returns:
        Normalized plain text, or ``""`` for empty input.
    """
    document = _prepare_filing_html(raw_html)
    return clean_html_content(document) or normalize_plain_text(
        html.unescape(strip_html_fragments(document))
    )


def _build_news_title(ticker: str, items: str) -> str:
    """Build a headline naming the ticker and the target 8-K items it reports.

    Args:
        ticker: Instrument ticker, e.g. ``"AAPL"``.
        items: Comma-separated 8-K item codes, e.g. ``"2.02,9.01"``.

    Returns:
        Headline such as
        ``"AAPL Form 8-K: Item 2.02 Results of Operations and Financial Condition"``;
        item codes without a known title (e.g. ``9.01``) are omitted.
    """
    described = [
        f"Item {code} {ITEM_TITLES[code]}"
        for code in items.split(",")
        if code in ITEM_TITLES
    ]
    return f"{ticker} Form 8-K: {'; '.join(described)}"


def _to_news_records(filings: pd.DataFrame) -> pd.DataFrame:
    """Map filings with downloaded text to the historical news schema.

    ``date`` is the EDGAR acceptance timestamp (when the filing became public),
    so replayed backtests never see an event before the market could.

    Args:
        filings: Rows with ``ticker``, :data:`FILING_COLUMNS`, ``url`` and
            ``content``; rows with empty content are dropped.

    Returns:
        DataFrame with :data:`NEWS_COLUMNS`.
    """
    news = filings[filings["content"].str.len() > 0].copy()
    news["doc_hash"] = news["content"].map(generate_doc_hash)
    news["provider"] = PROVIDER
    news["source"] = SOURCE_NAME
    news["date"] = news["acceptance_datetime"]
    news["title"] = [
        _build_news_title(ticker, items)
        for ticker, items in zip(news["ticker"], news["items"], strict=True)
    ]
    return news[NEWS_COLUMNS].reset_index(drop=True)


def _write_partitioned(news: pd.DataFrame, output_dir: Path) -> None:
    """Append news rows as ``year=YYYY/month=M`` Parquet files under ``output_dir``.

    Uses the same layout as the Alpaca fetcher, with unique filenames so repeated
    runs never overwrite earlier batches.

    Args:
        news: DataFrame with :data:`NEWS_COLUMNS`.
        output_dir: Provider root directory, e.g. ``news/raw/sec_edgar``.
    """
    if news.empty:
        return
    dates = pd.to_datetime(news["date"], utc=True)
    for (year, month), group in news.groupby([dates.dt.year, dates.dt.month]):
        partition_dir = output_dir / f"year={year}" / f"month={month}"
        partition_dir.mkdir(parents=True, exist_ok=True)
        file_path = partition_dir / f"batch_{uuid.uuid4().hex[:8]}.parquet"
        group.to_parquet(file_path, index=False, engine="pyarrow")


def _load_written_urls(output_dir: Path) -> set[str]:
    """Return document URLs already stored under ``output_dir`` for resumable runs.

    Args:
        output_dir: Provider root directory with partitioned Parquet files.

    Returns:
        Set of stored ``url`` values; empty if nothing was written yet.
    """
    files = sorted(output_dir.rglob("*.parquet")) if output_dir.exists() else []
    if not files:
        return set()
    urls = pd.concat(
        [pd.read_parquet(path, columns=["url"]) for path in files], ignore_index=True
    )
    return set(urls["url"].astype(str))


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
            Mapping of uppercase ticker to 10-digit CIK, e.g.
            ``{"AAPL": "0000320193"}``.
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

    def fetch_filings(
        self, tickers: list[str], start_date: str | None = None
    ) -> pd.DataFrame:
        """Fetch target 8-K filings for each ticker and combine them into one frame.

        Tickers are matched to SEC CIKs with dots replaced by dashes
        (``BRK.B`` -> ``BRK-B``); tickers unknown to SEC are logged and skipped.

        Args:
            tickers: Instrument tickers, e.g. from the backtest universe.
            start_date: Earliest needed filing date passed to
                :meth:`fetch_company_filings`.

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
            filings = self.fetch_company_filings(cik, start_date=start_date)
            filings["ticker"] = ticker
            frames.append(filings)

        if not frames:
            return pd.DataFrame(columns=["ticker", *FILING_COLUMNS])
        combined = pd.concat(frames, ignore_index=True)
        return combined[["ticker", *FILING_COLUMNS]]

    def fetch_filing_text(
        self, cik: str, accession_number: str, primary_document: str
    ) -> str:
        """Download a filing's primary document and Exhibit 99 press releases.

        Earnings 8-Ks (Item 2.02) carry the actual numbers in Exhibit 99.1, so the
        exhibits are appended after the primary document text. A missing
        ``index.json`` only drops the exhibits, not the filing.

        Args:
            cik: 10-digit zero-padded company CIK.
            accession_number: Dashed accession number of the filing.
            primary_document: Primary 8-K filename from the submissions API.

        Returns:
            Plain text of the primary document followed by its Exhibit 99 files.
        """
        template = self.settings.archives_url
        primary_url = _build_document_url(
            template, cik, accession_number, primary_document
        )
        texts = [_html_to_text(self._get(primary_url).text)]

        index_url = _build_document_url(template, cik, accession_number, "index.json")
        try:
            filing_index = self._get_json(index_url)
        except requests.HTTPError as error:
            logger.warning(f"No filing index for {accession_number}: {error}")
            filing_index = {"directory": {"item": []}}

        for exhibit in _select_exhibit_99_documents(filing_index, primary_document):
            exhibit_url = _build_document_url(template, cik, accession_number, exhibit)
            texts.append(_html_to_text(self._get(exhibit_url).text))

        return "\n\n".join(text for text in texts if text)

    def run(
        self,
        tickers: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        output_dir: Path | None = None,
    ) -> int:
        """Download target 8-K filings with text and append them as partitioned news.

        Filings already stored under ``output_dir`` (matched by document URL) are
        skipped, so an interrupted run resumes where it stopped. Text is written
        every ``settings.batch_flush_size`` filings; a filing whose documents keep
        failing is logged and skipped.

        Args:
            tickers: Instrument tickers to cover.
            start_date: Inclusive ``YYYY-MM-DD`` lower bound on acceptance time;
                defaults to ``config.backtesting.timeframe.start_date``.
            end_date: Inclusive ``YYYY-MM-DD`` upper bound on acceptance date;
                defaults to ``config.backtesting.timeframe.end_date``.
            output_dir: Destination root; defaults to
                ``config.paths.historical.raw_news_dir("sec_edgar")``.

        Returns:
            Number of news records written in this run.
        """
        start = start_date or config.backtesting.timeframe.start_date
        end = end_date or config.backtesting.timeframe.end_date
        destination = output_dir or config.paths.historical.raw_news_dir(PROVIDER)

        filings = self.fetch_filings(tickers, start_date=start)
        accepted = filings["acceptance_datetime"]
        in_window = (accepted >= pd.Timestamp(start, tz="UTC")) & (
            accepted < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        )
        filings = filings[in_window].copy()
        filings["url"] = [
            _build_document_url(self.settings.archives_url, cik, accession, document)
            for cik, accession, document in zip(
                filings["cik"],
                filings["accession_number"],
                filings["primary_document"],
                strict=True,
            )
        ]
        filings = filings[~filings["url"].isin(_load_written_urls(destination))]
        logger.info(f"{len(filings)} SEC 8-K filings to download ({start} to {end}).")

        written = 0
        batch: list[dict[str, Any]] = []
        for filing in filings.to_dict(orient="records"):
            try:
                filing["content"] = self.fetch_filing_text(
                    filing["cik"],
                    filing["accession_number"],
                    filing["primary_document"],
                )
            except (requests.HTTPError, RuntimeError) as error:
                logger.warning(f"Skipping filing {filing['url']}: {error}")
                continue
            batch.append(filing)
            if len(batch) >= self.settings.batch_flush_size:
                written += self._flush(batch, destination)
        written += self._flush(batch, destination)

        logger.info(f"Wrote {written} SEC 8-K news records to {destination}.")
        return written

    @staticmethod
    def _flush(batch: list[dict[str, Any]], destination: Path) -> int:
        """Convert buffered filings to news records, write them, and clear the batch.

        Args:
            batch: Filing dicts with ``content``; emptied in place.
            destination: Provider root directory for partitioned Parquet.

        Returns:
            Number of news records written.
        """
        if not batch:
            return 0
        news = _to_news_records(pd.DataFrame.from_records(batch))
        _write_partitioned(news, destination)
        batch.clear()
        return len(news)
