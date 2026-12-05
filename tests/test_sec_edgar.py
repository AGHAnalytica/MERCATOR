"""Tests for SEC EDGAR 8-K parsing helpers and SecEdgarFetcher HTTP retries."""

from unittest.mock import MagicMock

import pytest
import requests

from analytica_mercator.backtesting.data import sec_edgar
from analytica_mercator.config import config

TARGET_ITEMS = ["1.01", "1.02", "2.02", "4.02"]


def _make_submissions(cik: str, filings: list[dict[str, str]]) -> dict:
    """Build a minimal EDGAR ``CIK{cik}.json`` payload from per-filing dicts."""
    fields = [
        "accessionNumber",
        "form",
        "items",
        "acceptanceDateTime",
        "filingDate",
        "primaryDocument",
    ]
    recent = {field: [filing[field] for filing in filings] for field in fields}
    return {"cik": cik, "filings": {"recent": recent}}


def _make_filing(accession: str, form: str, items: str) -> dict[str, str]:
    """Build one filing dict with fixed dates and a document name."""
    return {
        "accessionNumber": accession,
        "form": form,
        "items": items,
        "acceptanceDateTime": "2024-10-31T16:30:42.000Z",
        "filingDate": "2024-10-31",
        "primaryDocument": f"{accession}.htm",
    }


def test_build_user_agent_returns_stripped_value(monkeypatch):
    """Return SEC_USER_AGENT with surrounding whitespace removed."""
    monkeypatch.setattr(sec_edgar, "load_dotenv", lambda: None)
    monkeypatch.setenv("SEC_USER_AGENT", "  AGH Analytica test@agh.edu.pl  ")

    assert sec_edgar._build_user_agent() == "AGH Analytica test@agh.edu.pl"


def test_build_user_agent_raises_when_missing(monkeypatch):
    """Raise ValueError when SEC_USER_AGENT is not set."""
    monkeypatch.setattr(sec_edgar, "load_dotenv", lambda: None)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)

    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        sec_edgar._build_user_agent()


def test_parse_ticker_cik_map_uppercases_and_zero_pads():
    """Map lowercase tickers to uppercase keys with 10-digit zero-padded CIKs."""
    payload = {
        "0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple Inc."},
        "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire Hathaway"},
    }
    assert sec_edgar._parse_ticker_cik_map(payload) == {
        "AAPL": "0000320193",
        "BRK-B": "0001067983",
    }


def test_filter_8k_filings_keeps_only_target_8k_items():
    """Keep 8-K filings with a target item; drop other forms, items and 8-K/A."""
    submissions = _make_submissions(
        "320193",
        [
            _make_filing("keep-earnings", "8-K", "2.02,9.01"),
            _make_filing("drop-quarterly", "10-Q", ""),
            _make_filing("drop-officer-change", "8-K", "5.02"),
            _make_filing("drop-amendment", "8-K/A", "2.02"),
        ],
    )

    result = sec_edgar._filter_8k_filings(submissions, TARGET_ITEMS)

    assert result["accession_number"].tolist() == ["keep-earnings"]


def test_filter_8k_filings_output_schema():
    """Return FILING_COLUMNS with zero-padded CIK and UTC acceptance timestamps."""
    submissions = _make_submissions("320193", [_make_filing("earnings", "8-K", "2.02")])

    result = sec_edgar._filter_8k_filings(submissions, TARGET_ITEMS)

    assert list(result.columns) == sec_edgar.FILING_COLUMNS
    assert result.loc[0, "cik"] == "0000320193"
    assert str(result["acceptance_datetime"].dt.tz) == "UTC"


def test_filter_8k_filings_handles_company_without_filings():
    """Return an empty frame with FILING_COLUMNS when the company has no filings."""
    result = sec_edgar._filter_8k_filings(_make_submissions("1", []), TARGET_ITEMS)

    assert result.empty
    assert list(result.columns) == sec_edgar.FILING_COLUMNS


def _make_response(status_code: int, body: dict | None = None) -> MagicMock:
    """Build a fake ``requests.Response`` with a status code and JSON body."""
    response = MagicMock(status_code=status_code)
    response.json.return_value = body
    if status_code >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(str(status_code))
    return response


def _make_fetcher(session: MagicMock) -> sec_edgar.SecEdgarFetcher:
    """Build a fetcher around a fake session using default SEC EDGAR settings."""
    return sec_edgar.SecEdgarFetcher(session, config.backtesting.sec_edgar)


def test_get_json_retries_transient_errors_then_succeeds(monkeypatch):
    """Retry 429, network errors and 5xx with backoff until a 200 response."""
    monkeypatch.setattr(sec_edgar.time, "sleep", lambda seconds: None)
    session = MagicMock()
    session.get.side_effect = [
        _make_response(429),
        requests.ConnectionError("down"),
        _make_response(503),
        _make_response(200, {"ok": True}),
    ]

    result = _make_fetcher(session)._get_json("https://example.test")

    assert result == {"ok": True}
    assert session.get.call_count == 4


def test_get_json_raises_immediately_on_client_error(monkeypatch):
    """Raise HTTPError on 404 after a single request without retrying."""
    monkeypatch.setattr(sec_edgar.time, "sleep", lambda seconds: None)
    session = MagicMock()
    session.get.return_value = _make_response(404)

    with pytest.raises(requests.HTTPError):
        _make_fetcher(session)._get_json("https://example.test")

    assert session.get.call_count == 1


def test_get_json_raises_after_exhausting_retries(monkeypatch):
    """Raise RuntimeError after max_retries consecutive 5xx responses."""
    monkeypatch.setattr(sec_edgar.time, "sleep", lambda seconds: None)
    session = MagicMock()
    session.get.return_value = _make_response(500)

    with pytest.raises(RuntimeError):
        _make_fetcher(session)._get_json("https://example.test")

    assert session.get.call_count == config.backtesting.sec_edgar.max_retries


def test_fetch_ticker_cik_map_requests_tickers_url_and_parses(monkeypatch):
    """Request the configured tickers URL and return the parsed CIK mapping."""
    fetcher = _make_fetcher(MagicMock())
    get_json = MagicMock(
        return_value={"0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple"}}
    )
    monkeypatch.setattr(fetcher, "_get_json", get_json)

    result = fetcher.fetch_ticker_cik_map()

    get_json.assert_called_once_with(config.backtesting.sec_edgar.tickers_url)
    assert result == {"AAPL": "0000320193"}


def test_fetch_company_filings_formats_cik_url_and_filters(monkeypatch):
    """Request the CIK-formatted submissions URL and return filtered 8-K filings."""
    fetcher = _make_fetcher(MagicMock())
    get_json = MagicMock(
        return_value=_make_submissions(
            "320193",
            [
                _make_filing("earnings", "8-K", "2.02"),
                _make_filing("quarterly", "10-Q", ""),
            ],
        )
    )
    monkeypatch.setattr(fetcher, "_get_json", get_json)

    result = fetcher.fetch_company_filings("0000320193")

    get_json.assert_called_once_with(
        "https://data.sec.gov/submissions/CIK0000320193.json"
    )
    assert result["accession_number"].tolist() == ["earnings"]


def _stub_fetcher(monkeypatch) -> tuple[sec_edgar.SecEdgarFetcher, MagicMock]:
    """Build a fetcher with a fixed CIK map and one fake 8-K per company.

    Returns:
        The fetcher and the ``fetch_company_filings`` mock for call assertions.
    """
    fetcher = _make_fetcher(MagicMock())
    monkeypatch.setattr(
        fetcher,
        "fetch_ticker_cik_map",
        MagicMock(return_value={"AAPL": "0000320193", "BRK-B": "0001067983"}),
    )
    company_filings = MagicMock(
        side_effect=lambda cik: sec_edgar._filter_8k_filings(
            _make_submissions(cik, [_make_filing(f"acc-{cik}", "8-K", "2.02")]),
            TARGET_ITEMS,
        )
    )
    monkeypatch.setattr(fetcher, "fetch_company_filings", company_filings)
    return fetcher, company_filings


def test_fetch_filings_maps_dotted_tickers_and_skips_unknown(monkeypatch):
    """Match BRK.B to SEC's BRK-B, skip unknown tickers, keep original tickers."""
    fetcher, _ = _stub_fetcher(monkeypatch)

    result = fetcher.fetch_filings(["AAPL", "BRK.B", "ZZZZ"])

    assert result["ticker"].tolist() == ["AAPL", "BRK.B"]
    assert result["cik"].tolist() == ["0000320193", "0001067983"]
    assert list(result.columns) == ["ticker", *sec_edgar.FILING_COLUMNS]


def test_fetch_filings_returns_empty_frame_when_no_ticker_matches(monkeypatch):
    """Return an empty frame with ticker and FILING_COLUMNS for unmatched tickers."""
    fetcher, company_filings = _stub_fetcher(monkeypatch)

    result = fetcher.fetch_filings(["ZZZZ"])

    assert result.empty
    assert list(result.columns) == ["ticker", *sec_edgar.FILING_COLUMNS]
    company_filings.assert_not_called()


def test_select_archive_pages_keeps_pages_reaching_start_date():
    """Keep archive pages ending on or after start_date; tolerate missing files."""
    submissions = {
        "filings": {
            "files": [
                {"name": "pre-backtest.json", "filingTo": "2014-06-30"},
                {"name": "overlapping.json", "filingTo": "2021-06-30"},
                {"name": "boundary.json", "filingTo": "2020-01-01"},
            ]
        }
    }

    assert sec_edgar._select_archive_pages(submissions, "2020-01-01") == [
        "overlapping.json",
        "boundary.json",
    ]
    assert sec_edgar._select_archive_pages({"filings": {}}, "2020-01-01") == []


def _stub_archive_fetcher(
    monkeypatch, archive_filing: dict[str, str]
) -> tuple[sec_edgar.SecEdgarFetcher, MagicMock]:
    """Build a fetcher whose SEC responses hold one recent 8-K and two archive pages.

    The ``2021`` page holds ``archive_filing``; the ``2012`` page ends before the
    backtest window and must never be requested.

    Returns:
        The fetcher and the ``_get_json`` mock for call assertions.
    """
    submissions = _make_submissions(
        "320193", [_make_filing("recent-earnings", "8-K", "2.02")]
    )
    submissions["filings"]["files"] = [
        {"name": "page-2021.json", "filingTo": "2021-06-30"},
        {"name": "page-2012.json", "filingTo": "2012-12-31"},
    ]
    pages = {
        "https://data.sec.gov/submissions/CIK0000320193.json": submissions,
        "https://data.sec.gov/submissions/page-2021.json": _make_submissions(
            "320193", [archive_filing]
        )["filings"]["recent"],
    }
    fetcher = _make_fetcher(MagicMock())
    get_json = MagicMock(side_effect=lambda url: pages[url])
    monkeypatch.setattr(fetcher, "_get_json", get_json)
    return fetcher, get_json


def test_fetch_company_filings_includes_overlapping_archive_pages(monkeypatch):
    """Fetch only archive pages reaching start_date and merge their 8-K filings."""
    fetcher, get_json = _stub_archive_fetcher(
        monkeypatch, _make_filing("archived-agreement", "8-K", "1.01")
    )

    result = fetcher.fetch_company_filings("0000320193", start_date="2020-01-01")

    assert result["accession_number"].tolist() == [
        "recent-earnings",
        "archived-agreement",
    ]
    assert get_json.call_count == 2


def test_fetch_company_filings_keeps_utc_dtype_with_empty_archive_page(monkeypatch):
    """Keep UTC acceptance timestamps when an archive page has no matching 8-K."""
    fetcher, _ = _stub_archive_fetcher(
        monkeypatch, _make_filing("archived-annual", "10-K", "")
    )

    result = fetcher.fetch_company_filings("0000320193", start_date="2020-01-01")

    assert result["accession_number"].tolist() == ["recent-earnings"]
    assert str(result["acceptance_datetime"].dt.tz) == "UTC"
