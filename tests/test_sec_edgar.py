"""Tests for SEC EDGAR 8-K fetcher helpers (User-Agent, ticker map, 8-K filter)."""

import pytest

from analytica_mercator.backtesting.data import sec_edgar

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
