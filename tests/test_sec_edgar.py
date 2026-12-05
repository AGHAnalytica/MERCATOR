"""Tests for the SEC EDGAR 8-K fetcher: parsing, HTTP retries, text, and storage."""

from unittest.mock import MagicMock

import pandas as pd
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
        side_effect=lambda cik, start_date=None: sec_edgar._filter_8k_filings(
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


def test_build_document_url_unpads_cik_and_strips_accession_dashes():
    """Format Archives URLs with an unpadded CIK and an undashed accession number."""
    url = sec_edgar._build_document_url(
        config.backtesting.sec_edgar.archives_url,
        "0000320193",
        "0000320193-24-000120",
        "aapl-20241031.htm",
    )

    assert url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000120/"
        "aapl-20241031.htm"
    )


def test_select_exhibit_99_documents_picks_press_release_html():
    """Keep Exhibit 99 HTML files; drop the primary document and other exhibits."""
    filing_index = {
        "directory": {
            "item": [
                {"name": "aapl-20241031.htm"},
                {"name": "aapl-20241031xex991.htm"},
                {"name": "ex99-2.html"},
                {"name": "ex101.htm"},
                {"name": "ex991.jpg"},
                {"name": "0000320193-24-000120-index.html"},
            ]
        }
    }

    assert sec_edgar._select_exhibit_99_documents(
        filing_index, "aapl-20241031.htm"
    ) == ["aapl-20241031xex991.htm", "ex99-2.html"]


def test_build_news_title_lists_only_known_target_items():
    """Name the ticker and known target items; omit exhibit-only item 9.01."""
    assert sec_edgar._build_news_title("AAPL", "2.02,9.01") == (
        "AAPL Form 8-K: Item 2.02 Results of Operations and Financial Condition"
    )


def test_to_news_records_maps_schema_and_drops_empty_content():
    """Map filings to the news schema with acceptance time as date; drop no-text."""
    accepted = pd.Timestamp("2024-10-31 16:30:42", tz="UTC")
    filings = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "cik": "0000320193",
                "accession_number": "acc-1",
                "items": "2.02",
                "acceptance_datetime": accepted,
                "filing_date": "2024-10-31",
                "primary_document": "d.htm",
                "url": "https://www.sec.gov/doc.htm",
                "content": "Apple reported record quarterly revenue.",
            },
            {
                "ticker": "AAPL",
                "cik": "0000320193",
                "accession_number": "acc-2",
                "items": "1.01",
                "acceptance_datetime": accepted,
                "filing_date": "2024-10-31",
                "primary_document": "e.htm",
                "url": "https://www.sec.gov/empty.htm",
                "content": "",
            },
        ]
    )

    news = sec_edgar._to_news_records(filings)

    assert list(news.columns) == sec_edgar.NEWS_COLUMNS
    assert news["url"].tolist() == ["https://www.sec.gov/doc.htm"]
    assert news.loc[0, "provider"] == "sec_edgar"
    assert news.loc[0, "source"] == "SEC EDGAR"
    assert news.loc[0, "date"] == accepted
    assert len(news.loc[0, "doc_hash"]) == 64


def test_fetch_filing_text_appends_exhibit_99_and_survives_missing_index(
    monkeypatch,
):
    """Join primary and Exhibit 99 text; keep the primary text without an index."""
    archive = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000120/"
    documents = {
        archive + "d.htm": "<html><body><p>Item 2.02 filed.</p></body></html>",
        archive + "ex991.htm": "<html><body><p>Revenue grew 6%.</p></body></html>",
    }
    fetcher = _make_fetcher(MagicMock())
    monkeypatch.setattr(fetcher, "_get", lambda url: MagicMock(text=documents[url]))
    monkeypatch.setattr(
        fetcher,
        "_get_json",
        lambda url: {"directory": {"item": [{"name": "d.htm"}, {"name": "ex991.htm"}]}},
    )

    text = fetcher.fetch_filing_text("0000320193", "0000320193-24-000120", "d.htm")

    assert "Item 2.02 filed." in text
    assert text.index("Item 2.02") < text.index("Revenue grew 6%.")

    def missing_index(url: str) -> dict:
        """Raise a 404 for the filing index."""
        raise requests.HTTPError("404")

    monkeypatch.setattr(fetcher, "_get_json", missing_index)

    text = fetcher.fetch_filing_text("0000320193", "0000320193-24-000120", "d.htm")

    assert "Item 2.02 filed." in text
    assert "Revenue" not in text


def _stub_run_fetcher(monkeypatch) -> sec_edgar.SecEdgarFetcher:
    """Build a fetcher with three AAPL filings (one outside 2024) and fake text.

    Returns:
        Fetcher whose ``fetch_filings`` and ``fetch_filing_text`` are stubbed.
    """
    filings = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "cik": "0000320193",
                "accession_number": accession,
                "items": "2.02",
                "acceptance_datetime": pd.Timestamp(accepted, tz="UTC"),
                "filing_date": accepted[:10],
                "primary_document": f"{accession}.htm",
            }
            for accession, accepted in [
                ("0000320193-23-000001", "2023-12-31 23:00:00"),
                ("0000320193-24-000001", "2024-02-01 21:00:00"),
                ("0000320193-24-000002", "2024-12-31 22:30:00"),
            ]
        ]
    )
    fetcher = _make_fetcher(MagicMock())
    monkeypatch.setattr(
        fetcher, "fetch_filings", lambda tickers, start_date=None: filings.copy()
    )
    monkeypatch.setattr(
        fetcher,
        "fetch_filing_text",
        lambda cik, accession, document: f"Quarterly results for {accession}.",
    )
    return fetcher


def test_run_writes_window_filings_and_resumes_without_duplicates(
    monkeypatch, tmp_path
):
    """Write only in-window filings as partitioned news; a rerun adds nothing."""
    fetcher = _stub_run_fetcher(monkeypatch)

    written = fetcher.run(
        ["AAPL"], start_date="2024-01-01", end_date="2024-12-31", output_dir=tmp_path
    )

    stored = pd.read_parquet(tmp_path)
    assert written == 2
    assert sorted(stored["title"].unique()) == [
        "AAPL Form 8-K: Item 2.02 Results of Operations and Financial Condition"
    ]
    assert stored["provider"].unique().tolist() == ["sec_edgar"]
    assert (tmp_path / "year=2024" / "month=2").exists()
    assert (tmp_path / "year=2024" / "month=12").exists()

    rerun = fetcher.run(
        ["AAPL"], start_date="2024-01-01", end_date="2024-12-31", output_dir=tmp_path
    )

    assert rerun == 0
    assert len(pd.read_parquet(tmp_path)) == 2


def test_run_skips_filings_whose_documents_fail(monkeypatch, tmp_path):
    """Log and skip a filing whose text download fails; write the others."""
    fetcher = _stub_run_fetcher(monkeypatch)

    def flaky_text(cik: str, accession: str, document: str) -> str:
        """Fail for one accession number, succeed for the rest."""
        if accession == "0000320193-24-000001":
            raise RuntimeError("SEC request failed")
        return f"Quarterly results for {accession}."

    monkeypatch.setattr(fetcher, "fetch_filing_text", flaky_text)

    written = fetcher.run(
        ["AAPL"], start_date="2024-01-01", end_date="2024-12-31", output_dir=tmp_path
    )

    assert written == 1


def test_html_to_text_strips_xbrl_header_and_sgml_wrapper():
    """Drop hidden inline XBRL and SGML exhibit headers; decode HTML entities."""
    inline_xbrl = (
        "<?xml version='1.0' encoding='ASCII'?>\n<html><body>"
        '<div style="display:none"><ix:header><ix:hidden>us-gaap:CommonStockMember'
        "</ix:hidden></ix:header></div>"
        "<p>Item 2.02 Results of Operations and Financial Condition.</p>"
        "</body></html>"
    )
    sgml_exhibit = (
        "<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<TEXT>\n<html><body>"
        "<p>Revenue&#160;of $94.9&#160;billion, up 6&#160;percent.</p>"
        "</body></html>"
    )

    primary_text = sec_edgar._html_to_text(inline_xbrl)
    exhibit_text = sec_edgar._html_to_text(sgml_exhibit)

    assert "us-gaap" not in primary_text
    assert "Item 2.02" in primary_text
    assert "EX-99.1" not in exhibit_text
    assert "&#160;" not in exhibit_text
    assert "$94.9" in exhibit_text
