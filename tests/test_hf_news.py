"""Offline unit tests for Hugging Face multi-source financial news ingestion."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from scripts.download_hf_financial_news import parse_args

from analytica_mercator.backtesting.data.clean_news import filter_historical_news
from analytica_mercator.backtesting.data.hf_news import (
    NEWS_COLUMNS,
    PROVIDER,
    normalize_record,
    publisher_name,
    write_partitioned_articles,
)

LONG_BODY = (
    "Apple ($AAPL) reported quarterly revenue growth beating Wall Street estimates "
    "as services margins expanded and Federal Reserve officials signaled steady "
    "interest rates heading into the next quarter. " * 2
)


def _raw_record(
    *,
    title: str = "Apple beats revenue estimates",
    body: str = LONG_BODY,
    date: str = "2024-05-15T14:30:00+00:00",
    url: str = "https://www.reuters.com/markets/apple-q2-2024",
    extra: dict | None = None,
    include_title_in_text: bool = True,
) -> dict[str, object]:
    """Build a synthetic Hugging Face raw row matching the dataset schema."""
    metadata: dict[str, object] = {"url": url}
    if extra:
        metadata.update(extra)
    text = f"{title}\n\n{body}" if include_title_in_text else body
    return {
        "text": text,
        "date": date,
        "extra_fields": json.dumps(metadata),
    }


def test_publisher_name_canonicalizes_known_sources() -> None:
    """Map known outlets to canonical ``configs/sources.yaml`` display names."""
    assert (
        publisher_name({}, "(Bloomberg) -- Markets rose sharply.", "example.com")
        == "Bloomberg"
    )
    assert (
        publisher_name(
            {"authors": ["Bloomberg News"]},
            "Stocks moved higher in morning trade.",
            "yahoo.com",
        )
        == "Bloomberg"
    )
    assert (
        publisher_name(
            {"source_domain": "finance.yahoo.com"},
            "Regular body text.",
            "finance.yahoo.com",
        )
        == "Yahoo Finance"
    )
    assert (
        publisher_name({"publication": "Reuters"}, "Body", "reuters.com") == "Reuters"
    )
    assert (
        publisher_name({}, "Body", "www.independentwire.example")
        == "independentwire.example"
    )


def test_normalize_record_maps_valid_plain_and_html_articles() -> None:
    """Normalize plain text, HTML bodies, and metadata-title fallbacks."""
    plain = normalize_record(_raw_record(extra={"publication": "reuters"}))
    assert plain is not None
    assert list(plain.keys()) == NEWS_COLUMNS
    assert plain["provider"] == PROVIDER
    assert plain["source"] == "Reuters"
    assert plain["date"] == datetime(2024, 5, 15, 14, 30, tzinfo=UTC)
    assert len(str(plain["doc_hash"])) == 64

    html_row = _raw_record(
        title="Fallback Title",
        body=f"<html><body><article><p>{LONG_BODY}</p></article></body></html>",
        extra={"title": "Fallback Title", "news_outlet": "CNBC"},
        include_title_in_text=False,
    )
    cleaned = normalize_record(html_row)
    assert cleaned is not None
    assert cleaned["title"] == "Fallback Title"
    assert cleaned["source"] == "CNBC"
    assert "<article>" not in str(cleaned["content"])


@pytest.mark.parametrize(
    "bad_record",
    [
        {"text": None, "date": "2024-05-15T14:30:00Z", "extra_fields": "{}"},
        _raw_record(date="2024-05-15T14:30:00"),  # naive timestamp
        _raw_record(date="not-a-date"),
        _raw_record(url="ftp://reuters.com/story"),
        _raw_record(body="Too short."),
        {
            "text": "Only body no separator",
            "date": "2024-05-15T14:30:00Z",
            "extra_fields": '{"url": "https://reuters.com/1"}',
        },
        {
            "text": "Title\n\n" + LONG_BODY,
            "date": "2024-05-15T14:30:00Z",
            "extra_fields": "not-json",
        },
    ],
)
def test_normalize_record_rejects_malformed_rows(bad_record: dict) -> None:
    """Reject rows missing timezone, valid HTTP URL, title, JSON, or min length."""
    assert normalize_record(bad_record) is None


def test_write_partitioned_articles_creates_hive_layout_and_resumes(
    tmp_path: Path,
) -> None:
    """Write Hive-partitioned Parquet, deduplicate in-run, and resume across runs."""
    raw_dir = tmp_path / "news" / "raw" / PROVIDER
    records = [
        _raw_record(
            title="May Apple earnings",
            body=LONG_BODY + " First unique report.",
            date="2024-05-15T14:30:00+00:00",
            extra={"publication": "Reuters"},
        ),
        # Exact content duplicate -> skipped
        _raw_record(
            title="May Apple earnings duplicate",
            body=LONG_BODY + " First unique report.",
            date="2024-05-15T15:00:00+00:00",
            url="https://www.cnbc.com/duplicate",
            extra={"publication": "CNBC"},
        ),
        _raw_record(
            title="June Fed rate decision",
            body=LONG_BODY + " Second unique report.",
            date="2024-06-12T18:00:00+00:00",
            url="https://www.bloomberg.com/news/fed-june",
            extra={"publication": "Bloomberg"},
        ),
    ]

    written = write_partitioned_articles(records, output_path=raw_dir, batch_size=1)
    assert written == 2

    may_files = list((raw_dir / "year=2024" / "month=5").glob("batch_*.parquet"))
    june_files = list((raw_dir / "year=2024" / "month=6").glob("batch_*.parquet"))
    assert len(may_files) == 1
    assert len(june_files) == 1

    # Re-running with the same records + 1 new record only writes the new one
    follow_up = [
        *records,
        _raw_record(
            title="July inflation cooling",
            body=LONG_BODY + " Third unique report.",
            date="2024-07-10T12:30:00+00:00",
            url="https://www.reuters.com/markets/cpi-july",
            extra={"publication": "Reuters"},
        ),
    ]
    written_second = write_partitioned_articles(
        follow_up, output_path=raw_dir, batch_size=2, resume=True
    )
    assert written_second == 1
    assert len(list((raw_dir / "year=2024" / "month=7").glob("batch_*.parquet"))) == 1


def test_write_partitioned_articles_single_file_and_filter_integration(
    tmp_path: Path,
) -> None:
    """Support single ``.parquet`` output and ``filter_historical_news`` intake."""
    single_out = tmp_path / "sample.parquet"
    written = write_partitioned_articles(
        [_raw_record(extra={"publication": "Reuters"})],
        output_path=single_out,
    )
    assert written == 1
    df = pd.read_parquet(single_out)
    assert list(df.columns) == NEWS_COLUMNS
    assert df.iloc[0]["provider"] == PROVIDER

    filtered_out = tmp_path / "news_filtered.parquet"
    filtered = filter_historical_news(
        input_dir=single_out,
        output_path=filtered_out,
        start_date="2024-01-01",
        end_date="2024-12-31",
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["provider"] == PROVIDER
    assert filtered.iloc[0]["source"] == "Reuters"


def test_write_partitioned_articles_raises_when_no_valid_rows(tmp_path: Path) -> None:
    """Raise ``ValueError`` when every input row is rejected or invalid batch_size."""
    with pytest.raises(ValueError, match="No valid new articles"):
        write_partitioned_articles(
            [_raw_record(body="Too short.")],
            output_path=tmp_path / "empty_out",
        )
    with pytest.raises(ValueError, match="batch_size"):
        write_partitioned_articles([], output_path=tmp_path / "out", batch_size=0)


def test_download_hf_cli_parse_args(tmp_path: Path) -> None:
    """Validate CLI options and positive integer constraints."""
    args = parse_args(
        ["--split", "validation", "--limit", "100", "--output", str(tmp_path)]
    )
    assert args.split == "validation"
    assert args.limit == 100
    assert args.output == tmp_path
    assert args.no_resume is False

    with pytest.raises(SystemExit):
        parse_args(["--limit", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--batch-size", "0"])
