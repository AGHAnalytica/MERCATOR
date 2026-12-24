"""
Tests for clean_data preprocessing utilities.
"""

from datetime import UTC, datetime

import pandas as pd
import pytest

from analytica_mercator.preprocessing.clean_data import (
    clean_html_content,
    generate_doc_hash,
    is_valid_article,
    normalize_date_to_utc,
    normalize_source_column,
    strip_html_fragments,
)


def test_generate_doc_hash():
    # 1. Empty or None input produces empty string
    assert generate_doc_hash("") == ""
    assert generate_doc_hash(None) == ""

    # 2. Non-empty produces 64-char SHA-256 hex string
    h1 = generate_doc_hash("Breaking news: Oil prices surge on global markets.")
    assert len(h1) == 64
    assert isinstance(h1, str)
    assert all(c in "0123456789abcdef" for c in h1)

    # 3. Deterministic
    h2 = generate_doc_hash("Breaking news: Oil prices surge on global markets.")
    assert h1 == h2

    # 4. Invariant to punctuation, whitespace, and capitalization
    h3 = generate_doc_hash("breaking   NEWS: oil prices surge, on global markets! ")
    assert h1 == h3


def test_clean_html_content():
    # 1. Empty or non-string input
    assert clean_html_content("") == ""
    assert clean_html_content(None) == ""

    # 2. Real HTML content extraction
    raw_html = (
        "<html><body>"
        "<h1>Market Update</h1>"
        "<p>Federal Reserve signals potential rate cut following inflation report.</p>"
        "<div><p>Markets rallied broadly following the announcement.</p></div>"
        "</body></html>"
    )
    cleaned = clean_html_content(raw_html)
    assert "Federal Reserve signals" in cleaned
    assert "<p>" not in cleaned
    assert "<html>" not in cleaned


def test_is_valid_article():
    # Short or empty
    assert not is_valid_article("")
    assert not is_valid_article(None)
    assert not is_valid_article("Too short article.")

    # 200+ characters
    long_text = "A" * 200
    assert is_valid_article(long_text)
    assert not is_valid_article("A" * 199)


def test_normalize_date_to_utc():
    # 1. Empty
    assert normalize_date_to_utc("") is None
    assert normalize_date_to_utc(None) is None
    assert normalize_date_to_utc("not-a-real-date-xyz") is None

    # 2. ISO UTC
    d1 = normalize_date_to_utc("2026-06-04T12:00:00Z")
    assert d1 == datetime(2026, 6, 4, 12, 0, 0, tzinfo=UTC)

    # 3. Timezone conversion (+02:00 -> UTC)
    d2 = normalize_date_to_utc("2026-06-04 14:00:00+02:00")
    assert d2 == datetime(2026, 6, 4, 12, 0, 0, tzinfo=UTC)


def test_strip_html_fragments():
    assert strip_html_fragments("") == ""
    assert strip_html_fragments(None) == ""
    snippet = '<p>Shares of <a href="/stock/AAPL#">Apple</a> jumped 5%.</p>'
    assert strip_html_fragments(snippet) == "Shares of Apple jumped 5%."


@pytest.mark.parametrize(
    "text",
    [
        "Margin was < 40% and guidance withdrawn, revenue > $35 billion",
        "Leverage <3.0x while coverage stayed >5.0x",
        "Units priced <$10 or >$20 were excluded",
        "Losses of <(5)% and gains of >2%",
    ],
)
def test_strip_html_fragments_keeps_plain_text_comparisons(text):
    """Keep text between comparison signs that do not open a tag."""
    assert strip_html_fragments(text) == text


@pytest.mark.parametrize(
    "markup",
    [
        "<b>",
        "</b>",
        "<br/>",
        '<a href="/stock/AAPL#">',
        "<!-- comment -->",
        "<!DOCTYPE html>",
        '<?xml version="1.0"?>',
        '<ix:nonFraction name="us-gaap:Revenues" scale="6">',
        "</ix:nonFraction>",
        '<div\n  class="body"\n  id="main"\n>',
    ],
)
def test_strip_html_fragments_removes_markup(markup):
    """Replace every supported markup form with a single space."""
    assert strip_html_fragments(f"before{markup}after") == "before after"


def test_strip_html_fragments_mixes_markup_and_comparisons():
    """Strip tags without consuming a neighbouring comparison sign."""
    snippet = "<p>Margin was < 40% and <b>revenue</b> > $35 billion</p>"
    assert strip_html_fragments(snippet) == "Margin was < 40% and revenue > $35 billion"


def test_normalize_source_column():
    df = pd.DataFrame(
        [
            {"source": "BBC", "title": "News"},
            {"source": "uk.reuters.com", "title": "UK Wire"},
            {"source": "nasdaq.com", "title": "Nasdaq Piece"},
            {"source": "money.cnn.com", "title": "CNN Piece"},
            {"source": "the new york times", "title": "NYT Piece"},
        ]
    )
    normalized = normalize_source_column(df)
    assert "source_name" in normalized.columns
    assert list(normalized["source_name"]) == [
        "BBC",
        "Reuters",
        "Nasdaq",
        "CNN",
        "New York Times",
    ]


def test_strip_html_fragments_decodes_entities():
    """Decode HTML character references after stripping markup."""
    snippet = "<p>Apple Inc.&#8217;s Q4 &amp; Q1 guidance beat expectations.</p>"
    assert strip_html_fragments(snippet) == (
        "Apple Inc.\u2019s Q4 & Q1 guidance beat expectations."
    )
