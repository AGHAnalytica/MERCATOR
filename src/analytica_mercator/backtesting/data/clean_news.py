"""Historical news cleaning, spam filtering, and deduplication pipeline."""

import glob
import logging
import os
import re
import uuid
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analytica_mercator.config import config
from analytica_mercator.preprocessing.clean_data import (
    clean_html_content,
    generate_doc_hash,
    is_valid_article,
    normalize_date_to_utc,
    normalize_source_column,
    strip_html_fragments,
)

logger = logging.getLogger(__name__)

# Providers whose records are inherently company-scoped (e.g. SEC filings), so
# relevance does not depend on an explicit ticker mention in the text.
COMPANY_SCOPED_PROVIDERS = frozenset({"sec_edgar"})

SPAM_PATTERNS = [
    re.compile(
        r"^\d+\s+(stocks|biggest movers|gainers|losers|price target changes|"
        r"movers|penny stocks)",
        re.I,
    ),
    re.compile(r"earnings scheduled for", re.I),
    re.compile(r"economic data scheduled for", re.I),
    re.compile(r"stocks moving in.*pre-market", re.I),
    re.compile(r"stocks moving in.*after-hours", re.I),
    re.compile(r"jim cramer", re.I),
    re.compile(r"top \d+ price prediction", re.I),
    re.compile(r"options alert", re.I),
    re.compile(r"a peek into the markets", re.I),
    re.compile(r"mid-day market update", re.I),
    re.compile(r"recap:", re.I),
    re.compile(r"wrap-up:", re.I),
    re.compile(r"daily biotech pulse", re.I),
    re.compile(r"cryptocurrency market update", re.I),
    re.compile(r"unusual options activity", re.I),
    re.compile(r"premarket movers", re.I),
]

MACRO_PATTERNS = [
    re.compile(
        r"\b(federal reserve|fed\b|jerome powell|interest rate[s]?|rate cut[s]?|"
        r"rate hike[s]?|inflation|cpi\b|ppi\b|pce\b|nonfarm payroll|"
        r"unemployment rate|recession|crude oil|opec|tariff[s]?|gdp\b|"
        r"yield curve|treasury yield[s]?|debt ceiling|trade war)\b",
        re.I,
    )
]

TAG_PATTERN = re.compile(r'href="/stock/([A-Za-z0-9\.\-]+)#', re.I)
BENZINGA_QUOTE_PATTERN = re.compile(
    r'href="https?://(?:www\.)?benzinga\.com/quote/([A-Za-z0-9\.\-]+)"',
    re.I,
)
CASHTAG_PATTERN = re.compile(r"\$([A-Z]{1,5})\b")
EXCHANGE_PATTERN = re.compile(
    r"\b(NYSE|NASDAQ|AMEX|CBOE|ARCA):\s*([A-Z]{1,5}(?:\.[A-Z])?)\b"
)
_TITLE_DEDUP_RE = re.compile(r"\W+")


def is_spam_title(title: str | None) -> bool:
    """Detect whether an article title matches automated spam or scanner digests."""
    if not title or not isinstance(title, str):
        return True
    return any(pattern.search(title) for pattern in SPAM_PATTERNS)


def is_macro_event(title: str, content: str) -> bool:
    """Detect if title or lead content mentions key macroeconomic indicators."""
    lead_chars = int(config.backtesting.filtering.macro_lead_chars)
    text = f"{title} {content[:lead_chars]}"
    return any(pattern.search(text) for pattern in MACRO_PATTERNS)


def extract_explicit_tickers(text: str) -> set[str]:
    """Extract explicit ticker mentions from HTML links, cashtags, or exchanges."""
    if not text or not isinstance(text, str):
        return set()
    stock_links = {match.upper() for match in TAG_PATTERN.findall(text)}
    quote_links = {match.upper() for match in BENZINGA_QUOTE_PATTERN.findall(text)}
    cashtags = {match.upper() for match in CASHTAG_PATTERN.findall(text)}
    exchanges = {match[1].upper() for match in EXCHANGE_PATTERN.findall(text)}
    return stock_links | quote_links | cashtags | exchanges


def _normalized_title_key(title: object) -> str:
    """Return lowercase alphanumeric key used for same-publisher same-day dedup."""
    if not isinstance(title, str) or not title:
        return ""
    return _TITLE_DEDUP_RE.sub("", title.lower())


def load_universe_tickers(
    instruments_path: Path | None = None,
    group: str = "large",
) -> set[str]:
    """Load universe tickers from ``config.instruments``, CSV, and Xfinlink S&P 500."""
    tickers: set[str] = set()

    sp_file = str(config.backtesting.filtering.sp500_constituents_file)
    sp_path = config.paths.historical.xfinlink / sp_file
    if sp_path.exists():
        try:
            sp_df = pd.read_parquet(sp_path)
            tickers.update(sp_df["ticker"].dropna().str.upper().tolist())
        except Exception as e:
            logger.warning(f"Could not load S&P 500 constituents: {e}")

    if instruments_path and instruments_path.exists():
        try:
            inst_df = pd.read_csv(instruments_path)
            if "ticker" in inst_df.columns:
                tickers.update(inst_df["ticker"].dropna().str.upper().tolist())
        except Exception as e:
            logger.warning(f"Could not load instruments from {instruments_path}: {e}")
    else:
        tickers.update(config.instruments.get_tickers(group=group))
        tickers.update(config.instruments.get_tickers(group="macro_etf"))

    if not tickers:
        tickers = set(config.instruments.get_tickers(group="macro_etf"))

    return tickers


def _infer_provider_from_path(file_path: Path, root_dir: Path) -> str:
    """Infer provider identifier from a file path nested under ``news/raw/<provider>``.

    Args:
        file_path: Parquet file path being read.
        root_dir: Root directory passed to :func:`filter_historical_news`.

    Returns:
        Lowercase provider name if resolvable from directory hierarchy, else
        ``"unknown"``.
    """
    try:
        rel_parts = file_path.resolve().relative_to(root_dir.resolve()).parts
    except ValueError:
        rel_parts = ()

    if rel_parts and not rel_parts[0].startswith("year=") and len(rel_parts) > 1:
        return rel_parts[0].lower()

    if root_dir.parent.name == "raw" and root_dir.name:
        return root_dir.name.lower()
    return "unknown"


_YEAR_PARTITION_RE = re.compile(r"^year=(\d{4})$")


def _extract_partition_year(file_path: Path) -> int | None:
    """Return integer year from a Hive ``year=YYYY`` path component, if present."""
    for part in file_path.parts:
        match = _YEAR_PARTITION_RE.match(part)
        if match:
            return int(match.group(1))
    return None


def filter_historical_news(
    input_dir: Path | None = None,
    output_path: Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    min_length: int | None = None,
    instruments_path: Path | None = None,
    provider: str | None = None,
) -> pd.DataFrame:
    """Filter multi-source historical news Parquet files and save a unified corpus.

    Streams Parquet files one by one with Hive ``year=YYYY`` partition pruning and
    cross-provider SHA-256 deduplication so multi-million-row raw archives filter
    within bounded memory.

    Args:
        input_dir: Directory containing partitioned Parquet files (or single file).
        output_path: Target output Parquet file path.
        start_date: Inclusive earliest date string (``YYYY-MM-DD``).
        end_date: Inclusive latest date string (``YYYY-MM-DD``).
        min_length: Minimum clean content length threshold.
        instruments_path: Optional path to instruments CSV.
        provider: Optional provider subdirectory name (e.g. ``"alpaca"``, ``"ibkr"``)
            used when ``input_dir`` is ``None``.

    Returns:
        Filtered DataFrame of high-signal articles with ``provider`` column.
    """
    if input_dir is None:
        input_dir = (
            config.paths.historical.raw_news_dir(provider)
            if provider
            else config.paths.historical.news_raw_dir
        )
    output_path = output_path or config.paths.historical.news_filtered
    min_len = (
        int(min_length)
        if min_length is not None
        else int(config.backtesting.filtering.min_article_length)
    )

    if input_dir.is_file():
        parquet_files = [str(input_dir)]
    else:
        parquet_files = sorted(glob.glob(f"{input_dir}/**/*.parquet", recursive=True))

    if not parquet_files:
        logger.error(f"No parquet files found in {input_dir}")
        return pd.DataFrame()

    start_dt = pd.to_datetime(start_date, utc=True) if start_date else None
    end_dt: pd.Timestamp | None = None
    end_exclusive = False
    if end_date:
        parsed_end = pd.to_datetime(end_date, utc=True)
        if "T" not in end_date and ":" not in end_date:
            end_dt = parsed_end + pd.Timedelta(days=1)
            end_exclusive = True
        else:
            end_dt = parsed_end

    # Prune Hive year=YYYY partitions outside the requested date range before I/O
    if start_dt is not None or end_dt is not None:
        min_year = start_dt.year if start_dt is not None else None
        max_year = (
            (end_dt - pd.Timedelta(microseconds=1)).year
            if end_dt is not None and end_exclusive
            else (end_dt.year if end_dt is not None else None)
        )
        selected_files: list[str] = []
        pruned_files = 0
        for file_path in parquet_files:
            part_year = _extract_partition_year(Path(file_path))
            if part_year is not None and (
                (min_year is not None and part_year < min_year)
                or (max_year is not None and part_year > max_year)
            ):
                pruned_files += 1
                continue
            selected_files.append(file_path)
        if pruned_files:
            logger.info(
                f"Pruned {pruned_files:,} Hive partition file(s) outside "
                f"[{start_date or '*'} .. {end_date or '*'}]; "
                f"{len(selected_files):,} remaining."
            )
        parquet_files = selected_files

    if not parquet_files:
        logger.warning(f"No parquet files match timeframe in {input_dir}")
        return pd.DataFrame()

    logger.info(f"Streaming {len(parquet_files):,} parquet file(s) from {input_dir}")
    target_tickers = load_universe_tickers(instruments_path)
    logger.info(f"Loaded {len(target_tickers)} universe tickers for matching.")

    seen_hashes: set[str] = set()
    seen_publisher_headlines: set[tuple[str, str, str]] = set()
    kept_frames: list[pd.DataFrame] = []
    initial_count = 0
    after_date_count = 0
    spam_dropped = 0
    short_dropped = 0
    irrelevant_dropped = 0
    duplicates_dropped = 0
    headline_duplicates_dropped = 0

    for idx, file_path in enumerate(parquet_files, start=1):
        tbl = pq.read_table(file_path)
        if tbl.num_rows == 0:
            continue
        if "provider" not in tbl.column_names:
            inferred = provider or _infer_provider_from_path(Path(file_path), input_dir)
            tbl = tbl.append_column(
                "provider", pa.array([inferred] * tbl.num_rows, type=pa.string())
            )

        chunk = tbl.to_pandas()
        initial_count += len(chunk)

        # Stage 1: Date filtering
        chunk["date"] = pd.to_datetime(chunk["date"], utc=True, errors="coerce")
        if start_dt is not None:
            chunk = chunk[chunk["date"] >= start_dt]
        if end_dt is not None:
            if end_exclusive:
                chunk = chunk[chunk["date"] < end_dt]
            else:
                chunk = chunk[chunk["date"] <= end_dt]
        after_date_count += len(chunk)
        if chunk.empty:
            continue

        # Stage 2: Spam & Automated Scanner Filter
        mask_spam = chunk["title"].apply(is_spam_title)
        spam_dropped += int(mask_spam.sum())
        chunk = chunk[~mask_spam]
        if chunk.empty:
            continue

        # Stage 3: Clean HTML and Length check
        content_clean = chunk["content"].astype(str).apply(strip_html_fragments)
        mask_short = content_clean.str.len() < min_len
        short_dropped += int(mask_short.sum())
        keep_len = ~mask_short
        chunk = chunk[keep_len]
        content_clean = content_clean[keep_len]
        if chunk.empty:
            continue

        # Stage 4: Universe & Macro Event Relevance
        # Match against raw HTML (href="/stock/..." / quote links), stripped plain
        # text (where tags like ``NASDAQ: <a ...>AAPL</a>`` collapse to
        # ``NASDAQ: AAPL``), and the title.
        has_target = pd.Series(
            [
                bool(
                    (
                        extract_explicit_tickers(raw_body)
                        | extract_explicit_tickers(clean_body)
                        | extract_explicit_tickers(title)
                    )
                    & target_tickers
                )
                for raw_body, clean_body, title in zip(
                    chunk["content"], content_clean, chunk["title"], strict=False
                )
            ],
            index=chunk.index,
            dtype=bool,
        )
        is_macro = pd.Series(
            [
                is_macro_event(title, content)
                for title, content in zip(chunk["title"], content_clean, strict=False)
            ],
            index=chunk.index,
            dtype=bool,
        )
        is_company_scoped = chunk["provider"].isin(COMPANY_SCOPED_PROVIDERS)
        mask_relevant = has_target | is_macro | is_company_scoped
        irrelevant_dropped += int((~mask_relevant).sum())
        chunk = chunk[mask_relevant].copy()
        content_clean = content_clean[mask_relevant]
        if chunk.empty:
            continue

        # Stage 5: Canonical Source, Hash & Same-Publisher Same-Day Deduplication
        normalized = normalize_source_column(chunk)
        chunk = normalized.rename(columns={"source_name": "source"})
        hashes = content_clean.apply(generate_doc_hash)
        day_strings = chunk["date"].dt.strftime("%Y-%m-%d")

        unique_mask: list[bool] = []
        for doc_hash, src, title, day_str in zip(
            hashes, chunk["source"], chunk["title"], day_strings, strict=False
        ):
            if doc_hash in seen_hashes:
                unique_mask.append(False)
                duplicates_dropped += 1
                continue
            title_key = _normalized_title_key(title)
            headline_key = (str(src).lower(), title_key, str(day_str))
            if title_key and headline_key in seen_publisher_headlines:
                unique_mask.append(False)
                headline_duplicates_dropped += 1
                continue
            seen_hashes.add(doc_hash)
            if title_key:
                seen_publisher_headlines.add(headline_key)
            unique_mask.append(True)

        chunk["doc_hash"] = hashes
        chunk["content"] = content_clean
        chunk = chunk[unique_mask]
        if not chunk.empty:
            kept_frames.append(chunk)

        if idx % 200 == 0 or idx == len(parquet_files):
            kept_so_far = sum(len(f) for f in kept_frames)
            logger.info(
                f"Filtered {idx:,}/{len(parquet_files):,} file(s): "
                f"raw={initial_count:,}, kept={kept_so_far:,}, "
                f"dups={duplicates_dropped:,}, "
                f"headline_dups={headline_duplicates_dropped:,}"
            )

    logger.info(
        f"Articles in timeframe: {after_date_count:,} "
        f"({initial_count - after_date_count:,} dropped)"
    )
    logger.info(f"Spam digests dropped: {spam_dropped:,}")
    logger.info(f"Short articles (<{min_len} chars) dropped: {short_dropped:,}")
    logger.info(f"Irrelevant non-target articles dropped: {irrelevant_dropped:,}")
    logger.info(f"Duplicate articles dropped (exact hash): {duplicates_dropped:,}")
    logger.info(
        "Duplicate articles dropped (same-publisher same-day headline): "
        f"{headline_duplicates_dropped:,}"
    )

    df = (
        pd.concat(kept_frames, ignore_index=True)
        if kept_frames
        else pd.DataFrame(
            columns=[
                "doc_hash",
                "provider",
                "source",
                "url",
                "date",
                "title",
                "content",
            ]
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        df.to_parquet(tmp_path, index=False, engine="pyarrow")
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    final_count = len(df)
    reduction = (1 - final_count / initial_count) * 100 if initial_count else 0.0
    logger.info(
        f"FILTERING COMPLETE! Final high-signal dataset: {final_count:,} articles "
        f"({reduction:.1f}% reduction). Saved to: {output_path}"
    )
    return df


filter_dataset = filter_historical_news


def _parse_dates_vectorized(date_series: pd.Series) -> pd.Series:
    """Parse timestamps via vectorized ``pd.to_datetime`` with ``dateparser``
    fallback.
    """
    parsed = pd.to_datetime(date_series, utc=True, errors="coerce")
    missing_mask = parsed.isna()
    if missing_mask.any():
        fallback = date_series[missing_mask].astype(str).apply(normalize_date_to_utc)
        parsed.loc[missing_mask] = pd.to_datetime(fallback, utc=True, errors="coerce")
    return parsed


def clean_historical_news(
    input_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> None:
    """Clean, validate, and hash raw historical news Parquet data.

    Args:
        input_path: Raw Parquet file or partitioned directory path. Defaults to
            ``config.paths.historical.news_raw_dir`` if it contains Parquet files,
            else ``config.paths.historical.news_parquet``.
        output_path: Output Parquet file path. Defaults to
            ``config.paths.historical.news_clean``.
    """
    if input_path is None:
        partitioned = config.paths.historical.news_raw_dir
        if partitioned.exists() and any(partitioned.rglob("*.parquet")):
            input_path = partitioned
        else:
            input_path = config.paths.historical.news_parquet

    if output_path is None:
        output_path = config.paths.historical.news_clean

    input_path = Path(input_path)
    output_path = Path(output_path)

    logger.info(f"Loading raw parquet data from {input_path}")
    if not input_path.exists():
        logger.error(f"Input path does not exist: {input_path}")
        return

    df = pd.read_parquet(input_path)
    initial_count = len(df)
    logger.info(f"Number of articles loaded before cleaning: {initial_count}")

    logger.info("Cleaning in progress...")
    df["content"] = df["content"].astype(str).apply(clean_html_content)
    df = df[df["content"].apply(is_valid_article)].copy()

    df["date"] = _parse_dates_vectorized(df["date"])
    df["doc_hash"] = df["content"].apply(generate_doc_hash)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    final_count = len(df)
    logger.info(f"Success! Clean dataset saved to: {output_path}")
    logger.info(
        f"Number of articles after cleaning: {final_count} "
        f"({initial_count - final_count} removed)"
    )


process_historical_data = clean_historical_news


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    )
    clean_historical_news()
