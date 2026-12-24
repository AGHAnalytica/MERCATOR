"""Import historical multi-source news from Hugging Face into MERCATOR's archive.

Streams records from ``idleengine/financial-news-multisource`` (or a custom split),
cleans HTML/plain text, canonicalizes publisher names against ``configs/sources.yaml``,
deduplicates via an on-disk SQLite hash index, and writes Hive-partitioned Parquet
under ``config.paths.historical.raw_news_dir("hf_multisource")`` matching the shared
historical news schema consumed by :func:`filter_historical_news`.
"""

import json
import logging
import re
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from analytica_mercator.config import config
from analytica_mercator.preprocessing.clean_data import (
    clean_html_content,
    generate_doc_hash,
    is_valid_article,
    normalize_plain_text,
)

logger = logging.getLogger(__name__)

PROVIDER = "hf_multisource"
DEFAULT_DATASET = "idleengine/financial-news-multisource"
DEFAULT_BATCH_SIZE = 2_000
NEWS_COLUMNS = ["doc_hash", "provider", "source", "url", "date", "title", "content"]

TITLE_SEPARATOR = re.compile(r"\n[ \t]*\n")
HTML_TAG = re.compile(r"</?[a-zA-Z][\w:-]*(?:\s[^<>]*)?/?>")

SCHEMA = pa.schema(
    [
        ("doc_hash", pa.string()),
        ("provider", pa.string()),
        ("source", pa.string()),
        ("url", pa.string()),
        ("date", pa.timestamp("us", tz="UTC")),
        ("title", pa.string()),
        ("content", pa.string()),
    ]
)


def _canonical_source_map() -> dict[str, str]:
    """Return lowercase-to-canonical publisher display names from ``config.sources``."""
    return {str(name).strip().lower(): str(name).strip() for name in config.sources}


def publisher_name(
    metadata: Mapping[str, Any],
    body: str,
    domain: str,
    *,
    canonical_sources: Mapping[str, str] | None = None,
) -> str:
    """Resolve publisher credit and canonicalize known outlets via ``config.sources``.

    Args:
        metadata: Parsed JSON metadata dictionary from ``extra_fields``.
        body: Raw article body text.
        domain: Lowercase hostname parsed from the article URL.
        canonical_sources: Optional lowercase-to-display-name mapping; defaults to
            ``config.sources``.

    Returns:
        Canonical publisher display name when listed in ``configs/sources.yaml``,
        otherwise a normalized lowercase outlet or bare domain.
    """
    canonical = (
        canonical_sources if canonical_sources is not None else _canonical_source_map()
    )
    authors = metadata.get("authors")
    if body.lstrip().startswith("(Bloomberg)") or (
        isinstance(authors, list) and "Bloomberg News" in authors
    ):
        raw_source = "bloomberg"
    else:
        raw_source = ""
        for key in ("publication", "news_outlet", "source_domain"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                candidate = normalize_plain_text(value).lower().removeprefix("www.")
                raw_source = (
                    "yahoo finance" if candidate == "finance.yahoo.com" else candidate
                )
                break
        if not raw_source:
            raw_source = domain.lower().removeprefix("www.")

    return canonical.get(raw_source, raw_source)


def normalize_record(
    record: Mapping[str, Any],
    *,
    canonical_sources: Mapping[str, str] | None = None,
    provider: str = PROVIDER,
) -> dict[str, str | datetime] | None:
    """Map one raw Hugging Face record to :data:`NEWS_COLUMNS`, or reject it.

    Args:
        record: Raw row with ``text``, ``date`` (timezone-aware ISO-8601), and JSON
            ``extra_fields`` containing ``url`` and optional ``title``/publisher keys.
        canonical_sources: Optional pre-built lowercase-to-canonical source map.
        provider: Provider identifier stored in the ``provider`` column.

    Returns:
        Normalized record dictionary matching :data:`SCHEMA`, or ``None`` if the
        record is malformed, lacks timezone info, or fails length validation.
    """
    raw_text = record.get("text")
    raw_date = record.get("date")
    raw_metadata = record.get("extra_fields")
    if not (
        isinstance(raw_text, str)
        and isinstance(raw_date, str)
        and isinstance(raw_metadata, str)
    ):
        return None

    try:
        metadata = json.loads(raw_metadata)
        published_at = datetime.fromisoformat(raw_date)
    except ValueError:
        return None
    if not isinstance(metadata, dict) or published_at.tzinfo is None:
        return None

    article = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    parts = TITLE_SEPARATOR.split(article, maxsplit=1)
    if len(parts) == 2:
        title, body = parts
    else:
        title = metadata.get("title")
        if not isinstance(title, str) or not title.strip():
            return None
        body = article.removeprefix(title.strip()).strip()

    url = metadata.get("url")
    if not isinstance(url, str):
        return None
    url = url.strip()
    try:
        parsed_url = urlsplit(url)
        domain = parsed_url.hostname
    except ValueError:
        return None
    if parsed_url.scheme not in {"http", "https"} or not domain:
        return None

    source = publisher_name(metadata, body, domain, canonical_sources=canonical_sources)
    title = normalize_plain_text(title)
    if HTML_TAG.search(body):
        content = clean_html_content(body)
    else:
        content = normalize_plain_text(body)
    doc_hash = generate_doc_hash(content)
    if not title or not doc_hash or not is_valid_article(content):
        return None

    return {
        "doc_hash": doc_hash,
        "provider": provider,
        "source": source,
        "url": url,
        "date": published_at.astimezone(UTC),
        "title": title,
        "content": content,
    }


def _seed_existing_hashes(seen: sqlite3.Connection, output_dir: Path) -> int:
    """Load existing ``doc_hash`` values from Parquet files under ``output_dir``."""
    if not output_dir.exists() or output_dir.is_file():
        return 0
    existing_count = 0
    for parquet_file in sorted(output_dir.rglob("*.parquet")):
        table = pq.read_table(parquet_file, columns=["doc_hash"])
        digests = [
            (bytes.fromhex(value),)
            for value in table.column("doc_hash").to_pylist()
            if isinstance(value, str) and len(value) == 64
        ]
        if digests:
            seen.executemany("INSERT OR IGNORE INTO hashes VALUES (?)", digests)
            existing_count += len(digests)
    seen.commit()
    return existing_count


def _flush_partitioned_batch(
    batch: list[dict[str, str | datetime]], output_dir: Path
) -> None:
    """Write ``batch`` into atomic ``year=YYYY/month=M/batch_*.parquet`` partitions."""
    by_partition: dict[tuple[int, int], list[dict[str, str | datetime]]] = {}
    for row in batch:
        published_at = row["date"]
        assert isinstance(published_at, datetime)
        key = (published_at.year, published_at.month)
        by_partition.setdefault(key, []).append(row)

    for (year, month), rows in by_partition.items():
        partition_dir = output_dir / f"year={year}" / f"month={month}"
        partition_dir.mkdir(parents=True, exist_ok=True)
        batch_name = f"batch_{uuid.uuid4().hex[:8]}"
        temporary_path = partition_dir / f".{batch_name}.tmp"
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        pq.write_table(table, temporary_path)
        temporary_path.replace(partition_dir / f"{batch_name}.parquet")


def write_partitioned_articles(
    records: Iterable[Mapping[str, Any]],
    output_path: Path | None = None,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    provider: str = PROVIDER,
    resume: bool = True,
) -> int:
    """Deduplicate and persist normalized Hugging Face articles as Parquet.

    When ``output_path`` ends with ``.parquet``, writes a single atomic Parquet file;
    otherwise writes Hive-partitioned ``year=YYYY/month=M/batch_*.parquet`` files
    under ``output_path`` (defaulting to
    ``config.paths.historical.raw_news_dir("hf_multisource")``).

    Args:
        records: Stream of raw Hugging Face dataset dictionaries.
        output_path: Target directory (default) or single ``.parquet`` file path.
        batch_size: Number of unique articles buffered per Parquet write batch.
        provider: Provider identifier stored in the ``provider`` column.
        resume: If ``True`` and writing to a directory, pre-load existing
            ``doc_hash`` values so repeated runs skip previously stored articles.

    Returns:
        Total number of newly written unique articles.

    Raises:
        ValueError: If ``batch_size < 1`` or no valid new articles are produced.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    destination = output_path or config.paths.historical.raw_news_dir(provider)
    single_file_mode = destination.suffix.lower() == ".parquet"
    staging_parent = destination.parent if single_file_mode else destination
    staging_parent.mkdir(parents=True, exist_ok=True)

    canonical_sources = _canonical_source_map()
    batch: list[dict[str, str | datetime]] = []
    sources: Counter[str] = Counter()
    rejected = duplicates = 0

    with TemporaryDirectory(dir=staging_parent) as temp_dir:
        staging = Path(temp_dir)
        parquet_staging = staging / destination.name
        writer: pq.ParquetWriter | None = (
            pq.ParquetWriter(parquet_staging, SCHEMA) if single_file_mode else None
        )
        try:
            with closing(sqlite3.connect(staging / "hashes.sqlite")) as seen:
                seen.execute(
                    "CREATE TABLE hashes (value BLOB PRIMARY KEY) WITHOUT ROWID"
                )
                if resume and not single_file_mode:
                    seeded = _seed_existing_hashes(seen, destination)
                    if seeded:
                        logger.info(
                            f"Loaded {seeded} existing doc_hash entries from "
                            f"{destination} for resumable deduplication."
                        )

                started_at = last_report = monotonic()
                for processed, record in enumerate(records):
                    now = monotonic()
                    if now - last_report >= 15:
                        elapsed = max(now - started_at, 1e-6)
                        logger.info(
                            "Processed %d rows (%.0f rows/s), "
                            "accepted %d, rejected %d, duplicates %d.",
                            processed,
                            processed / elapsed,
                            sources.total(),
                            rejected,
                            duplicates,
                        )
                        last_report = now

                    article = normalize_record(
                        record,
                        canonical_sources=canonical_sources,
                        provider=provider,
                    )
                    if article is None:
                        rejected += 1
                        continue

                    digest = bytes.fromhex(str(article["doc_hash"]))
                    inserted = seen.execute(
                        "INSERT OR IGNORE INTO hashes VALUES (?)", (digest,)
                    )
                    if not inserted.rowcount:
                        duplicates += 1
                        continue

                    sources[str(article["source"])] += 1
                    batch.append(article)
                    if len(batch) >= batch_size:
                        if writer is not None:
                            writer.write_table(
                                pa.Table.from_pylist(batch, schema=SCHEMA)
                            )
                        else:
                            _flush_partitioned_batch(batch, destination)
                        seen.commit()
                        batch.clear()

                if batch:
                    if writer is not None:
                        writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                    else:
                        _flush_partitioned_batch(batch, destination)
                    seen.commit()
                    batch.clear()
        finally:
            if writer is not None:
                writer.close()

        written = sources.total()
        if written == 0:
            raise ValueError(
                f"No valid new articles found "
                f"({rejected} rejected, {duplicates} duplicates)."
            )
        if single_file_mode:
            parquet_staging.replace(destination)

    logger.info(
        "Wrote %d articles to %s (%d publishers, %d rejected, %d duplicates).",
        written,
        destination,
        len(sources),
        rejected,
        duplicates,
    )
    logger.info("Top publishers: %s", sources.most_common(10))
    return written


def ingest_hf_financial_news(
    *,
    dataset_name: str = DEFAULT_DATASET,
    split: str = "train",
    limit: int | None = None,
    output_path: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    resume: bool = True,
) -> int:
    """Stream a Hugging Face financial news split and write it to the archive.

    Args:
        dataset_name: Hugging Face dataset repository identifier.
        split: Dataset split name (e.g. ``"train"``).
        limit: Optional maximum number of raw input rows to consume.
        output_path: Optional output directory or ``.parquet`` file path; defaults
            to ``config.paths.historical.raw_news_dir("hf_multisource")``.
        batch_size: Articles per Parquet flush batch.
        resume: Whether to deduplicate against existing Parquet files in directory
            mode.

    Returns:
        Number of newly persisted unique articles.

    Raises:
        ImportError: If the optional ``datasets`` package is not installed.
        ValueError: If ``limit`` is provided and is less than 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be positive, got {limit}.")

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "The optional 'datasets' package is required to download Hugging Face "
            "news archives. Install it via `uv pip install datasets` or "
            "`uv sync --extra backtest`."
        ) from error

    dataset = load_dataset(dataset_name, split=split, streaming=True)
    records = dataset if limit is None else islice(dataset, limit)
    return write_partitioned_articles(
        records,
        output_path=output_path,
        batch_size=batch_size,
        resume=resume,
    )
