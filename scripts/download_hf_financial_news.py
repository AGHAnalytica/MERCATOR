"""Import historical Hugging Face news into the MERCATOR Parquet schema."""

import argparse
import json
import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from analytica_mercator.preprocessing.clean_data import (
    clean_html_content,
    generate_doc_hash,
    is_valid_article,
    normalize_plain_text,
)

logger = logging.getLogger(__name__)

DATASET = "idleengine/financial-news-multisource"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "data/historical/hf_multisource_news.parquet"
)
BATCH_SIZE = 2_000
TITLE_SEPARATOR = re.compile(r"\n[ \t]*\n")
HTML_TAG = re.compile(r"</?[a-zA-Z][\w:-]*(?:\s[^<>]*)?/?>")
SCHEMA = pa.schema(
    [
        ("doc_hash", pa.string()),
        ("source", pa.string()),
        ("url", pa.string()),
        ("date", pa.timestamp("us", tz="UTC")),
        ("title", pa.string()),
        ("content", pa.string()),
    ]
)


def normalize_record(record: dict[str, object]) -> dict[str, str | datetime] | None:
    """Map a raw news record to the output schema, or reject incomplete records."""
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

    source = publisher_name(metadata, body, domain)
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
        "source": source,
        "url": url,
        "date": published_at.astimezone(UTC),
        "title": title,
        "content": content,
    }


def publisher_name(metadata: dict[str, object], body: str, domain: str) -> str:
    """Prefer publisher credit and fall back to the outlet or URL domain."""
    authors = metadata.get("authors")
    if body.lstrip().startswith("(Bloomberg)") or (
        isinstance(authors, list) and "Bloomberg News" in authors
    ):
        return "bloomberg"
    for key in ("publication", "news_outlet", "source_domain"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            source = normalize_plain_text(value).lower().removeprefix("www.")
            return "yahoo finance" if source == "finance.yahoo.com" else source
    return domain.removeprefix("www.")


def write_articles(records: Iterable[dict[str, object]], output: Path) -> None:
    """Write unique articles in batches and publish the file after a complete import."""
    output.parent.mkdir(parents=True, exist_ok=True)
    batch: list[dict[str, str | datetime]] = []
    sources: Counter[str] = Counter()
    rejected = duplicates = 0

    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staging = Path(temp_dir)
        parquet_path = staging / output.name
        with (
            closing(sqlite3.connect(staging / "hashes.sqlite")) as seen,
            pq.ParquetWriter(parquet_path, SCHEMA) as writer,
        ):
            seen.execute("CREATE TABLE hashes (value BLOB PRIMARY KEY) WITHOUT ROWID")
            started_at = last_report = monotonic()
            for processed, record in enumerate(records):
                now = monotonic()
                if now - last_report >= 15:
                    logger.info(
                        "Processed %d rows (%.0f rows/s), "
                        "accepted %d, rejected %d, duplicates %d.",
                        processed,
                        processed / (now - started_at),
                        sources.total(),
                        rejected,
                        duplicates,
                    )
                    last_report = now

                article = normalize_record(record)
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
                if len(batch) == BATCH_SIZE:
                    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                    seen.commit()
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
        if not sources:
            raise ValueError(f"No valid articles found ({rejected} rejected).")
        parquet_path.replace(output)

    logger.info(
        "Wrote %d articles to %s (%d publishers, %d rejected, %d duplicates).",
        sources.total(),
        output,
        len(sources),
        rejected,
        duplicates,
    )
    logger.info("Top publishers: %s", sources.most_common(10))


def main() -> None:
    """Stream the requested split and write a sample or the full output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train", help="Hugging Face dataset split.")
    parser.add_argument("--limit", type=int, help="Maximum input rows to read.")
    parser.add_argument("--output", type=Path, help="Destination Parquet file.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    output = args.output or DEFAULT_OUTPUT
    if args.limit is not None and args.output is None:
        output = output.with_name("hf_multisource_news_sample.parquet")

    from datasets import load_dataset

    dataset = load_dataset(DATASET, split=args.split, streaming=True)
    records = dataset if args.limit is None else islice(dataset, args.limit)
    write_articles(records, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
