"""CLI entry point to import Hugging Face multi-source financial news.

Usage:
    uv run python scripts/download_hf_financial_news.py --limit 5000
    uv run python scripts/download_hf_financial_news.py --split train

Writes Hive-partitioned Parquet under
``config.paths.historical.raw_news_dir("hf_multisource")`` by default so
``scripts/filter_historical_news.py`` picks it up automatically. Passing a path
ending in ``.parquet`` via ``--output`` writes a single Parquet file instead.
"""

import argparse
import logging
from pathlib import Path

from analytica_mercator.backtesting.data.hf_news import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASET,
    PROVIDER,
    ingest_hf_financial_news,
)
from analytica_mercator.config import config

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Hugging Face financial news importer.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed namespace with ``dataset``, ``split``, ``limit``, ``output``,
        ``batch_size``, and ``no_resume``.
    """
    parser = argparse.ArgumentParser(
        description="Import Hugging Face financial news into MERCATOR's archive."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Hugging Face dataset name (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Hugging Face dataset split (default: train).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of raw input rows to stream.",
    )
    parser.add_argument(
        "--output",
        "--output-dir",
        dest="output",
        type=Path,
        default=None,
        help=(
            "Destination directory (default: "
            f"{config.paths.historical.raw_news_dir(PROVIDER)}) or single "
            ".parquet file path."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Unique rows per Parquet write batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Skip pre-loading existing doc_hash values from the output directory.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    return args


def main(argv: list[str] | None = None) -> None:
    """Stream the requested Hugging Face split and persist it to Parquet."""
    args = parse_args(argv)
    ingest_hf_financial_news(
        dataset_name=args.dataset,
        split=args.split,
        limit=args.limit,
        output_path=args.output,
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    )
    main()
