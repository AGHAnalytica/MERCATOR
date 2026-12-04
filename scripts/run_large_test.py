"""
Ad-hoc end-to-end test on an article corpus (CSV or Parquet).

Runs the full pipeline (topics -> upper path -> lower path -> signals) and writes
outputs to ``data/outputs/ad_hoc/*_large.csv``. Prints macro trends, instrument
trends, and the final signal table with rationales so the two-path fusion can be
inspected end to end.

Usage:
    uv run python scripts/run_large_test.py --articles path/to/articles.parquet
"""

import argparse
import logging
import pathlib

import pandas as pd
from dotenv import load_dotenv

from analytica_mercator.config import config
from analytica_mercator.lower_path import LowerPathAnalyzer
from analytica_mercator.preprocessing import TopicExtractor
from analytica_mercator.preprocessing.feature_ingestor import DEFAULT_SOURCE_WEIGHT
from analytica_mercator.signal import SignalGenerator
from analytica_mercator.upper_path import UpperPathAnalyzer

logger = logging.getLogger(__name__)


def _load_articles(articles_path: pathlib.Path) -> pd.DataFrame:
    """Load articles from either Parquet or CSV and normalize ``source_name``."""
    if articles_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(articles_path)
    else:
        df = pd.read_csv(articles_path)
    if "source_name" not in df.columns and "source" in df.columns:
        df = df.rename(columns={"source": "source_name"})
    return df


def _enrich_topics_for_upper_path(
    topics_df: pd.DataFrame, articles_df: pd.DataFrame
) -> pd.DataFrame:
    """Attach source_name and case-insensitive source_weight to extracted topics."""
    arts = articles_df[["doc_hash", "source_name"]].drop_duplicates(subset=["doc_hash"])

    enriched = topics_df.merge(arts, on="doc_hash", how="left")
    lower_weights = {
        str(k).strip().lower(): float(v) for k, v in config.sources.items()
    }
    normalized_sources = (
        enriched["source_name"].fillna("").astype(str).str.strip().str.lower()
    )
    enriched["source_weight"] = normalized_sources.map(lower_weights).fillna(
        DEFAULT_SOURCE_WEIGHT
    )
    enriched["date"] = pd.to_datetime(enriched["date"], utc=True)
    return enriched


load_dotenv(override=True)


# Treat the sample batch as freshly scraped: shift timestamps so the newest article
# is ~now, preserving relative spacing. Without this the static 2026-06-01 timestamps
# get heavily time-decayed by the DCIM and single-article signals vanish.
REFRESH_DATES = True


def _refresh_dates(topics: pd.DataFrame) -> pd.DataFrame:
    """Shift topic timestamps so the newest is ~now, keeping their relative spacing."""
    topics = topics.copy()
    parsed = pd.to_datetime(topics["date"], utc=True)
    offset = pd.Timestamp.now(tz="UTC") - parsed.max()
    topics["date"] = (parsed + offset).astype(str)
    return topics


def main() -> None:
    """Execute end-to-end pipeline over a sample article corpus."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run ad-hoc end-to-end dual-path test on an article dataset."
    )
    parser.add_argument(
        "--articles",
        type=pathlib.Path,
        default=config.paths.live.latest_articles,
        help="Path to input articles Parquet or CSV file.",
    )
    args = parser.parse_args()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 70)

    articles = _load_articles(args.articles)
    logger.info(f"====== [1/5] {len(articles)} articles ======")

    # Reuse cached topics if present so a re-run isolates downstream changes
    # (e.g. the instrument-mapping prompt) instead of re-extracting from scratch.
    topics_path = config.paths.outputs.topics_large_csv
    topics_path.parent.mkdir(parents=True, exist_ok=True)
    if pathlib.Path(topics_path).exists():
        topics = pd.read_csv(topics_path)
        logger.info(f"====== [2/5] reusing {len(topics)} cached topics ======")
    else:
        topics = TopicExtractor().extract_topics(articles)
        topics.to_csv(topics_path, index=False)
        logger.info(f"====== [2/5] {len(topics)} topics ======")

    if REFRESH_DATES:
        topics = _refresh_dates(topics)
        logger.info("Refreshed topic timestamps so the batch looks freshly scraped.")

    enriched = _enrich_topics_for_upper_path(topics, articles)
    instruments = UpperPathAnalyzer(group="large").process_data(enriched)
    instruments.to_csv(config.paths.outputs.instrument_trends_large_csv, index=False)
    logger.info(f"====== [3/5] {len(instruments)} instrument trends ======")

    macro = LowerPathAnalyzer(group="large").process_data(topics.copy())
    macro.to_csv(config.paths.outputs.global_trends_large_csv, index=False)
    logger.info(f"====== [4/5] {len(macro)} macro trends ======")

    signals = SignalGenerator().generate(instruments, macro)
    signals.to_csv(config.paths.outputs.signals_large_csv, index=False)
    logger.info(f"====== [5/5] {len(signals)} signals ======")

    logger.info("===== MACRO TRENDS (lower path) =====")
    if macro.empty:
        logger.info("(no clusters formed)")
    else:
        macro_table = macro[["cluster_id", "title", "direction", "severity"]].to_string(
            index=False
        )
        logger.info(f"\n{macro_table}")

    logger.info("===== INSTRUMENT TRENDS (upper path) =====")
    inst_table = instruments[["instrument", "direction", "severity"]].to_string(
        index=False
    )
    logger.info(f"\n{inst_table}")

    logger.info("===== FINAL SIGNALS =====")
    sig_table = signals[
        ["instrument", "signal", "confidence", "macro_context", "n_topics"]
    ].to_string(index=False)
    logger.info(f"\n{sig_table}")
    logger.info("----- rationales -----")
    for row in signals.to_dict(orient="records"):
        logger.info(f"- {row['instrument']}: {row['rationale']}")


if __name__ == "__main__":
    main()
