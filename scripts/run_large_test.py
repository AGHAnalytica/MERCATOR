"""
Ad-hoc end-to-end test on the larger article corpus (articles_sample_large.csv).

Runs the full pipeline (topics -> upper path -> lower path -> signals) and writes
outputs to ``*_large.csv`` so the committed demo reports stay untouched. Prints the
macro trends, instrument trends and the final signal table with rationales so the
two-path fusion can be inspected end to end.

Usage (from the repo root):  PYTHONPATH=src python scripts/run_large_test.py
"""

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


def _enrich_topics_for_upper_path(
    topics_df: pd.DataFrame, articles_path: str | None = None
) -> pd.DataFrame:
    """Attach source_name and case-insensitive source_weight to extracted topics."""
    path = articles_path or str(config.paths.input.articles_large)
    articles_df = pd.read_csv(path)[["doc_hash", "source_name"]]

    enriched = topics_df.merge(articles_df, on="doc_hash", how="left")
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
    """Execute end-to-end pipeline over the large sample corpus."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    )
    large_articles_path = str(config.paths.input.articles_large)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 70)

    articles = pd.read_csv(large_articles_path)
    logger.info(f"====== [1/5] {len(articles)} articles ======")

    # Reuse cached topics if present so a re-run isolates downstream changes
    # (e.g. the instrument-mapping prompt) instead of re-extracting from scratch.
    topics_path = config.paths.output.topics_large_csv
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

    enriched = _enrich_topics_for_upper_path(topics, articles_path=large_articles_path)
    instruments = UpperPathAnalyzer(group="large").process_data(enriched)
    instruments.to_csv(config.paths.output.instrument_trends_large_csv, index=False)
    logger.info(f"====== [3/5] {len(instruments)} instrument trends ======")

    macro = LowerPathAnalyzer(group="large").process_data(topics.copy())
    macro.to_csv(config.paths.output.global_trends_large_csv, index=False)
    logger.info(f"====== [4/5] {len(macro)} macro trends ======")

    signals = SignalGenerator().generate(instruments, macro)
    signals.to_csv(config.paths.output.signals_large_csv, index=False)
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
