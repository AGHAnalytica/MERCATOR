"""Application entry point executing one 15-minute scrape, ingest, and evaluation
tick.
"""

import logging

import pandas as pd
from dotenv import load_dotenv

from analytica_mercator.config import config
from analytica_mercator.core.logging_config import setup_logging
from analytica_mercator.lower_path.lower_path_analyzer import LowerPathAnalyzer
from analytica_mercator.lower_path.macro_overlay import MacroOverlayAnalyzer
from analytica_mercator.preprocessing.clean_data import normalize_source_column
from analytica_mercator.preprocessing.feature_ingestor import FeatureIngestor
from analytica_mercator.preprocessing.feature_store import FeatureStore
from analytica_mercator.preprocessing.topic_extractor import TopicExtractor
from analytica_mercator.scraping.scrape_runner import run_real_scrapers
from analytica_mercator.signal.signal_generator import SignalGenerator
from analytica_mercator.signal.signal_log import SignalLog
from analytica_mercator.tick.tick_runner import TickRunner
from analytica_mercator.upper_path.upper_path_analyzer import UpperPathAnalyzer

load_dotenv(override=True)

logger = logging.getLogger(__name__)


def main() -> None:
    """Execute one complete pipeline cycle: scrape articles, cache features, and log
    signals.
    """
    if not logging.getLogger().hasHandlers():
        setup_logging()

    logger.info("====== [1/3] Scraping real articles (Group 1) ======")
    articles_df = run_real_scrapers()
    if articles_df.empty:
        logger.info("No new articles scraped; running the tick on cached features.")
    else:
        articles_df = normalize_source_column(articles_df)
        logger.info(f"Scraped {len(articles_df)} article(s).")
        latest_path = config.paths.cache.latest_articles
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        articles_df.to_parquet(latest_path, index=False, engine="pyarrow")

    store = FeatureStore()
    upper = UpperPathAnalyzer.build_default()
    lower = LowerPathAnalyzer.build_default()

    logger.info("====== [2/3] Ingesting new article features (Group 2 -> cache) ======")
    ingestor = FeatureIngestor(
        store=store,
        extractor=TopicExtractor.build_default(),
        upper=upper,
        lower=lower,
    )
    ingestor.ingest(articles_df if not articles_df.empty else pd.DataFrame())

    logger.info("====== [3/3] Scoring variants -> signals (Group 3/4 + fusion) ======")
    runner = TickRunner(
        store=store,
        upper=upper,
        lower=lower,
        macro=MacroOverlayAnalyzer.build_default(),
        signal=SignalGenerator.build_default(),
        log=SignalLog(),
    )
    signals = runner.run()

    if signals.empty:
        logger.info(
            "Tick produced no signals (feature store window empty). "
            "This is expected until a few ticks have populated the store."
        )
    else:
        actionable = signals[signals["signal"] != "NEUTRAL"]
        cols = ["variant", "instrument", "signal", "confidence", "macro_context"]
        top_calls = (
            signals.sort_values("confidence", ascending=False)[cols]
            .head(10)
            .to_string(index=False)
        )
        logger.info(
            f"{len(actionable)} actionable of {len(signals)} signal(s) "
            f"across {signals['variant'].nunique()} variant(s). Top calls:\n{top_calls}"
        )

    logger.info("====== Tick complete ======")


if __name__ == "__main__":
    setup_logging()
    main()
