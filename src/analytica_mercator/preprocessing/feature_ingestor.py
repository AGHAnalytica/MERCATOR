"""Feature ingestion orchestrator populating the rolling FeatureStore for new
articles.
"""

import logging
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from analytica_mercator.config import config
from analytica_mercator.lower_path.lower_path_analyzer import LowerPathAnalyzer
from analytica_mercator.preprocessing.clean_data import normalize_source_column
from analytica_mercator.preprocessing.feature_store import FeatureStore
from analytica_mercator.preprocessing.topic_extractor import TopicExtractor
from analytica_mercator.upper_path.upper_path_analyzer import UpperPathAnalyzer

logger = logging.getLogger(__name__)

DEFAULT_SOURCE_WEIGHT: float = 0.5


class FeatureIngestor:
    """Computes and caches per-topic features once per article.

    Filters incoming scraped articles against ``FeatureStore.known_doc_hashes``,
    runs topic extraction, batch embedding, and instrument mapping only for unseen
    documents, and appends the resulting records to ``FeatureStore``.
    """

    def __init__(
        self,
        store: FeatureStore,
        extractor: TopicExtractor,
        upper: UpperPathAnalyzer,
        lower: LowerPathAnalyzer,
        source_weights: dict[str, float] | None = None,
        default_source_weight: float = DEFAULT_SOURCE_WEIGHT,
    ) -> None:
        """Initialize the feature ingestor with pipeline collaborators."""
        self.store = store
        self.extractor = extractor
        self.upper = upper
        self.lower = lower
        self.source_weights = (
            source_weights if source_weights is not None else dict(config.sources)
        )
        self.default_source_weight = float(default_source_weight)
        self._empty_doc_hashes: set[str] = set()

    @classmethod
    def build_default(cls) -> "FeatureIngestor":
        """Construct a production :class:`FeatureIngestor` with default dependencies."""
        return cls(
            store=FeatureStore(),
            extractor=TopicExtractor.build_default(),
            upper=UpperPathAnalyzer.build_default(),
            lower=LowerPathAnalyzer.build_default(),
        )

    def ingest(self, articles_df: pd.DataFrame, now: datetime | None = None) -> int:
        """Extract, embed, map, and cache topics for all unseen articles in
        ``articles_df``.

        Args:
            articles_df: Cleaned articles DataFrame with ``doc_hash``, ``source`` or
                ``source_name``, ``date``, ``title``, and ``content``.
            now: Reference UTC timestamp for cache retention pruning.

        Returns:
            Number of newly cached topic rows.
        """
        if articles_df is None or articles_df.empty:
            logger.info("Ingest: no articles scraped; feature store unchanged.")
            return 0
        now = now or datetime.now(UTC)

        articles = normalize_source_column(articles_df)

        known = self.store.known_doc_hashes() | self._empty_doc_hashes
        fresh = articles[~articles["doc_hash"].astype(str).isin(known)]
        if fresh.empty:
            logger.info(
                f"Ingest: all {len(articles)} scraped article(s) already "
                "cached; nothing to compute."
            )
            return 0
        logger.info(
            f"Ingest: {len(fresh)} new of {len(articles)} scraped article(s) "
            "need features."
        )

        topics = self.extractor.extract_topics(fresh)
        fresh_hashes = set(fresh["doc_hash"].dropna().astype(str))
        if topics.empty:
            self._empty_doc_hashes.update(fresh_hashes)
            logger.info("Ingest: new articles produced no topics.")
            return 0

        extracted_hashes = set(topics["doc_hash"].dropna().astype(str))
        self._empty_doc_hashes.update(fresh_hashes - extracted_hashes)

        enriched = self._enrich(topics, fresh)
        enriched["embedding"] = self._embed(enriched)
        enriched["impacts"] = self._map(enriched)

        self.store.add(enriched, now=now)
        logger.info(
            f"Ingest: cached {len(enriched)} topic row(s) from "
            f"{len(fresh)} new article(s)."
        )
        return len(enriched)

    def _enrich(self, topics: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
        """Join ``source_name`` and case-insensitive ``source_weight`` onto topics."""
        arts = articles[["doc_hash", "source_name"]].copy()
        out = topics.merge(arts, on="doc_hash", how="left")
        lower_weights = {
            str(k).strip().lower(): float(v) for k, v in self.source_weights.items()
        }
        normalized_sources = (
            out["source_name"].fillna("").astype(str).str.strip().str.lower()
        )
        out["source_weight"] = normalized_sources.map(lower_weights).fillna(
            self.default_source_weight
        )
        out["date"] = pd.to_datetime(out["date"], utc=True)
        return out

    def _embed(self, enriched: pd.DataFrame) -> list[list[float]]:
        """Batch-embed topics via :class:`LowerPathAnalyzer`."""
        texts = (
            enriched["topic_name"].astype(str)
            + ". "
            + enriched["topic_description"].astype(str)
        ).tolist()
        if hasattr(self.lower, "generate_embeddings_batch"):
            return self.lower.generate_embeddings_batch(texts)
        return self.lower._generate_embeddings_batch(texts)

    def _map(self, enriched: pd.DataFrame) -> list[list[dict[str, Any]]]:
        """Map topics to impacted instruments via :class:`UpperPathAnalyzer`."""
        if hasattr(self.upper, "map_topics"):
            return self.upper.map_topics(enriched)
        rows = enriched.to_dict(orient="records")
        return self.upper._parallel_map(self.upper._map_topic_to_instrument, rows)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    )
    logger.info("====== FeatureIngestor Module Test ======")
    from dotenv import load_dotenv

    from analytica_mercator.scraping.scrape_runner import run_real_scrapers

    load_dotenv(override=True)
    try:
        scraped = run_real_scrapers()
        n = FeatureIngestor.build_default().ingest(scraped)
        logger.info(f"Cached {n} new topic row(s).")
    except Exception as e:
        logger.exception(f"FeatureIngestor test failed: {e}")
