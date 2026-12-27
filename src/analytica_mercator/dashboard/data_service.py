"""Typed, lazy-cached Parquet data loaders and HDBSCAN 2D projection service.

Reads historical news, cached LLM features/embeddings, multi-variant signal logs,
and PyBroker backtest outputs completely offline without external API calls.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from analytica_mercator.config import REPO_ROOT, config
from analytica_mercator.core.parquet_io import deserialize_json_cell
from analytica_mercator.core.severity_models import MACRO_SEVERITY_REGISTRY
from analytica_mercator.dashboard.schemas import (
    ArticleListResponse,
    ArticleSummary,
    ArticleTraceResponse,
    BacktestEquityResponse,
    BacktestMetricRow,
    BacktestSummaryResponse,
    BacktestTradesResponse,
    ClusterDatesResponse,
    ClusterMapResponse,
    ClusterPointView,
    ClusterSummaryView,
    EquitySeriesView,
    ExtractedTopicView,
    FeaturedEventView,
    OverviewResponse,
    TopicImpactView,
    TradeRowView,
    VariantSignalView,
)

logger = logging.getLogger(__name__)

_FEATURE_META_COLUMNS = [
    "doc_hash",
    "topic_id",
    "topic_name",
    "topic_description",
    "date",
    "source_name",
    "source_weight",
    "impacts",
]
_NEWS_META_COLUMNS = ["doc_hash", "source", "url", "date", "title", "provider"]
_MAX_CLUSTER_CACHE = 48
_MACRO_QUOTE_RE = re.compile(r"Macro climate '([^']+)'")
_MACRO_STRENGTH_RE = re.compile(r"strength (\d+)%")


def _parse_macro_details(rationale: str) -> tuple[str, int | None, bool]:
    """Extract clean macro narrative sentence, strength %, and veto flag."""
    quote_match = _MACRO_QUOTE_RE.search(rationale)
    strength_match = _MACRO_STRENGTH_RE.search(rationale)
    summary = quote_match.group(1).strip() if quote_match else ""
    strength = int(strength_match.group(1)) if strength_match else None
    veto = "(veto)" in rationale.lower() or "gated to neutral" in rationale.lower()
    return summary, strength, veto


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert numeric values to finite Python floats."""
    if value is None:
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(numeric) or math.isinf(numeric):
        return default
    return numeric


def _safe_int(value: Any, default: int = 0) -> int:
    """Convert numeric values to Python ints safely."""
    return int(round(_safe_float(value, float(default))))


def _pick_existing_path(candidates: list[Path], fallback: Path) -> Path:
    """Return the first existing non-empty file from ``candidates`` or ``fallback``."""
    for candidate in candidates:
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return fallback


@dataclass(frozen=True)
class DashboardPaths:
    """Filesystem locations of Parquet stores and branding assets."""

    news_corpus: Path
    feature_store: Path
    signal_log: Path
    backtest_metrics: Path
    backtest_portfolio: Path
    backtest_trades: Path
    assets_dir: Path

    @classmethod
    def build_default(cls) -> DashboardPaths:
        """Resolve default repository Parquet stores with automatic replay fallback."""
        replay_dir = REPO_ROOT / "data" / "historical" / "replay"
        feature_store = _pick_existing_path(
            [
                replay_dir / "ollama_qwen25_features.parquet",
                Path(config.paths.historical.feature_store),
                replay_dir / "ollama_2025_01_features.parquet",
                Path(config.paths.live.feature_store),
            ],
            fallback=Path(config.paths.historical.feature_store),
        )
        signal_log = _pick_existing_path(
            [
                replay_dir / "ollama_qwen25_signals.parquet",
                Path(config.paths.historical.signal_log),
                replay_dir / "ollama_2025_01_signals.parquet",
                Path(config.paths.live.signal_log),
            ],
            fallback=Path(config.paths.historical.signal_log),
        )
        return cls(
            news_corpus=Path(config.paths.historical.news_filtered),
            feature_store=feature_store,
            signal_log=signal_log,
            backtest_metrics=Path(config.paths.outputs.backtest_metrics),
            backtest_portfolio=Path(config.paths.outputs.backtest_portfolio),
            backtest_trades=Path(config.paths.outputs.backtest_trades),
            assets_dir=REPO_ROOT / "assets",
        )


class DashboardDataService:
    """Offline Parquet query and analytics service powering the MERCATOR dashboard.

    Loads lightweight metadata columns eagerly on first access while deferring
    large payloads (full article body text and 768-d embeddings) to predicate-
    pushed PyArrow reads with bounded in-memory caching.
    """

    def __init__(self, paths: DashboardPaths) -> None:
        """Initialize the data service with explicit Parquet store paths.

        Args:
            paths: Resolved :class:`DashboardPaths` configuration.
        """
        self.paths = paths
        self._lock = threading.RLock()
        self._features_meta: pd.DataFrame | None = None
        self._features_by_hash: dict[str, list[dict[str, Any]]] | None = None
        self._news_meta: pd.DataFrame | None = None
        self._news_lookup: dict[str, dict[str, Any]] | None = None
        self._signals_df: pd.DataFrame | None = None
        self._topic_to_signals: dict[str, list[dict[str, Any]]] | None = None
        self._article_index: list[dict[str, Any]] | None = None
        self._article_by_hash: dict[str, dict[str, Any]] | None = None
        self._emb_dates_ns: np.ndarray | None = None
        self._emb_raw_strings: list[Any] | None = None
        self._emb_meta_records: list[dict[str, Any]] | None = None
        self._emb_timestamps: pd.Series | None = None
        self._emb_weights: np.ndarray | None = None
        self._bt_metrics_df: pd.DataFrame | None = None
        self._bt_equity_df: pd.DataFrame | None = None
        self._bt_trades_df: pd.DataFrame | None = None
        self._bt_trade_variants: list[str] = []
        self._bt_trade_symbols: list[str] = []
        self._overview_cache: OverviewResponse | None = None
        self._cluster_dates_cache: ClusterDatesResponse | None = None
        self._bt_summary_cache: BacktestSummaryResponse | None = None
        self._bt_equity_cache: BacktestEquityResponse | None = None
        self._cluster_cache: OrderedDict[tuple[str, str, float], ClusterMapResponse] = (
            OrderedDict()
        )

    def warm_caches(self) -> None:
        """Preload Parquet indexes and top-level responses into memory."""
        try:
            self.get_overview()
            self.get_cluster_dates()
            self._load_embedding_index()
            self.get_backtest_summary()
            self.get_backtest_equity()
            self._load_backtest_trades_df()
            logger.info("Dashboard in-memory caches warmed successfully.")
        except Exception as exc:
            logger.warning("Cache warmup skipped due to error: %s", exc)

    @classmethod
    def build_default(cls) -> DashboardDataService:
        """Construct a production :class:`DashboardDataService` from repo paths."""
        return cls(paths=DashboardPaths.build_default())

    # ------------------------------------------------------------------
    # Internal lazy Parquet loaders
    # ------------------------------------------------------------------

    def _load_features_meta(self) -> pd.DataFrame:
        """Load cached feature metadata without the large embedding column."""
        if self._features_meta is not None:
            return self._features_meta
        with self._lock:
            if self._features_meta is not None:
                return self._features_meta
            if not self.paths.feature_store.exists():
                logger.warning("FeatureStore not found at %s", self.paths.feature_store)
                self._features_by_hash = {}
                self._features_meta = pd.DataFrame(columns=_FEATURE_META_COLUMNS)
                return self._features_meta

            df = pd.read_parquet(
                self.paths.feature_store, columns=_FEATURE_META_COLUMNS
            )
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
                df = df.dropna(subset=["doc_hash", "topic_id"]).reset_index(drop=True)
            by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in df.to_dict(orient="records"):
                by_hash[str(rec["doc_hash"])].append(rec)
            self._features_by_hash = dict(by_hash)
            self._features_meta = df
            logger.info(
                "Loaded %d topic feature rows from %s",
                len(df),
                self.paths.feature_store,
            )
            return self._features_meta

    def _load_news_meta(self) -> pd.DataFrame:
        """Load historical article metadata without the full body text column."""
        if self._news_meta is not None:
            return self._news_meta
        with self._lock:
            if self._news_meta is not None:
                return self._news_meta
            if not self.paths.news_corpus.exists():
                logger.warning("News corpus not found at %s", self.paths.news_corpus)
                self._news_lookup = {}
                self._news_meta = pd.DataFrame(columns=_NEWS_META_COLUMNS)
                return self._news_meta

            df = pd.read_parquet(self.paths.news_corpus, columns=_NEWS_META_COLUMNS)
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
                df = df.drop_duplicates(subset=["doc_hash"], keep="first")
            self._news_lookup = {
                str(rec["doc_hash"]): rec for rec in df.to_dict(orient="records")
            }
            self._news_meta = df
            logger.info(
                "Loaded %d corpus article metadata rows from %s",
                len(df),
                self.paths.news_corpus,
            )
            return self._news_meta

    def _get_news_lookup(self) -> dict[str, dict[str, Any]]:
        """Return ``doc_hash -> news metadata`` dictionary."""
        if self._news_lookup is None:
            self._load_news_meta()
        return self._news_lookup or {}

    def _load_signals(self) -> pd.DataFrame:
        """Load historical multi-variant signal log and build ``topic_id`` index."""
        if self._signals_df is not None:
            return self._signals_df
        with self._lock:
            if self._signals_df is not None:
                return self._signals_df
            if not self.paths.signal_log.exists():
                logger.warning("SignalLog not found at %s", self.paths.signal_log)
                self._topic_to_signals = {}
                self._signals_df = pd.DataFrame()
                return self._signals_df

            df = pd.read_parquet(self.paths.signal_log)
            topic_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
            if not df.empty and "topic_ids" in df.columns:
                for rec in df.to_dict(orient="records"):
                    raw_ids = deserialize_json_cell(rec.get("topic_ids"), [])
                    if not isinstance(raw_ids, list):
                        continue
                    rationale_str = str(rec.get("rationale", ""))
                    macro_summary, macro_strength, macro_veto = _parse_macro_details(
                        rationale_str
                    )
                    compact = {
                        "tick_time": str(rec.get("tick_time", "")),
                        "variant": str(rec.get("variant", "")),
                        "instrument": str(rec.get("instrument", "")),
                        "signal": str(rec.get("signal", "NEUTRAL")),
                        "confidence": _safe_float(rec.get("confidence")),
                        "instrument_severity": _safe_float(
                            rec.get("instrument_severity")
                        ),
                        "macro_context": str(rec.get("macro_context", "NONE")),
                        "macro_summary": macro_summary,
                        "macro_strength": macro_strength,
                        "macro_veto": macro_veto,
                        "n_topics": _safe_int(rec.get("n_topics"), 1),
                        "rationale": rationale_str,
                    }
                    for tid in raw_ids:
                        topic_index[str(tid)].append(compact)
            self._topic_to_signals = dict(topic_index)
            self._signals_df = df
            logger.info("Loaded %d signals from %s", len(df), self.paths.signal_log)
            return self._signals_df

    def _get_topic_signal_index(self) -> dict[str, list[dict[str, Any]]]:
        """Return ``topic_id -> list[signal_dict]`` mapping."""
        if self._topic_to_signals is None:
            self._load_signals()
        return self._topic_to_signals or {}

    def _build_article_index(self) -> list[dict[str, Any]]:
        """Aggregate cached topic features by ``doc_hash`` for fast article browsing."""
        if self._article_index is not None:
            return self._article_index
        with self._lock:
            if self._article_index is not None:
                return self._article_index
            return self._build_article_index_locked()

    def _build_article_index_locked(self) -> list[dict[str, Any]]:
        """Build the article index while holding ``self._lock``."""
        features = self._load_features_meta()
        news_lookup = self._get_news_lookup()
        topic_signals = self._get_topic_signal_index()

        if features.empty:
            self._article_by_hash = {}
            self._article_index = []
            return self._article_index

        grouped: dict[str, dict[str, Any]] = {}
        for rec in features.to_dict(orient="records"):
            doc_hash = str(rec["doc_hash"])
            topic_id = str(rec["topic_id"])
            impacts_raw = deserialize_json_cell(rec.get("impacts"), [])
            impacts = impacts_raw if isinstance(impacts_raw, list) else []

            entry = grouped.get(doc_hash)
            if entry is None:
                news_row = news_lookup.get(doc_hash, {})
                dt_val = rec.get("date") or news_row.get("date")
                iso_date = (
                    pd.Timestamp(dt_val)
                    .tz_convert("UTC")
                    .strftime("%Y-%m-%d %H:%M UTC")
                    if pd.notna(dt_val)
                    else ""
                )
                day_key = iso_date[:10] if len(iso_date) >= 10 else ""
                title = str(news_row.get("title") or rec.get("topic_name") or "Article")
                entry = {
                    "doc_hash": doc_hash,
                    "date": iso_date,
                    "day_key": day_key,
                    "title": title,
                    "source": str(
                        rec.get("source_name") or news_row.get("source") or "Unknown"
                    ),
                    "source_weight": _safe_float(rec.get("source_weight"), 0.5),
                    "topic_count": 0,
                    "topic_names": [],
                    "tickers_set": set(),
                    "sentiments": [],
                    "top_signal": None,
                    "top_confidence": -1.0,
                }
                grouped[doc_hash] = entry

            entry["topic_count"] += 1
            entry["topic_names"].append(str(rec.get("topic_name", "")))
            for imp in impacts:
                if not isinstance(imp, dict):
                    continue
                ticker = str(imp.get("instrument", "")).strip()
                if ticker:
                    entry["tickers_set"].add(ticker)
                entry["sentiments"].append(_safe_float(imp.get("sentiment"), 0.0))

            for sig in topic_signals.get(topic_id, ()):
                if sig["signal"] == "NEUTRAL":
                    continue
                conf = sig["confidence"]
                if conf > entry["top_confidence"]:
                    entry["top_confidence"] = conf
                    entry["top_signal"] = sig["signal"]

        records: list[dict[str, Any]] = []
        for entry in grouped.values():
            sentiments: list[float] = entry["sentiments"]
            avg_sent = float(np.mean(sentiments)) if sentiments else 0.0
            records.append(
                {
                    "doc_hash": entry["doc_hash"],
                    "date": entry["date"],
                    "day_key": entry["day_key"],
                    "title": entry["title"],
                    "source": entry["source"],
                    "source_weight": round(entry["source_weight"], 2),
                    "topic_count": entry["topic_count"],
                    "tickers": sorted(entry["tickers_set"]),
                    "top_signal": entry["top_signal"],
                    "top_confidence": (
                        round(entry["top_confidence"], 3)
                        if entry["top_confidence"] >= 0.0
                        else None
                    ),
                    "avg_sentiment": round(avg_sent, 3),
                    "search_blob": " ".join(
                        [
                            entry["title"],
                            entry["source"],
                            *entry["topic_names"],
                            *entry["tickers_set"],
                        ]
                    ).lower(),
                }
            )

        records.sort(key=lambda r: r["date"], reverse=True)
        self._article_by_hash = {r["doc_hash"]: r for r in records}
        self._article_index = records
        return self._article_index

    def _load_embedding_index(self) -> bool:
        """Load date-sorted raw embedding strings once for O(log N) window slices."""
        if self._emb_dates_ns is not None:
            return len(self._emb_dates_ns) > 0
        with self._lock:
            if self._emb_dates_ns is not None:
                return len(self._emb_dates_ns) > 0
            if not self.paths.feature_store.exists():
                self._emb_raw_strings = []
                self._emb_meta_records = []
                self._emb_timestamps = pd.Series(dtype="datetime64[ns, UTC]")
                self._emb_weights = np.empty(0, dtype=np.float64)
                self._emb_dates_ns = np.empty(0, dtype=np.int64)
                return False

            cols = [*_FEATURE_META_COLUMNS, "embedding"]
            df = pd.read_parquet(self.paths.feature_store, columns=cols)
            if df.empty:
                self._emb_raw_strings = []
                self._emb_meta_records = []
                self._emb_timestamps = pd.Series(dtype="datetime64[ns, UTC]")
                self._emb_weights = np.empty(0, dtype=np.float64)
                self._emb_dates_ns = np.empty(0, dtype=np.int64)
                return False

            df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
            dates_ns = df["date"].astype("int64").to_numpy()
            unit_scale = 1
            dtype_str = str(df["date"].dtype)
            if "[us," in dtype_str:
                unit_scale = 1_000
            elif "[ms," in dtype_str:
                unit_scale = 1_000_000
            elif "[s," in dtype_str:
                unit_scale = 1_000_000_000
            # Populate all companion fields BEFORE publishing sentinel `_emb_dates_ns`
            self._emb_raw_strings = df["embedding"].tolist()
            self._emb_timestamps = df["date"]
            self._emb_weights = (
                pd.to_numeric(df["source_weight"], errors="coerce")
                .fillna(0.5)
                .to_numpy(dtype=np.float64)
            )
            self._emb_meta_records = df[_FEATURE_META_COLUMNS].to_dict(orient="records")
            self._emb_dates_ns = dates_ns * unit_scale
            logger.info(
                "Indexed %d topic embeddings in memory", len(self._emb_dates_ns)
            )
            return True

    def _load_backtest_metrics_df(self) -> pd.DataFrame:
        """Cache PyBroker variant metrics DataFrame in memory."""
        if self._bt_metrics_df is not None:
            return self._bt_metrics_df
        with self._lock:
            if self._bt_metrics_df is not None:
                return self._bt_metrics_df
            if not self.paths.backtest_metrics.exists():
                self._bt_metrics_df = pd.DataFrame()
                return self._bt_metrics_df
            self._bt_metrics_df = pd.read_parquet(self.paths.backtest_metrics)
            return self._bt_metrics_df

    def _load_backtest_equity_df(self) -> pd.DataFrame:
        """Cache PyBroker portfolio equity DataFrame in memory."""
        if self._bt_equity_df is not None:
            return self._bt_equity_df
        with self._lock:
            if self._bt_equity_df is not None:
                return self._bt_equity_df
            if not self.paths.backtest_portfolio.exists():
                self._bt_equity_df = pd.DataFrame()
                return self._bt_equity_df
            self._bt_equity_df = pd.read_parquet(
                self.paths.backtest_portfolio, columns=["date", "equity", "variant"]
            )
            return self._bt_equity_df

    def _load_backtest_trades_df(self) -> pd.DataFrame:
        """Cache pre-sorted strategy trades DataFrame in memory for instant queries."""
        if self._bt_trades_df is not None:
            return self._bt_trades_df
        with self._lock:
            if self._bt_trades_df is not None:
                return self._bt_trades_df
            if not self.paths.backtest_trades.exists():
                self._bt_trade_variants = []
                self._bt_trade_symbols = []
                self._bt_trades_df = pd.DataFrame()
                return self._bt_trades_df
            df = pd.read_parquet(self.paths.backtest_trades)
            if not df.empty:
                strat = df[
                    ~df["variant"].astype(str).str.lower().str.startswith("benchmark")
                ]
                df = strat if not strat.empty else df
                df = df.sort_values("exit_date", ascending=False).reset_index(drop=True)
                self._bt_trade_variants = sorted(
                    df["variant"].dropna().astype(str).unique().tolist()
                )
                self._bt_trade_symbols = sorted(
                    df["symbol"].dropna().astype(str).unique().tolist()
                )
            else:
                self._bt_trade_variants = []
                self._bt_trade_symbols = []
            self._bt_trades_df = df
            return self._bt_trades_df

    # ------------------------------------------------------------------
    # Public API query methods
    # ------------------------------------------------------------------

    def get_featured_events(self) -> list[FeaturedEventView]:
        """Dynamically select top high-impact articles from any loaded dataset."""
        articles = self._build_article_index()
        if not articles:
            return []

        ranked = sorted(
            articles,
            key=lambda a: (
                1 if a["top_signal"] else 0,
                a["top_confidence"] or 0.0,
                len(a["tickers"]),
                a["topic_count"],
            ),
            reverse=True,
        )

        unique_days = {str(a["day_key"]) for a in ranked if a["day_key"]}
        dedup_by_day = len(unique_days) >= 4
        featured: list[FeaturedEventView] = []
        used_days: set[str] = set()
        for art in ranked:
            day = str(art["day_key"])
            if dedup_by_day and day in used_days:
                continue
            used_days.add(day)
            primary = art["tickers"][0] if art["tickers"] else art["source"]
            featured.append(
                FeaturedEventView(
                    label=str(primary),
                    tag=str(art["top_signal"] or "EVENT"),
                    doc_hash=art["doc_hash"],
                    date=art["date"],
                    title=art["title"],
                    source=art["source"],
                    primary_tickers=art["tickers"][:4],
                )
            )
            if len(featured) >= 4:
                break
        return featured

    def get_overview(self) -> OverviewResponse:
        """Return global corpus, feature store, signal log, and backtest metadata."""
        if self._overview_cache is not None:
            return self._overview_cache
        with self._lock:
            if self._overview_cache is not None:
                return self._overview_cache
            features = self._load_features_meta()
            news_meta = self._load_news_meta()
            signals = self._load_signals()
            articles = self._build_article_index()

            trades_count = 0
            if self.paths.backtest_trades.exists():
                trades_count = pq.ParquetFile(
                    self.paths.backtest_trades
                ).metadata.num_rows

            variants = (
                sorted(signals["variant"].dropna().astype(str).unique().tolist())
                if not signals.empty and "variant" in signals.columns
                else []
            )
            sources = sorted({a["source"] for a in articles if a["source"]})
            ticker_counts: Counter[str] = Counter()
            for art in articles:
                ticker_counts.update(art["tickers"])
            top_tickers = sorted(ticker_counts.keys())

            date_min = articles[-1]["day_key"] if articles else None
            date_max = articles[0]["day_key"] if articles else None

            self._overview_cache = OverviewResponse(
                total_corpus_articles=len(news_meta),
                total_cached_topics=len(features),
                total_cached_articles=len(articles),
                total_signals=len(signals),
                total_trades=trades_count,
                date_min=date_min,
                date_max=date_max,
                variants=variants,
                sources=sources,
                tickers=top_tickers,
                featured_events=self.get_featured_events(),
                data_sources={
                    "feature_store": self.paths.feature_store.name,
                    "signal_log": self.paths.signal_log.name,
                    "news_corpus": self.paths.news_corpus.name,
                },
            )
            return self._overview_cache

    def list_articles(
        self,
        query: str = "",
        ticker: str = "",
        source: str = "",
        date: str = "",
        signal_only: bool = False,
        limit: int = 40,
        offset: int = 0,
    ) -> ArticleListResponse:
        """Filter and paginate cached articles for the Pipeline Inspector."""
        articles = self._build_article_index()
        q_norm = query.strip().lower()
        t_norm = ticker.strip().upper()
        s_norm = source.strip().lower()
        d_norm = date.strip()

        filtered = [
            art
            for art in articles
            if (not q_norm or q_norm in art["search_blob"])
            and (not t_norm or t_norm in art["tickers"])
            and (not s_norm or art["source"].lower() == s_norm)
            and (not d_norm or art["day_key"].startswith(d_norm))
            and (not signal_only or art["top_signal"] is not None)
        ]

        page = filtered[offset : offset + limit]
        items = [
            ArticleSummary(
                doc_hash=a["doc_hash"],
                date=a["date"],
                title=a["title"],
                source=a["source"],
                source_weight=a["source_weight"],
                topic_count=a["topic_count"],
                tickers=a["tickers"],
                top_signal=a["top_signal"],
                top_confidence=a["top_confidence"],
                avg_sentiment=a["avg_sentiment"],
            )
            for a in page
        ]
        return ArticleListResponse(total=len(filtered), items=items)

    def get_article_trace(self, doc_hash: str) -> ArticleTraceResponse | None:
        """Assemble the full pipeline trace for one article in O(1) time."""
        self._load_features_meta()
        if not self._features_by_hash:
            return None

        art_records = self._features_by_hash.get(doc_hash)
        if not art_records:
            return None

        news_row = self._get_news_lookup().get(doc_hash, {})
        topic_signals = self._get_topic_signal_index()

        topics: list[ExtractedTopicView] = []
        affected_set: set[str] = set()
        seen_signals: dict[tuple[str, str, str], VariantSignalView] = {}

        first_rec = art_records[0]
        dt_val = first_rec.get("date") or news_row.get("date")
        ts = pd.Timestamp(dt_val).tz_convert("UTC") if pd.notna(dt_val) else None
        date_str = ts.strftime("%Y-%m-%d %H:%M UTC") if ts is not None else ""
        cluster_date = ts.strftime("%Y-%m-%d") if ts is not None else ""

        for rec in art_records:
            tid = str(rec["topic_id"])
            raw_impacts = deserialize_json_cell(rec.get("impacts"), [])
            impact_views: list[TopicImpactView] = []
            if isinstance(raw_impacts, list):
                for imp in raw_impacts:
                    if not isinstance(imp, dict):
                        continue
                    inst = str(imp.get("instrument", "")).strip()
                    if not inst:
                        continue
                    affected_set.add(inst)
                    impact_views.append(
                        TopicImpactView(
                            instrument=inst,
                            sentiment=round(_safe_float(imp.get("sentiment")), 2),
                        )
                    )

            rec_ts = pd.Timestamp(rec["date"]).tz_convert("UTC")
            topics.append(
                ExtractedTopicView(
                    topic_id=tid,
                    topic_name=str(rec.get("topic_name", "")),
                    topic_description=str(rec.get("topic_description", "")),
                    date=rec_ts.strftime("%Y-%m-%d %H:%M UTC"),
                    source_name=str(rec.get("source_name", "Unknown")),
                    source_weight=round(_safe_float(rec.get("source_weight"), 0.5), 2),
                    impacts=impact_views,
                )
            )

            for sig in topic_signals.get(tid, ()):
                key = (sig["variant"], sig["instrument"], sig["tick_time"])
                if key not in seen_signals:
                    seen_signals[key] = VariantSignalView(**sig)

        signal_list = sorted(
            seen_signals.values(),
            key=lambda s: (
                0 if s.signal != "NEUTRAL" else 1,
                -s.confidence,
                s.instrument,
                s.variant,
            ),
        )
        available_variants = sorted({s.variant for s in signal_list})

        return ArticleTraceResponse(
            doc_hash=doc_hash,
            date=date_str,
            cluster_date=cluster_date,
            title=str(news_row.get("title") or topics[0].topic_name),
            source=str(first_rec.get("source_name") or news_row.get("source") or ""),
            url=str(news_row.get("url") or ""),
            source_weight=round(_safe_float(first_rec.get("source_weight"), 0.5), 2),
            topics=topics,
            affected_instruments=sorted(affected_set),
            signals=signal_list,
            available_variants=available_variants,
        )

    def get_cluster_dates(self) -> ClusterDatesResponse:
        """Return available dates with topic counts for the HDBSCAN 2D map."""
        if self._cluster_dates_cache is not None:
            return self._cluster_dates_cache
        with self._lock:
            if self._cluster_dates_cache is not None:
                return self._cluster_dates_cache
            features = self._load_features_meta()
            if features.empty:
                self._cluster_dates_cache = ClusterDatesResponse(
                    dates=[], counts={}, featured_dates=[]
                )
                return self._cluster_dates_cache

            day_series = features["date"].dt.strftime("%Y-%m-%d")
            counts_series = day_series.value_counts().sort_index()
            dates = [str(d) for d in counts_series.index.tolist()]
            counts = {str(k): int(v) for k, v in counts_series.items()}

            top_days = counts_series.sort_values(ascending=False).head(4)
            featured_dates = [
                {"date": str(day), "label": str(day)} for day in top_days.index.tolist()
            ]
            self._cluster_dates_cache = ClusterDatesResponse(
                dates=dates, counts=counts, featured_dates=featured_dates
            )
            return self._cluster_dates_cache

    def get_cluster_map(
        self,
        date_str: str,
        method: str = "tsne",
        window_hours: float = 24.0,
    ) -> ClusterMapResponse:
        """Run offline HDBSCAN clustering and 2D projection for one trading day.

        Args:
            date_str: Target trading date in ``YYYY-MM-DD`` format (evaluated at
                ``21:00 UTC``, matching US market close).
            method: Dimensionality reduction method (``"tsne"`` or ``"pca"``).
            window_hours: Lookback climate window in hours (default ``24.0``).

        Returns:
            :class:`ClusterMapResponse` with 2D scatter coordinates and cluster cards.
        """
        norm_method = "pca" if method.lower() == "pca" else "tsne"
        cache_key = (date_str, norm_method, float(window_hours))
        with self._lock:
            cached = self._cluster_cache.get(cache_key)
            if cached is not None:
                self._cluster_cache.move_to_end(cache_key)
                return cached

        tick_end = datetime.strptime(date_str, "%Y-%m-%d").replace(
            hour=21, minute=0, second=0, tzinfo=UTC
        )
        tick_start = tick_end - timedelta(hours=window_hours)
        min_cluster_size = int(config.hyperparams.lower_path.min_cluster_size)
        severity_threshold = float(config.hyperparams.lower_path.severity_threshold)

        empty_resp = ClusterMapResponse(
            date=date_str,
            window_start=tick_start.strftime("%Y-%m-%d %H:%M UTC"),
            window_end=tick_end.strftime("%Y-%m-%d %H:%M UTC"),
            method=norm_method,
            total_topics=0,
            clustered_topics=0,
            noise_topics=0,
            min_cluster_size=min_cluster_size,
            severity_threshold=severity_threshold,
        )
        if not self._load_embedding_index():
            return empty_resp

        assert self._emb_dates_ns is not None
        assert self._emb_raw_strings is not None
        assert self._emb_meta_records is not None
        assert self._emb_timestamps is not None
        assert self._emb_weights is not None

        start_ns = int(tick_start.timestamp() * 1_000_000_000)
        end_ns = int(tick_end.timestamp() * 1_000_000_000)
        lo = int(np.searchsorted(self._emb_dates_ns, start_ns, side="left"))
        hi = int(np.searchsorted(self._emb_dates_ns, end_ns, side="right"))
        if lo >= hi:
            return empty_resp

        embeddings_list: list[list[float]] = []
        valid_indices: list[int] = []
        for idx in range(lo, hi):
            parsed = deserialize_json_cell(self._emb_raw_strings[idx], None)
            if isinstance(parsed, list) and len(parsed) > 1:
                embeddings_list.append(parsed)
                valid_indices.append(idx)

        if not valid_indices:
            return empty_resp

        emb_matrix = np.asarray(embeddings_list, dtype=np.float32)
        records = [self._emb_meta_records[i] for i in valid_indices]
        df = pd.DataFrame(
            {
                "date": self._emb_timestamps.iloc[valid_indices].to_numpy(),
                "source_weight": self._emb_weights[valid_indices],
            }
        )
        df["date"] = pd.to_datetime(df["date"], utc=True)
        n_samples = len(records)

        # 1. Exact HDBSCAN semantic clustering (same parameters as LowerPathAnalyzer)
        if n_samples >= min_cluster_size:
            clusterer = HDBSCAN(
                min_cluster_size=min_cluster_size,
                metric="euclidean",
                copy=False,
            )
            labels = clusterer.fit_predict(emb_matrix)
        else:
            labels = np.full(n_samples, -1, dtype=int)

        # 2. Deterministic fast 2D projection (PCA or PCA-preconditioned t-SNE)
        coords = self._project_to_2d(emb_matrix, method=norm_method)

        # 3. Parse impacts & compute cluster narrative summaries
        parsed_tickers: list[list[str]] = []
        parsed_avg_sent: list[float] = []
        for rec in records:
            raw_imp = deserialize_json_cell(rec.get("impacts"), [])
            tickers: list[str] = []
            sents: list[float] = []
            if isinstance(raw_imp, list):
                for imp in raw_imp:
                    if not isinstance(imp, dict):
                        continue
                    inst = str(imp.get("instrument", "")).strip()
                    if inst:
                        tickers.append(inst)
                    sents.append(_safe_float(imp.get("sentiment"), 0.0))
            parsed_tickers.append(sorted(set(tickers)))
            parsed_avg_sent.append(float(np.mean(sents)) if sents else 0.0)

        macro_model_name = str(config.hyperparams.lower_path.macro_severity_model)
        macro_fn = MACRO_SEVERITY_REGISTRY[macro_model_name]
        macro_params = {
            "half_life_hours": float(config.hyperparams.lower_path.half_life_hours)
        }

        df["cluster_id"] = labels
        cluster_summaries: list[ClusterSummaryView] = []
        cluster_label_map: dict[int, str] = {-1: "Unclustered Noise"}

        unique_clusters = sorted({int(c) for c in labels if int(c) >= 0})
        for cid in unique_clusters:
            idxs = np.where(labels == cid)[0]
            group_df = df.iloc[idxs]
            severity = float(macro_fn(group_df, macro_params, tick_end))

            # Medoid topic closest to cluster centroid in embedding space
            centroid = emb_matrix[idxs].mean(axis=0)
            dists = np.linalg.norm(emb_matrix[idxs] - centroid, axis=1)
            medoid_idx = int(idxs[int(np.argmin(dists))])
            rep_topic = str(records[medoid_idx].get("topic_name", f"Cluster {cid}"))
            rep_desc = str(records[medoid_idx].get("topic_description", ""))
            short_label = f"C{cid + 1}: {rep_topic[:42]}"
            cluster_label_map[cid] = short_label

            t_counter: Counter[str] = Counter()
            s_counter: Counter[str] = Counter()
            sent_vals: list[float] = []
            for idx in idxs:
                t_counter.update(parsed_tickers[int(idx)])
                s_counter[str(records[int(idx)].get("source_name", "Unknown"))] += 1
                if parsed_tickers[int(idx)]:
                    sent_vals.append(parsed_avg_sent[int(idx)])

            avg_s = float(np.mean(sent_vals)) if sent_vals else 0.0
            direction = (
                "bullish" if avg_s > 0.12 else ("bearish" if avg_s < -0.12 else "mixed")
            )
            cluster_summaries.append(
                ClusterSummaryView(
                    cluster_id=cid,
                    label=short_label,
                    representative_topic=rep_topic,
                    representative_description=rep_desc,
                    n_topics=len(idxs),
                    severity=round(severity, 2),
                    passes_threshold=severity >= severity_threshold,
                    avg_sentiment=round(avg_s, 3),
                    direction=direction,
                    top_tickers=[t for t, _ in t_counter.most_common(5)],
                    top_sources=[s for s, _ in s_counter.most_common(3)],
                )
            )

        cluster_summaries.sort(key=lambda c: c.severity, reverse=True)

        points: list[ClusterPointView] = []
        for idx, rec in enumerate(records):
            cid = int(labels[idx])
            ts = pd.Timestamp(rec["date"]).tz_convert("UTC")
            points.append(
                ClusterPointView(
                    topic_id=str(rec["topic_id"]),
                    doc_hash=str(rec["doc_hash"]),
                    topic_name=str(rec.get("topic_name", "")),
                    topic_description=str(rec.get("topic_description", "")),
                    date=ts.strftime("%Y-%m-%d %H:%M UTC"),
                    source_name=str(rec.get("source_name", "Unknown")),
                    source_weight=round(_safe_float(rec.get("source_weight"), 0.5), 2),
                    cluster_id=cid,
                    cluster_label=cluster_label_map.get(cid, f"Cluster {cid}"),
                    x=round(float(coords[idx, 0]), 4),
                    y=round(float(coords[idx, 1]), 4),
                    tickers=parsed_tickers[idx],
                    avg_sentiment=round(parsed_avg_sent[idx], 3),
                )
            )

        noise_count = int(np.sum(labels == -1))
        response = ClusterMapResponse(
            date=date_str,
            window_start=tick_start.strftime("%Y-%m-%d %H:%M UTC"),
            window_end=tick_end.strftime("%Y-%m-%d %H:%M UTC"),
            method=norm_method,
            total_topics=n_samples,
            clustered_topics=n_samples - noise_count,
            noise_topics=noise_count,
            min_cluster_size=min_cluster_size,
            severity_threshold=severity_threshold,
            clusters=cluster_summaries,
            points=points,
        )
        with self._lock:
            self._cluster_cache[cache_key] = response
            self._cluster_cache.move_to_end(cache_key)
            while len(self._cluster_cache) > _MAX_CLUSTER_CACHE:
                self._cluster_cache.popitem(last=False)
        return response

    @staticmethod
    def _project_to_2d(emb_matrix: np.ndarray, method: str) -> np.ndarray:
        """Project embedding matrix onto 2D coordinates via PCA or t-SNE."""
        n_samples, n_dims = emb_matrix.shape
        if n_samples == 1:
            return np.zeros((1, 2), dtype=float)
        if n_samples == 2 or n_dims < 2:
            coords = np.zeros((n_samples, 2), dtype=float)
            coords[:, 0] = np.linspace(-1.0, 1.0, n_samples)
            return coords

        if method == "pca" or n_samples < 8:
            pca = PCA(n_components=2, random_state=42)
            return np.asarray(pca.fit_transform(emb_matrix), dtype=float)

        pre_dims = min(15, n_samples - 1, n_dims)
        reduced = PCA(n_components=pre_dims, random_state=42).fit_transform(emb_matrix)
        perplexity = float(min(30, max(5, n_samples // 4)))
        if perplexity >= n_samples:
            perplexity = max(2.0, float(n_samples - 1) / 2.0)
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            max_iter=300,
            random_state=42,
            init="pca",
            learning_rate="auto",
        )
        return np.asarray(tsne.fit_transform(reduced), dtype=float)

    def get_backtest_summary(self) -> BacktestSummaryResponse:
        """Load PyBroker variant performance metrics compared against benchmark."""
        if self._bt_summary_cache is not None:
            return self._bt_summary_cache
        with self._lock:
            if self._bt_summary_cache is not None:
                return self._bt_summary_cache
            df = self._load_backtest_metrics_df()
            if df.empty:
                self._bt_summary_cache = BacktestSummaryResponse(metrics=[])
                return self._bt_summary_cache

            rows: list[BacktestMetricRow] = []
            benchmark_ret: float | None = None
            best_variant: str | None = None
            best_return = float("-inf")

            for rec in df.to_dict(orient="records"):
                variant = str(rec.get("variant", ""))
                is_bench = variant.lower().startswith("benchmark")
                # PyBroker's `total_return_pct` is gross of fees, whereas
                # `end_market_value` and `portfolio["equity"]` are net of fees.
                # Always report net account return so table matches equity curve.
                init_mv = _safe_float(rec.get("initial_market_value"), 0.0)
                end_mv = _safe_float(rec.get("end_market_value"), 0.0)
                if init_mv > 0.0 and end_mv > 0.0:
                    net_ret = round(((end_mv / init_mv) - 1.0) * 100.0, 2)
                elif rec.get("net_return_pct") is not None and not pd.isna(
                    rec.get("net_return_pct")
                ):
                    net_ret = round(_safe_float(rec.get("net_return_pct")), 2)
                else:
                    net_ret = round(_safe_float(rec.get("total_return_pct")), 2)

                if is_bench:
                    benchmark_ret = net_ret
                elif net_ret > best_return:
                    best_return = net_ret
                    best_variant = variant

                rows.append(
                    BacktestMetricRow(
                        variant=variant,
                        is_benchmark=is_bench,
                        trade_count=_safe_int(rec.get("trade_count")),
                        total_return_pct=net_ret,
                        excess_return_vs_benchmark_pct=None,
                        sharpe=round(_safe_float(rec.get("sharpe")), 2),
                        sortino=round(_safe_float(rec.get("sortino")), 2),
                        max_drawdown_pct=round(
                            _safe_float(rec.get("max_drawdown_pct")), 2
                        ),
                        win_rate=round(_safe_float(rec.get("win_rate")), 2),
                        profit_factor=round(_safe_float(rec.get("profit_factor")), 2),
                        total_pnl=round(
                            end_mv - init_mv
                            if (init_mv > 0.0 and end_mv > 0.0)
                            else _safe_float(rec.get("total_pnl")),
                            2,
                        ),
                        end_market_value=round(end_mv, 2),
                        annual_volatility_pct=round(
                            _safe_float(rec.get("annual_volatility_pct")), 2
                        ),
                        avg_trade_bars=round(_safe_float(rec.get("avg_trade_bars")), 1),
                    )
                )

            if benchmark_ret is not None:
                for row in rows:
                    if not row.is_benchmark:
                        row.excess_return_vs_benchmark_pct = round(
                            row.total_return_pct - benchmark_ret, 2
                        )

            rows.sort(key=lambda r: (1 if r.is_benchmark else 0, -r.total_return_pct))
            self._bt_summary_cache = BacktestSummaryResponse(
                metrics=rows,
                best_variant=best_variant,
                benchmark_return_pct=benchmark_ret,
            )
            return self._bt_summary_cache

    def get_backtest_equity(self) -> BacktestEquityResponse:
        """Load equity curves and compute cumulative return and drawdown series."""
        if self._bt_equity_cache is not None:
            return self._bt_equity_cache
        with self._lock:
            if self._bt_equity_cache is not None:
                return self._bt_equity_cache
            df = self._load_backtest_equity_df()
            if df.empty:
                self._bt_equity_cache = BacktestEquityResponse(series=[])
                return self._bt_equity_cache

            df = df.copy()
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date", "equity", "variant"]).sort_values("date")

            series_list: list[EquitySeriesView] = []
            for variant_raw, group in df.groupby("variant", sort=True):
                variant = str(variant_raw)
                eq = group["equity"].to_numpy(dtype=float)
                if len(eq) == 0:
                    continue
                start_val = eq[0] if eq[0] > 0 else 1.0
                ret_pct = ((eq / start_val) - 1.0) * 100.0
                running_max = np.maximum.accumulate(eq)
                dd_pct = np.where(
                    running_max > 0, ((eq / running_max) - 1.0) * 100.0, 0.0
                )
                series_list.append(
                    EquitySeriesView(
                        variant=variant,
                        is_benchmark=variant.lower().startswith("benchmark"),
                        dates=group["date"].dt.strftime("%Y-%m-%d").tolist(),
                        equity=[round(float(x), 2) for x in eq],
                        return_pct=[round(float(x), 2) for x in ret_pct],
                        drawdown_pct=[round(float(x), 2) for x in dd_pct],
                    )
                )

            series_list.sort(key=lambda s: (1 if s.is_benchmark else 0, s.variant))
            self._bt_equity_cache = BacktestEquityResponse(series=series_list)
            return self._bt_equity_cache

    def get_backtest_trades(
        self,
        variant: str = "",
        symbol: str = "",
        outcome: str = "all",
        sort_by: str = "exit_date",
        limit: int = 50,
        offset: int = 0,
    ) -> BacktestTradesResponse:
        """Filter, sort, and paginate completed PyBroker trades."""
        df = self._load_backtest_trades_df()
        if df.empty:
            return BacktestTradesResponse(total=0, variants=[], symbols=[], items=[])

        filtered = df
        if variant.strip():
            filtered = filtered[filtered["variant"] == variant.strip()]
        if symbol.strip():
            sym_query = symbol.strip().upper()
            filtered = filtered[
                filtered["symbol"].astype(str).str.upper().str.startswith(sym_query)
            ]
        if outcome == "win":
            filtered = filtered[filtered["pnl"] > 0]
        elif outcome == "loss":
            filtered = filtered[filtered["pnl"] < 0]

        if sort_by == "pnl_desc":
            filtered = filtered.sort_values("pnl", ascending=False)
        elif sort_by == "pnl_asc":
            filtered = filtered.sort_values("pnl", ascending=True)
        elif sort_by == "abs_pnl":
            filtered = filtered.assign(_abs_pnl=filtered["pnl"].abs()).sort_values(
                "_abs_pnl", ascending=False
            )
        # Default `exit_date` order is already pre-sorted in `_load_backtest_trades_df`

        total = len(filtered)
        page_df = filtered.iloc[offset : offset + limit]

        items = [
            TradeRowView(
                id=_safe_int(rec.get("id")),
                variant=str(rec.get("variant", "")),
                symbol=str(rec.get("symbol", "")),
                type=str(rec.get("type", "long")),
                entry_date=str(rec.get("entry_date", ""))[:10],
                exit_date=str(rec.get("exit_date", ""))[:10],
                entry=round(_safe_float(rec.get("entry")), 2),
                exit=round(_safe_float(rec.get("exit")), 2),
                shares=_safe_int(rec.get("shares")),
                pnl=round(_safe_float(rec.get("pnl")), 2),
                return_pct=round(_safe_float(rec.get("return_pct")), 2),
                bars=_safe_int(rec.get("bars")),
                stop=(
                    None
                    if rec.get("stop") is None or pd.isna(rec.get("stop"))
                    else str(rec.get("stop"))
                ),
            )
            for rec in page_df.to_dict(orient="records")
        ]
        return BacktestTradesResponse(
            total=total,
            variants=self._bt_trade_variants,
            symbols=self._bt_trade_symbols,
            items=items,
        )
