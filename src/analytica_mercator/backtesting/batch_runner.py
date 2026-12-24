"""4-wave batch backtest orchestrator decoupling LLM transport from pipeline logic.

Executes historical feature ingestion and chronological tick replay across four
vectorized LLM waves through any pluggable :class:`LLMBackend` (either
:class:`OpenAIBatchLLMBackend` for 50%-cheaper asynchronous OpenAI Batch API runs
or :class:`RealtimeLLMBackend` for standard synchronous OpenAI API calls):

1. **Wave 1 (Topic Extraction)**: Extract market events from all unseen articles.
2. **Wave 2 (Embeddings + Instrument Mapping)**: Embed and map all topics into
   ``FeatureStore`` (identical schema to :class:`FeatureIngestor`).
3. **Wave 3 (Global Macro Trends)**: Run local HDBSCAN clustering per replay date
   and summarize all qualifying clusters across the entire backtest in one batch.
4. **Wave 4 (Macro Overlay + Deterministic Fusion)**: Resolve per-date macro
   overlays in one batch, score all severity variants deterministically via
   :meth:`UpperPathAnalyzer.score_variants`, and flush signals to :class:`SignalLog`.
"""

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from analytica_mercator.config import config
from analytica_mercator.config._backtesting import HistoricalReplayConfig
from analytica_mercator.core.base_analyzer import load_instrument_universe
from analytica_mercator.core.llm_backend import (
    LLMBackend,
    LLMMode,
    build_llm_backend,
)
from analytica_mercator.lower_path.global_trend import GlobalTrend
from analytica_mercator.lower_path.lower_path_analyzer import LowerPathAnalyzer
from analytica_mercator.lower_path.macro_overlay import (
    _VALID_EFFECTS,
    MacroOverlay,
    MacroOverlayAnalyzer,
    _MacroMapping,
)
from analytica_mercator.preprocessing.clean_data import normalize_source_column
from analytica_mercator.preprocessing.feature_ingestor import DEFAULT_SOURCE_WEIGHT
from analytica_mercator.preprocessing.feature_store import FeatureStore
from analytica_mercator.preprocessing.topic import ExtractedTopics
from analytica_mercator.prompts import PROMPTS
from analytica_mercator.signal.signal_generator import SignalGenerator
from analytica_mercator.signal.signal_log import SignalLog
from analytica_mercator.upper_path.models import InstrumentMapping, _quantize_sentiment
from analytica_mercator.upper_path.upper_path_analyzer import UpperPathAnalyzer

logger = logging.getLogger(__name__)


def _deterministic_topic_id(doc_hash: str, topic_index: int) -> str:
    """Build a stable UUID5 topic identifier for idempotent batch resumes."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_hash}::{topic_index}"))


class BatchBacktestOrchestrator:
    """Runs historical ingestion and multi-variant replay over any :class:`LLMBackend`.

    Maintains 100% prompt, schema, clustering, and scoring parity with the live
    pipeline while allowing callers to toggle freely between OpenAI Batch API
    (``llm_mode="batch"``) and standard real-time calls (``llm_mode="realtime"``).
    """

    def __init__(
        self,
        *,
        backend: LLMBackend,
        store: FeatureStore,
        signal_log: SignalLog,
        upper: UpperPathAnalyzer,
        lower: LowerPathAnalyzer,
        macro: MacroOverlayAnalyzer,
        signal: SignalGenerator,
        variants: list[dict[str, Any]] | None = None,
        replay_config: HistoricalReplayConfig | None = None,
        source_weights: dict[str, float] | None = None,
        default_source_weight: float = DEFAULT_SOURCE_WEIGHT,
    ) -> None:
        """Initialize the 4-wave orchestrator with injected collaborators."""
        self.backend = backend
        self.store = store
        self.signal_log = signal_log
        self.upper = upper
        self.lower = lower
        self.macro = macro
        self.signal = signal
        self.variants = (
            variants if variants is not None else config.severity.variants_list
        )
        self.replay_config = replay_config or config.backtesting.replay
        self.source_weights = (
            source_weights if source_weights is not None else dict(config.sources)
        )
        self.default_source_weight = float(default_source_weight)
        self.climate_window_hours = float(
            config.hyperparams.lower_path.climate_window_hours
        )
        variant_windows = [
            float(v.get("window_hours", 0.0)) for v in self.variants if v
        ]
        self.upper_window_hours = max(
            variant_windows or [float(config.hyperparams.windows.signal_hours)]
        )

    @classmethod
    def build_default(
        cls,
        *,
        llm_mode: LLMMode = "batch",
        instruments_path: str | Path | None = None,
        feature_store_path: str | Path | None = None,
        signal_log_path: str | Path | None = None,
        batch_dir: str | Path | None = None,
    ) -> "BatchBacktestOrchestrator":
        """Build a production :class:`BatchBacktestOrchestrator` for ``llm_mode``.

        Args:
            llm_mode: ``"batch"`` for OpenAI Batch API (-50% cost) or
                ``"realtime"`` for synchronous real-time OpenAI API calls.
            instruments_path: Optional instruments CSV path override.
            feature_store_path: Optional historical FeatureStore Parquet path.
            signal_log_path: Optional historical SignalLog Parquet path.
            batch_dir: Optional directory for Batch API JSONL manifests/outputs.

        Returns:
            Wired :class:`BatchBacktestOrchestrator`.
        """
        replay_cfg = config.backtesting.replay
        inst_path = Path(instruments_path) if instruments_path is not None else None
        if inst_path is None:
            default_uni = config.paths.historical.universe_instruments
            if default_uni.exists() and default_uni.stat().st_size > 0:
                inst_path = default_uni

        inst_df, valid_tickers, available_instruments = load_instrument_universe(
            inst_path
        )

        # Deterministic helpers only — all LLM transport flows through ``backend``
        upper = UpperPathAnalyzer.__new__(UpperPathAnalyzer)
        upper.instruments_df = inst_df
        upper.valid_tickers = valid_tickers
        upper.available_instruments = available_instruments
        upper._mapping_failures = []

        lower = LowerPathAnalyzer.__new__(LowerPathAnalyzer)
        lower.instrument_path = str(inst_path) if inst_path else None
        lower.group = config.instruments.default_group

        macro = MacroOverlayAnalyzer.__new__(MacroOverlayAnalyzer)
        macro.instruments_df = inst_df
        macro.valid_tickers = valid_tickers
        macro.available_instruments = available_instruments

        store = FeatureStore(
            path=str(feature_store_path or config.paths.historical.feature_store),
            max_window_hours=replay_cfg.retain_window_hours,
        )
        signal_log = SignalLog(
            path=str(signal_log_path or config.paths.historical.signal_log)
        )
        backend = build_llm_backend(
            llm_mode,
            batch_dir=Path(batch_dir) if batch_dir is not None else None,
        )
        return cls(
            backend=backend,
            store=store,
            signal_log=signal_log,
            upper=upper,
            lower=lower,
            macro=macro,
            signal=SignalGenerator.build_default(),
            replay_config=replay_cfg,
        )

    def ingest_historical_articles(
        self,
        articles_df: pd.DataFrame | None = None,
        *,
        articles_path: str | Path | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> int:
        """Populate :attr:`store` via Wave 1 (topics) and Wave 2 (embed + map).

        Args:
            articles_df: Optional pre-loaded historical articles DataFrame.
            articles_path: Parquet path to filtered news (defaults to
                ``config.paths.historical.news_filtered``).
            start_date: Inclusive earliest article date (``YYYY-MM-DD``).
            end_date: Inclusive latest article date (``YYYY-MM-DD``).

        Returns:
            Number of newly cached topic rows persisted into :attr:`store`.
        """
        if articles_df is None:
            src_path = Path(articles_path or config.paths.historical.news_filtered)
            if not src_path.exists():
                raise FileNotFoundError(
                    f"Filtered historical news file not found: {src_path}"
                )
            df = pd.read_parquet(src_path)
        else:
            df = articles_df.copy()

        if df.empty:
            logger.info("Batch ingest: input articles DataFrame is empty.")
            return 0

        df = normalize_source_column(df)
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df = df.dropna(subset=["date", "doc_hash"]).copy()

        if start_date:
            df = df[df["date"] >= pd.to_datetime(start_date, utc=True)]
        if end_date:
            end_cutoff = pd.to_datetime(end_date, utc=True) + pd.Timedelta(days=1)
            df = df[df["date"] < end_cutoff]

        df = df.drop_duplicates(subset=["doc_hash"]).sort_values("date")
        known_hashes = self.store.known_doc_hashes()
        unseen = df[~df["doc_hash"].astype(str).isin(known_hashes)].reset_index(
            drop=True
        )
        if unseen.empty:
            logger.info("Batch ingest: all articles already cached in FeatureStore.")
            return 0

        logger.info(
            f"Batch ingest Wave 1 (topic_extraction): {len(unseen)} unseen article(s)."
        )
        max_chars = int(config.hyperparams.models.max_article_chars)
        article_meta: dict[str, dict[str, Any]] = {}
        topic_prompts: list[tuple[str, str]] = []
        for row in unseen.to_dict(orient="records"):
            doc_hash = str(row["doc_hash"])
            title = str(row.get("title", "")).strip()
            content = str(row.get("content", "")).strip()[:max_chars]
            if not title and not content:
                continue
            article_meta[doc_hash] = {
                "date": row["date"],
                "source_name": row.get("source_name", "unknown"),
            }
            prompt = PROMPTS["topic_extraction"].format(title=title, content=content)
            topic_prompts.append((doc_hash, prompt))

        extracted_map = self.backend.parse_structured_batch(
            topic_prompts,
            ExtractedTopics,
            stage="wave1_topics",
        )

        topic_rows: list[dict[str, Any]] = []
        for doc_hash, _ in topic_prompts:
            extracted = extracted_map.get(doc_hash)
            if extracted is None or not extracted.topics:
                continue
            meta = article_meta[doc_hash]
            for idx, topic in enumerate(extracted.topics):
                topic_rows.append(
                    {
                        "topic_id": _deterministic_topic_id(doc_hash, idx),
                        "doc_hash": doc_hash,
                        "topic_name": topic.name,
                        "topic_description": topic.description,
                        "date": meta["date"],
                        "source_name": meta["source_name"],
                    }
                )

        if not topic_rows:
            logger.info("Batch ingest: Wave 1 produced no market topics.")
            return 0

        topics_df = pd.DataFrame.from_records(topic_rows)
        lower_weights = {
            str(k).strip().lower(): float(v) for k, v in self.source_weights.items()
        }
        norm_sources = (
            topics_df["source_name"].fillna("").astype(str).str.strip().str.lower()
        )
        topics_df["source_weight"] = norm_sources.map(lower_weights).fillna(
            self.default_source_weight
        )
        topics_df["date"] = pd.to_datetime(topics_df["date"], utc=True)

        logger.info(
            f"Batch ingest Wave 2 (embeddings + instrument mapping): "
            f"{len(topics_df)} topic(s)."
        )
        embed_items: list[tuple[str, str]] = []
        map_prompts: list[tuple[str, str]] = []
        for row in topics_df.to_dict(orient="records"):
            tid = str(row["topic_id"])
            t_name = str(row["topic_name"])
            t_desc = str(row["topic_description"])
            embed_items.append((tid, f"{t_name}. {t_desc}"))
            map_prompts.append(
                (
                    tid,
                    PROMPTS["instrument_trends"].format(
                        available_instruments=self.upper.available_instruments,
                        topic_name=t_name,
                        topic_description=t_desc,
                    ),
                )
            )

        embedding_map = self.backend.embed_batch(embed_items, stage="wave2_embeddings")
        mapping_map = self.backend.parse_structured_batch(
            map_prompts,
            InstrumentMapping,
            stage="wave2_impacts",
        )

        embeddings_col: list[list[float] | None] = []
        impacts_col: list[list[dict[str, Any]]] = []
        for tid in topics_df["topic_id"].astype(str):
            embeddings_col.append(embedding_map.get(tid))
            raw_mapping = mapping_map.get(tid)
            valid_impacts: list[dict[str, Any]] = []
            if raw_mapping is not None:
                for item in raw_mapping.impacts:
                    ticker = str(item.ticker).strip()
                    if ticker in self.upper.valid_tickers:
                        valid_impacts.append(
                            {
                                "instrument": ticker,
                                "sentiment": _quantize_sentiment(float(item.sentiment)),
                            }
                        )
            impacts_col.append(valid_impacts)

        topics_df["embedding"] = embeddings_col
        topics_df["impacts"] = impacts_col
        valid_topics = topics_df[
            topics_df["embedding"].map(lambda v: isinstance(v, list) and len(v) > 0)
        ].reset_index(drop=True)

        if valid_topics.empty:
            logger.warning("Batch ingest: no topics retained valid embeddings.")
            return 0

        max_dt = valid_topics["date"].max().to_pydatetime()
        self.store.add(valid_topics, now=max_dt)
        logger.info(
            f"Batch ingest complete: cached {len(valid_topics)} topic(s) into "
            f"{self.store.path}."
        )
        return len(valid_topics)

    def generate_replay_schedule(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        *,
        cached_topics_df: pd.DataFrame | None = None,
    ) -> list[datetime]:
        """Build chronological UTC decision timestamps matching HistoricalReplayer."""
        topics = cached_topics_df if cached_topics_df is not None else self.store.load()
        if topics.empty:
            return []

        start_str = start_date or topics["date"].min().strftime("%Y-%m-%d")
        end_str = end_date or topics["date"].max().strftime("%Y-%m-%d")

        tz_name = str(self.replay_config.decision_timezone or "UTC")
        decision_tz = ZoneInfo(tz_name)
        base_range = pd.date_range(
            start=start_str,
            end=end_str,
            freq=self.replay_config.tick_frequency,
            tz=decision_tz,
        )
        hour_offset = pd.Timedelta(
            hours=int(self.replay_config.decision_hour_utc),
            minutes=int(self.replay_config.decision_minute_utc),
        )
        if self.replay_config.tick_frequency.upper().endswith(("D", "B")):
            tick_index = (base_range.normalize() + hour_offset).tz_convert("UTC")
        else:
            tick_index = base_range.tz_convert("UTC")

        max_lookback = max(self.upper_window_hours, self.climate_window_hours)
        topic_dates = topics["date"].sort_values()

        schedule: list[datetime] = []
        for ts in tick_index:
            if self.replay_config.skip_empty_windows:
                cutoff = ts - pd.Timedelta(hours=max_lookback)
                if not ((topic_dates >= cutoff) & (topic_dates <= ts)).any():
                    continue
            schedule.append(ts.to_pydatetime().astimezone(UTC))
        return schedule

    def replay_ticks(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """Execute Wave 3 (macro trends), Wave 4 (macro overlay), and fusion.

        Args:
            start_date: Earliest replay date (``YYYY-MM-DD``).
            end_date: Latest replay date (``YYYY-MM-DD``).

        Returns:
            Consolidated DataFrame of all signals stored in :attr:`signal_log`.
        """
        cached_topics = self.store.load()
        if cached_topics.empty:
            logger.warning("Batch replay: feature store is empty; run ingest first.")
            return pd.DataFrame()

        schedule = self.generate_replay_schedule(
            start_date=start_date,
            end_date=end_date,
            cached_topics_df=cached_topics,
        )
        if not schedule:
            logger.info("Batch replay: no active tick dates found in timeframe.")
            return self.signal_log.load()

        existing_log = self.signal_log.load()
        completed_times: set[str] = (
            set(existing_log["tick_time"].dropna().astype(str))
            if not existing_log.empty and "tick_time" in existing_log.columns
            else set()
        )
        pending_ticks = [
            sim_now
            for sim_now in schedule
            if sim_now.strftime("%Y-%m-%d %H:%M:%S") not in completed_times
        ]
        if not pending_ticks:
            logger.info("Batch replay: all scheduled ticks are already logged.")
            return existing_log

        max_lookback = max(self.upper_window_hours, self.climate_window_hours)

        # Offline preparation per tick: upper-path variant scores + HDBSCAN clusters
        tick_variant_trends: dict[str, pd.DataFrame] = {}
        cluster_records: dict[str, tuple[str, int, pd.DataFrame, float]] = {}
        cluster_prompts: list[tuple[str, str]] = []

        for sim_now in pending_ticks:
            tick_time = sim_now.strftime("%Y-%m-%d %H:%M:%S")
            full_window = self.store.window(
                max_lookback, sim_now, source_df=cached_topics
            )
            if full_window.empty:
                continue

            upper_cutoff = sim_now - pd.Timedelta(hours=self.upper_window_hours)
            upper_win = full_window[
                (full_window["date"] >= upper_cutoff) & (full_window["date"] <= sim_now)
            ].reset_index(drop=True)
            mapped = FeatureStore.to_instrument_frame(upper_win)
            if mapped.empty:
                continue

            variant_trends = self.upper.score_variants(mapped, self.variants, sim_now)
            if variant_trends.empty:
                continue
            tick_variant_trends[tick_time] = variant_trends

            climate_cutoff = sim_now - pd.Timedelta(hours=self.climate_window_hours)
            climate_topics = full_window[
                (full_window["date"] >= climate_cutoff)
                & (full_window["date"] <= sim_now)
            ].reset_index(drop=True)
            candidates = self.lower.cluster_topics_offline(climate_topics, now=sim_now)
            for cluster_id, group_df, severity in candidates:
                custom_id = f"{tick_time}::cluster_{cluster_id}"
                cluster_records[custom_id] = (tick_time, cluster_id, group_df, severity)
                topics_context = group_df[["topic_name", "topic_description"]].to_dict(
                    orient="records"
                )
                cluster_prompts.append(
                    (
                        custom_id,
                        PROMPTS["global_trends"].format(topics_context=topics_context),
                    )
                )

        # Wave 3: Summarize all macro clusters across all ticks in one batch
        logger.info(
            f"Batch replay Wave 3 (global_trends): {len(cluster_prompts)} cluster(s) "
            f"across {len(tick_variant_trends)} active tick(s)."
        )
        trend_map = self.backend.parse_structured_batch(
            cluster_prompts,
            GlobalTrend,
            stage="wave3_global_trends",
        )

        trends_by_tick: dict[str, list[dict[str, Any]]] = {}
        for custom_id, (
            tick_time,
            cluster_id,
            group_df,
            severity,
        ) in cluster_records.items():
            parsed = trend_map.get(custom_id)
            if parsed is not None:
                title = parsed.title
                description = parsed.description
                direction = parsed.direction.lower()
            else:
                title = "Macro aggregation error"
                description = "Failed to generate summary."
                direction = "neutral"

            trends_by_tick.setdefault(tick_time, []).append(
                {
                    "trend_id": str(uuid.uuid4()),
                    "current_time": tick_time,
                    "first_article_time": str(group_df["date"].min())[:19],
                    "newest_article_time": str(group_df["date"].max())[:19],
                    "cluster_id": int(cluster_id),
                    "title": title,
                    "description": description,
                    "severity": round(severity, 2),
                    "n_topics": int(len(group_df)),
                    "direction": direction,
                    "topic_ids": group_df["topic_id"].tolist(),
                }
            )

        global_trends_by_tick: dict[str, pd.DataFrame] = {
            tick_time: pd.DataFrame.from_records(rows)
            for tick_time, rows in trends_by_tick.items()
        }

        # Wave 4: Resolve per-tick MacroOverlay across all ticks with macro trends
        instrument_block = self.macro._instrument_block()
        overlay_prompts: list[tuple[str, str]] = []
        climate_meta: dict[str, tuple[str, float]] = {}
        for tick_time, gt_df in global_trends_by_tick.items():
            climate = self.macro._climate_summary(gt_df)
            conviction = self.macro._conviction(gt_df)
            climate_meta[tick_time] = (climate, conviction)
            overlay_prompts.append(
                (
                    tick_time,
                    PROMPTS["macro_overlay"].format(
                        climate=climate, instruments=instrument_block
                    ),
                )
            )

        logger.info(
            f"Batch replay Wave 4 (macro_overlay): {len(overlay_prompts)} tick(s)."
        )
        overlay_map = self.backend.parse_structured_batch(
            overlay_prompts,
            _MacroMapping,
            stage="wave4_macro_overlay",
        )

        overlays_by_tick: dict[str, MacroOverlay] = {}
        for tick_time, (climate, conviction) in climate_meta.items():
            parsed_ov = overlay_map.get(tick_time)
            effects: dict[str, dict[str, Any]] = {}
            if parsed_ov is not None:
                for item in parsed_ov.effects:
                    ticker = str(item.ticker).strip()
                    effect = str(item.effect).strip().lower()
                    if ticker in self.macro.valid_tickers and effect in _VALID_EFFECTS:
                        effects[ticker] = {
                            "effect": effect,
                            "strength": max(0.0, min(1.0, float(item.strength))),
                            "rationale": str(item.rationale).strip(),
                        }
            overlays_by_tick[tick_time] = MacroOverlay(
                effects=effects,
                conviction=conviction,
                climate_summary=climate,
            )

        # Deterministic signal fusion & buffered flush to SignalLog
        flush_every = max(1, int(self.replay_config.signal_flush_every))
        ticks_since_flush = 0
        try:
            for sim_now in pending_ticks:
                tick_time = sim_now.strftime("%Y-%m-%d %H:%M:%S")
                variant_trends = tick_variant_trends.get(tick_time)
                if variant_trends is None or variant_trends.empty:
                    continue

                tick_id = str(uuid.uuid4())
                gt_df = global_trends_by_tick.get(tick_time, pd.DataFrame())
                overlay = overlays_by_tick.get(tick_time, MacroOverlay())

                parts: list[pd.DataFrame] = []
                for variant in self.variants:
                    name = variant["name"]
                    rows = variant_trends[variant_trends["variant"] == name]
                    if rows.empty:
                        continue
                    signals = self.signal.generate(
                        rows, gt_df, overlay.effects, now=sim_now
                    )
                    if signals.empty:
                        continue
                    signals = signals.copy()
                    signals["variant"] = name
                    signals["tick_id"] = tick_id
                    signals["tick_time"] = tick_time
                    parts.append(signals)

                if parts:
                    all_signals = pd.concat(parts, ignore_index=True)
                    self.signal_log.append(all_signals, defer_flush=True)
                    ticks_since_flush += 1
                    if ticks_since_flush >= flush_every:
                        self.signal_log.flush()
                        ticks_since_flush = 0
        finally:
            self.signal_log.flush()

        return self.signal_log.load()

    def run_full_pipeline(
        self,
        *,
        articles_df: pd.DataFrame | None = None,
        articles_path: str | Path | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Run all 4 batch waves end-to-end: ingest features then replay ticks."""
        cached_topics = self.ingest_historical_articles(
            articles_df=articles_df,
            articles_path=articles_path,
            start_date=start_date,
            end_date=end_date,
        )
        signals_df = self.replay_ticks(start_date=start_date, end_date=end_date)
        return {
            "cached_topics": cached_topics,
            "signals_df": signals_df,
        }
