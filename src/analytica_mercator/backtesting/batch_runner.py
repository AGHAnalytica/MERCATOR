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
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from analytica_mercator.backtesting.data.clean_news import extract_explicit_tickers
from analytica_mercator.config import config
from analytica_mercator.config._backtesting import HistoricalReplayConfig
from analytica_mercator.core.base_analyzer import load_instrument_universe
from analytica_mercator.core.llm_backend import (
    LLMBackend,
    LLMMode,
    RealtimeLLMBackend,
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
from analytica_mercator.preprocessing.topic import (
    ExtractedTopics,
    ExtractedTopicsWithImpacts,
)
from analytica_mercator.prompts import SYSTEM_PROMPTS, USER_PROMPTS
from analytica_mercator.signal.signal_generator import SignalGenerator
from analytica_mercator.signal.signal_log import SignalLog
from analytica_mercator.upper_path.models import InstrumentMapping, _quantize_sentiment
from analytica_mercator.upper_path.upper_path_analyzer import UpperPathAnalyzer

logger = logging.getLogger(__name__)

_SHORTLIST_THRESHOLD = 40
_OVERLAY_CHUNK_SIZE = 25
_CORP_SUFFIX_RE = re.compile(
    r"\b(?:inc\.?|corp\.?|corporation|co\.?|company|ltd\.?|limited|plc|llc|lp|"
    r"holdings?|group|class\s+[a-z]|common\s+stock|ordinary\s+shares|"
    r"technologies|international|enterprises|industries)\b",
    re.IGNORECASE,
)
_PUNCT_WS_RE = re.compile(r"[^a-z0-9\s]+")
_GENERIC_COMPANY_NAMES = frozenset(
    {
        "american",
        "united",
        "general",
        "national",
        "global",
        "first",
        "capital",
        "energy",
        "health",
        "financial",
        "services",
        "markets",
        "digital",
        "partners",
        "systems",
        "solutions",
        "power",
        "resources",
        "communications",
        "networks",
        "southern",
        "northern",
        "western",
        "eastern",
        "pacific",
        "atlantic",
        "public",
        "citizens",
        "discover",
        "target",
        "block",
        "match",
        "pool",
        "fox",
        "ball",
        "snap",
        "visa",
    }
)


def _deterministic_topic_id(doc_hash: str, topic_index: int) -> str:
    """Build a stable UUID5 topic identifier for idempotent batch resumes."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_hash}::{topic_index}"))


def _build_company_name_matcher(
    available_instruments: dict[str, str],
) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    """Compile a single word-boundary regex mapping normalized company names to
    tickers.
    """
    name_to_ticker: dict[str, str] = {}
    for ticker, raw_name in available_instruments.items():
        if not raw_name:
            continue
        cleaned = _CORP_SUFFIX_RE.sub(" ", raw_name)
        cleaned = _PUNCT_WS_RE.sub(" ", cleaned.lower())
        cleaned = " ".join(cleaned.split())
        if len(cleaned) < 4 or cleaned in _GENERIC_COMPANY_NAMES:
            continue
        name_to_ticker.setdefault(cleaned, ticker)

    if not name_to_ticker:
        return None, {}

    ordered = sorted(name_to_ticker.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(name) for name in ordered) + r")\b",
        re.IGNORECASE,
    )
    return pattern, name_to_ticker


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
        self._macro_etf_tickers: list[str] = [
            t
            for t in config.instruments.get_tickers(group="macro_etf")
            if t in self.upper.valid_tickers
        ]
        self._company_name_re, self._name_to_ticker = _build_company_name_matcher(
            self.upper.available_instruments
        )

    def _empty_hashes_path(self) -> Path:
        """Sibling ledger recording ``doc_hash`` values that produced zero topics."""
        store_path = Path(self.store.path)
        return store_path.with_suffix(store_path.suffix + ".empty_hashes.txt")

    def _load_empty_doc_hashes(self) -> set[str]:
        """Load previously processed zero-topic article hashes to avoid re-billing."""
        path = self._empty_hashes_path()
        if not path.exists():
            return set()
        return {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    def _record_empty_doc_hashes(self, new_hashes: set[str]) -> None:
        """Persist newly observed zero-topic article hashes."""
        if not new_hashes:
            return
        merged = self._load_empty_doc_hashes() | new_hashes
        path = self._empty_hashes_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(sorted(merged)) + "\n", encoding="utf-8")

    def _select_candidate_instruments(
        self,
        title: str,
        content: str,
        *,
        provider: str = "",
    ) -> str:
        """Build a compact candidate ticker list for one article or topic.

        For small universes (<= 40 tickers), includes all available instruments.
        For full S&P 500 universes (~500–830 tickers), shortlists explicitly
        mentioned tickers, company-name matches, and macro proxy ETFs to cut
        prompt tokens by ~90% without losing target coverage.
        """
        avail = self.upper.available_instruments
        if len(avail) <= _SHORTLIST_THRESHOLD:
            selected = sorted(avail.keys())
        else:
            candidates: set[str] = set(self._macro_etf_tickers)
            explicit = extract_explicit_tickers(title) | extract_explicit_tickers(
                content
            )
            candidates.update(explicit & self.upper.valid_tickers)

            if title:
                first_tok = title.split()[0].strip("()[]{}:,;.").upper()
                if first_tok in self.upper.valid_tickers and (
                    provider == "sec_edgar" or "form 8-k" in title.lower()
                ):
                    candidates.add(first_tok)

            if self._company_name_re is not None:
                scan_text = f"{title} {content[:4000]}"
                for match in self._company_name_re.finditer(scan_text):
                    matched_ticker = self._name_to_ticker.get(match.group(0).lower())
                    if matched_ticker:
                        candidates.add(matched_ticker)

            selected = sorted(t for t in candidates if t in avail)
            if not selected:
                return (
                    "(No specific equity tickers matched — treat as broad macro "
                    "and leave impacts empty unless directly applicable)"
                )

        return "\n".join(f"- {ticker}: {avail[ticker]}" for ticker in selected)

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
        known_hashes = self.store.known_doc_hashes() | self._load_empty_doc_hashes()
        unseen = df[~df["doc_hash"].astype(str).isin(known_hashes)].reset_index(
            drop=True
        )
        if unseen.empty:
            logger.info("Batch ingest: all articles already cached in FeatureStore.")
            return 0

        if isinstance(self.backend, RealtimeLLMBackend):
            chunk_size = max(1, int(self.replay_config.ingest_batch_size))
            total_cached = 0
            total_unseen = len(unseen)
            for start_idx in range(0, total_unseen, chunk_size):
                end_idx = min(start_idx + chunk_size, total_unseen)
                logger.info(
                    f"Realtime ingest checkpoint [{start_idx + 1}..{end_idx}/"
                    f"{total_unseen}]..."
                )
                total_cached += self._ingest_unseen_chunk(
                    unseen.iloc[start_idx:end_idx].reset_index(drop=True)
                )
            return total_cached

        return self._ingest_unseen_chunk(unseen)

    def _ingest_unseen_chunk(self, unseen: pd.DataFrame) -> int:
        """Process one batch of unseen articles into :attr:`store`."""
        max_chars = int(config.hyperparams.models.max_article_chars)
        single_pass = bool(self.replay_config.single_pass_extraction)
        article_meta: dict[str, dict[str, Any]] = {}
        prompts: list[tuple[str, str]] = []
        candidate_blocks: dict[str, str] = {}

        for row in unseen.to_dict(orient="records"):
            doc_hash = str(row["doc_hash"])
            title = str(row.get("title", "")).strip()
            content = str(row.get("content", "")).strip()[:max_chars]
            if not title and not content:
                continue
            provider = str(row.get("provider", "")).strip().lower()
            article_meta[doc_hash] = {
                "date": row["date"],
                "source_name": row.get("source_name", "unknown"),
            }
            cand_block = self._select_candidate_instruments(
                title, content, provider=provider
            )
            candidate_blocks[doc_hash] = cand_block
            if single_pass:
                prompts.append(
                    (
                        doc_hash,
                        USER_PROMPTS["single_pass_extraction"].format(
                            available_instruments=cand_block,
                            title=title,
                            content=content,
                        ),
                    )
                )
            else:
                prompts.append(
                    (
                        doc_hash,
                        USER_PROMPTS["topic_extraction"].format(
                            title=title, content=content
                        ),
                    )
                )

        topic_rows: list[dict[str, Any]] = []
        single_pass_impacts: dict[str, list[dict[str, Any]]] = {}
        empty_hashes: set[str] = set()

        if single_pass:
            logger.info(
                f"Batch ingest Wave 1 (single-pass topics + impacts): "
                f"{len(prompts)} unseen article(s)."
            )
            sp_map = self.backend.parse_structured_batch(
                prompts,
                ExtractedTopicsWithImpacts,
                stage="wave1_single_pass",
                system_prompt=SYSTEM_PROMPTS["single_pass_extraction"],
            )
            for doc_hash, _ in prompts:
                extracted_sp = sp_map.get(doc_hash)
                if extracted_sp is None:
                    continue
                if not extracted_sp.topics:
                    empty_hashes.add(doc_hash)
                    continue
                meta = article_meta[doc_hash]
                for idx, sp_topic in enumerate(extracted_sp.topics):
                    tid = _deterministic_topic_id(doc_hash, idx)
                    topic_rows.append(
                        {
                            "topic_id": tid,
                            "doc_hash": doc_hash,
                            "topic_name": sp_topic.name,
                            "topic_description": sp_topic.description,
                            "date": meta["date"],
                            "source_name": meta["source_name"],
                        }
                    )
                    valid_impacts: list[dict[str, Any]] = []
                    for sp_item in sp_topic.impacts:
                        ticker = str(sp_item.ticker).strip()
                        if ticker in self.upper.valid_tickers:
                            valid_impacts.append(
                                {
                                    "instrument": ticker,
                                    "sentiment": _quantize_sentiment(
                                        float(sp_item.sentiment)
                                    ),
                                }
                            )
                    single_pass_impacts[tid] = valid_impacts
        else:
            logger.info(
                f"Batch ingest Wave 1 (topic_extraction): "
                f"{len(prompts)} unseen article(s)."
            )
            extracted_map = self.backend.parse_structured_batch(
                prompts,
                ExtractedTopics,
                stage="wave1_topics",
                system_prompt=SYSTEM_PROMPTS["topic_extraction"],
            )
            for doc_hash, _ in prompts:
                extracted = extracted_map.get(doc_hash)
                if extracted is None:
                    continue
                if not extracted.topics:
                    empty_hashes.add(doc_hash)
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

        self._record_empty_doc_hashes(empty_hashes)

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

        embed_items: list[tuple[str, str]] = []
        map_prompts: list[tuple[str, str]] = []
        for row in topics_df.to_dict(orient="records"):
            tid = str(row["topic_id"])
            t_name = str(row["topic_name"])
            t_desc = str(row["topic_description"])
            embed_items.append((tid, f"{t_name}. {t_desc}"))
            if not single_pass:
                cand_block = candidate_blocks.get(str(row["doc_hash"]), "")
                map_prompts.append(
                    (
                        tid,
                        USER_PROMPTS["instrument_trends"].format(
                            available_instruments=cand_block,
                            topic_name=t_name,
                            topic_description=t_desc,
                        ),
                    )
                )

        if single_pass:
            logger.info(
                f"Batch ingest Wave 2 (embeddings only): {len(topics_df)} topic(s)."
            )
            embedding_map = self.backend.embed_batch(
                embed_items, stage="wave2_embeddings"
            )
            impacts_col: list[list[dict[str, Any]]] = [
                single_pass_impacts.get(tid, [])
                for tid in topics_df["topic_id"].astype(str)
            ]
        else:
            logger.info(
                f"Batch ingest Wave 2 (embeddings + instrument mapping): "
                f"{len(topics_df)} topic(s)."
            )
            embedding_map = self.backend.embed_batch(
                embed_items, stage="wave2_embeddings"
            )
            mapping_map = self.backend.parse_structured_batch(
                map_prompts,
                InstrumentMapping,
                stage="wave2_impacts",
                system_prompt=SYSTEM_PROMPTS["instrument_trends"],
            )
            impacts_col = []
            for tid in topics_df["topic_id"].astype(str):
                raw_mapping = mapping_map.get(tid)
                valid_impacts_two_pass: list[dict[str, Any]] = []
                if raw_mapping is not None:
                    for item in raw_mapping.impacts:
                        ticker = str(item.ticker).strip()
                        if ticker in self.upper.valid_tickers:
                            valid_impacts_two_pass.append(
                                {
                                    "instrument": ticker,
                                    "sentiment": _quantize_sentiment(
                                        float(item.sentiment)
                                    ),
                                }
                            )
                impacts_col.append(valid_impacts_two_pass)

        embeddings_col: list[list[float] | None] = [
            embedding_map.get(tid) for tid in topics_df["topic_id"].astype(str)
        ]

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
                        USER_PROMPTS["global_trends"].format(
                            topics_context=topics_context
                        ),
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
            system_prompt=SYSTEM_PROMPTS["global_trends"],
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

        # Wave 4: Resolve per-tick MacroOverlay strictly for active instruments in
        # bounded chunks so structured JSON output stays well inside model context
        # limits (critical for 4k-context local Ollama and large earnings-day rosters).
        overlay_prompts: list[tuple[str, str]] = []
        overlay_chunk_keys: dict[str, list[str]] = {}
        climate_meta: dict[str, tuple[str, float]] = {}
        for tick_time, gt_df in global_trends_by_tick.items():
            variant_trends = tick_variant_trends.get(tick_time)
            if variant_trends is None or variant_trends.empty:
                continue
            active_tickers = [
                ticker
                for ticker in sorted(
                    variant_trends["instrument"].dropna().astype(str).unique().tolist()
                )
                if ticker in self.macro.available_instruments
            ]
            if not active_tickers:
                continue
            climate = self.macro._climate_summary(gt_df)
            conviction = self.macro._conviction(gt_df)
            climate_meta[tick_time] = (climate, conviction)
            chunk_keys: list[str] = []
            for chunk_idx, start in enumerate(
                range(0, len(active_tickers), _OVERLAY_CHUNK_SIZE)
            ):
                chunk_tickers = active_tickers[start : start + _OVERLAY_CHUNK_SIZE]
                instrument_block = self.macro._instrument_block(chunk_tickers)
                if not instrument_block:
                    continue
                chunk_key = f"{tick_time}::chunk_{chunk_idx}"
                chunk_keys.append(chunk_key)
                overlay_prompts.append(
                    (
                        chunk_key,
                        USER_PROMPTS["macro_overlay"].format(
                            climate=climate, instruments=instrument_block
                        ),
                    )
                )
            if chunk_keys:
                overlay_chunk_keys[tick_time] = chunk_keys

        logger.info(
            f"Batch replay Wave 4 (macro_overlay): {len(overlay_prompts)} chunk(s) "
            f"across {len(overlay_chunk_keys)} tick(s)."
        )
        overlay_map = self.backend.parse_structured_batch(
            overlay_prompts,
            _MacroMapping,
            stage="wave4_macro_overlay",
            system_prompt=SYSTEM_PROMPTS["macro_overlay"],
        )

        overlays_by_tick: dict[str, MacroOverlay] = {}
        for tick_time, (climate, conviction) in climate_meta.items():
            effects: dict[str, dict[str, Any]] = {}
            for chunk_key in overlay_chunk_keys.get(tick_time, []):
                parsed_ov = overlay_map.get(chunk_key)
                if parsed_ov is None:
                    continue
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
