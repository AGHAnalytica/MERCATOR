# System Architecture

**MERCATOR** (**M**arket **E**vent **R**adar & **C**lustered **A**I **T**rading **OR**chestrator) is built around a **Dual-Path Financial NLP** architecture with strict separation between company-specific micro events (**Upper Path**) and unsupervised macroeconomic narratives (**Lower Path**), unified by a compute-once Parquet `FeatureStore` and deterministic signal fusion.

---

## 1. High-Level Dual-Path Architecture

```mermaid
flowchart TB
    subgraph Ingestion["1. News Ingestion (Live & Historical)"]
        LIVE["Config-Driven Live Scrapers\nRSSScraper · HTMLHubScraper (gated by source_registry.yaml)"]
        HIST["Historical Archives\nAlpaca News · SEC EDGAR 8-K · HF Multi-Source · Planned: IBKR, GDELT, Tiingo"]
    end

    subgraph Cache["2. Preprocessing & Compute-Once Cache"]
        CLEAN["Text Normalization & SHA-256 Hashing\nclean_data.py / clean_news.py"]
        INGEST["FeatureIngestor\nDeduplicates by doc_hash before any API call"]
        TOPIC["TopicExtractor\nOpenAI Structured Outputs"]
        STORE[("FeatureStore (Parquet)\ntopic_id · doc_hash · embedding · impacts")]
    end

    subgraph Upper["3A. Upper Path (Micro / Instrument-Specific)"]
        MAP["UpperPathAnalyzer.map_topics\n5-Point Quantized Sentiment"]
        SCORE["UpperPathAnalyzer.score_variants\nLLM-Free A/B/n: baseline · dcim · abnormal_volume"]
    end

    subgraph Lower["3B. Lower Path (Macro Climate)"]
        EMB["Batch Embeddings\ntext-embedding-3-small (1536-d)"]
        HDB["LowerPathAnalyzer\nHDBSCAN Clustering + Macro Intensity"]
        OVL["MacroOverlayAnalyzer\n1 Shared LLM Call per Tick (Tailwind / Headwind)"]
    end

    subgraph Fusion["4. Deterministic Signal Fusion & Evaluation"]
        SIG["SignalGenerator\nConfidence Modulation + Macro Veto"]
        LOG[("SignalLog (Parquet)\nAppend-Only Multi-Variant History")]
        EXEC["Live Alerts / Execution"]
        BT["BacktestDataLoader + PyBrokerBacktester\nXfinlink PIT Universe + Yahoo ETFs"]
    end

    LIVE --> CLEAN
    HIST --> CLEAN
    CLEAN --> INGEST
    INGEST --> TOPIC
    TOPIC --> MAP
    TOPIC --> EMB
    MAP --> STORE
    EMB --> STORE

    STORE --> SCORE
    STORE --> HDB
    HDB --> OVL

    SCORE --> SIG
    OVL --> SIG
    HDB --> SIG
    SIG --> LOG
    LOG --> EXEC
    LOG --> BT
```

---

## 2. Core Architectural Invariants

1. **Strict Path Isolation (`upper_path` ↔ `lower_path`)**:
   - `analytica_mercator.upper_path` never imports from `analytica_mercator.lower_path` and vice versa.
   - Both paths share only pure math utilities (`core/severity_models.py`) and `BaseAnalyzer` (`core/base_analyzer.py`), and meet exclusively inside `SignalGenerator` and `TickRunner`.
2. **Compute-Once Feature Caching (`FeatureStore`)**:
   - Expensive LLM calls (topic extraction, topic-to-instrument mapping) and embedding calls run **once per unique article `doc_hash`** inside `FeatureIngestor`.
   - Every 15-minute evaluation tick scores **all 6 configured severity variants** from `configs/severity.yaml` with **zero** additional upper-path LLM calls (`UpperPathAnalyzer.score_variants`).
3. **100% Live / Backtest Parity**:
   - `HistoricalReplayer` executes the exact same `FeatureIngestor`, `TickRunner`, `UpperPathAnalyzer`, `LowerPathAnalyzer`, `MacroOverlayAnalyzer`, and `SignalGenerator` classes used in `main.py`, disabling the 36-hour live pruning window (`retain_window_hours = 1,000,000`) and passing historical `now` timestamps to guarantee zero look-ahead bias.
4. **Configuration as Typed Single Source of Truth**:
   - All paths, model parameters, instruments, publisher weights, severity variants, and backtest settings live in `configs/*.yaml` and are validated at load time via Pydantic (`from analytica_mercator.config import config`).

---

## 3. Live 15-Minute Tick Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Main as main.py
    participant Scrapers as scrape_runner
    participant Ingestor as FeatureIngestor
    participant Store as FeatureStore (Parquet)
    participant Tick as TickRunner
    participant Upper as UpperPathAnalyzer
    participant Lower as LowerPath + MacroOverlay
    participant Signal as SignalGenerator
    participant Log as SignalLog (Parquet)

    Main->>Scrapers: run_real_scrapers()
    Scrapers-->>Main: New deduplicated articles DataFrame
    Main->>Main: Persist latest_articles.parquet
    Main->>Ingestor: ingest(articles_df)
    Ingestor->>Store: known_doc_hashes()
    Note over Ingestor: Filter out already-cached doc_hashes
    Ingestor->>Ingestor: TopicExtractor + Embeddings + UpperPath.map_topics
    Ingestor->>Store: add(enriched_topics, prune > 36h)

    Main->>Tick: run(now=UTC)
    Tick->>Store: window(max(upper_window, climate_window))
    Store-->>Tick: In-window cached topics
    Tick->>Upper: score_variants(mapped_impacts, variants, now)
    Upper-->>Tick: Per-(variant, instrument) severities (0 LLM calls)
    Tick->>Lower: HDBSCAN clustering + 1 MacroOverlay LLM call
    Lower-->>Tick: Shared global_trends + MacroOverlay
    loop For each severity variant in configs/severity.yaml
        Tick->>Signal: generate(variant_rows, global_trends, overlay.effects)
        Signal-->>Tick: UP / DOWN / NEUTRAL + confidence + rationale
    end
    Tick->>Log: append(all_variant_signals)
```

---

## 4. Historical Replay & Survivorship-Free Backtesting Flow

```mermaid
flowchart LR
    RAW["Raw Historical News\nHive Parquet (year/month)"] --> FILTER["clean_news.py\nSpam · Length · Ticker/Macro · SHA-256 Dedup"]
    FILTER --> CORPUS["Filtered News Corpus\nParquet"]
    CORPUS --> REPLAY["HistoricalReplayer\nCheckpointed Batch Ingest + Chronological Tick Replay"]
    REPLAY --> HFS[("Historical FeatureStore\nUnpruned Cache")]
    HFS --> REPLAY
    REPLAY --> HSL[("Historical SignalLog\nAll A/B/n Variants")]

    XFL["Xfinlink PIT Cache\nIndex Rosters · Events · Equity OHLCV (incl. delisted)"] --> LOADER["BacktestDataLoader\nAdj-Close Scaling + PIT in_index Flag"]
    YF["Yahoo Finance Cache\n27 Macro & Sector ETFs"] --> LOADER
    HSL --> LOADER

    LOADER --> PYB["PyBrokerBacktester\nT+1 Execution · Confidence Sizing · Time-Stop"]
    PYB --> OUT["Backtest Parquet Outputs\nvariant_metrics · portfolio_equity · trades · orders"]
```

---

## 5. Package & Module Map

| Package / Module | Responsibility |
| :--- | :--- |
| `analytica_mercator.config` | Pydantic-validated YAML config singleton (`paths`, `hyperparams`, `instruments`, `severity`, `sources`, `backtesting`). |
| `analytica_mercator.core` | `BaseAnalyzer` (OpenAI Structured Outputs + Tenacity backoff + `_parallel_map`), pure `severity_models`, `parquet_io`, `logging_config`. |
| `analytica_mercator.scraping` | `BaseScraper` (RFC 9309 `robots.txt`, `Crawl-delay`, `aiohttp` async fetch, Parquet URL/hash dedup), config-driven `RSSScraper` & `HTMLHubScraper` engines, and custom/API subclasses orchestrated by `scrape_runner.py`. |
| `analytica_mercator.preprocessing` | Text/HTML cleaning (`clean_data.py`), LLM event extraction (`TopicExtractor`), rolling Parquet cache (`FeatureStore`), and once-per-article orchestration (`FeatureIngestor`). |
| `analytica_mercator.prompts` | Centralized system prompt templates (`topic_extraction`, `instrument_trends`, `instrument_summary`, `global_trends`, `macro_overlay`). |
| `analytica_mercator.upper_path` | `UpperPathAnalyzer` — LLM topic-to-instrument mapping (5-point sentiment) and deterministic multi-variant scoring (`score_variants`). |
| `analytica_mercator.lower_path` | `LowerPathAnalyzer` (batch embeddings + HDBSCAN + macro cluster summaries) and `MacroOverlayAnalyzer` (per-instrument tailwind/headwind mapping). |
| `analytica_mercator.signal` | `SignalGenerator` (deterministic fusion + confidence modulation + macro veto) and `SignalLog` (append-only Parquet evaluation dataset). |
| `analytica_mercator.tick` | `TickRunner` — single-tick orchestrator evaluating all variants against one shared cached window and one shared macro climate. |
| `analytica_mercator.backtesting` | Historical fetchers (`alpaca_news.py`, `xfinlink_client.py`, `price_fetcher.py`), `clean_news.py`, `HistoricalReplayer`, `BacktestDataLoader` (PIT guard), and `PyBrokerBacktester`. |

---

## 6. Configuration Files (`configs/`)

| File | Schema Class | Controls |
| :--- | :--- | :--- |
| [`configs/paths.yaml`](../../configs/paths.yaml) | `Paths` | All repository-relative filesystem paths for caches, logs, historical data, and reports. |
| [`configs/hyperparameters.yaml`](../../configs/hyperparameters.yaml) | `Hyperparams` | OpenAI model names, concurrency/retry bounds, scraper feeds & thresholds, HDBSCAN/macro parameters, default DCIM parameters, lookback windows, and signal fusion / macro veto thresholds. |
| [`configs/instruments.yaml`](../../configs/instruments.yaml) | `InstrumentsConfig` | Deduplicated registry of 98 real US tickers: 10 `"sample"` ⊂ 71 `"large"` S&P 500 equities + 27 `"macro_etf"` proxies. |
| [`configs/severity.yaml`](../../configs/severity.yaml) | `Severity` | Discriminated-union registry of all 6 A/B/n severity variants evaluated on every tick. |
| [`configs/sources.yaml`](../../configs/sources.yaml) | `dict[str, float]` | Publisher credibility weights $w \in [0, 1]$ scaling article impact across upper and lower severity models. |
| [`configs/backtesting.yaml`](../../configs/backtesting.yaml) | `BacktestingConfig` | Synchronized date range, Alpaca & Xfinlink ingestion parameters, pre-LLM filtering thresholds, PyBroker strategy settings, and historical replay schedule. |
