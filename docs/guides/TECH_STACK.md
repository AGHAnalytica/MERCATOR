# Technology Stack, APIs & Data Providers

This document summarizes MERCATOR's Python runtime, core libraries, external APIs, data providers, and environment configuration.

---

## 1. Core Technology Stack

| Layer | Technologies | Role in MERCATOR |
| :--- | :--- | :--- |
| **Language & Packaging** | Python `>= 3.11.5`, `uv`, `hatchling` | Fast dependency resolution (`uv.lock`), isolated `.venv`, editable package install (`analytica-mercator`). |
| **Validation & Config** | `pydantic >= 2.6`, `pyyaml`, `python-dotenv` | Strict typed validation of all `configs/*.yaml` files and structured LLM output schemas. |
| **LLM & Embeddings** | `openai` (`gpt-5-nano`, `text-embedding-3-small`), `tenacity` | Structured JSON outputs (`beta.chat.completions.parse`), batch embeddings, exponential backoff on transient HTTP 429 limits (fail-fast on billing exhaustion). |
| **Clustering & ML** | `scikit-learn` (`HDBSCAN`), `numpy`, `scipy` | Unsupervised Euclidean density clustering of topic embeddings into macroeconomic narratives. |
| **Data & Storage** | `pandas >= 3.0`, `pyarrow >= 24.0` | Vectorized analytics and Hive-partitioned / rolling Parquet persistence (`FeatureStore`, `SignalLog`, backtest tables). |
| **Web & RSS Scraping** | `aiohttp`, `requests`, `trafilatura`, `beautifulsoup4`, `dateparser`, `pytz` | Async concurrent HTML fetching, RFC 9309 `robots.txt` + `Crawl-delay` enforcement, boilerplate-free text extraction, UTC timestamp normalization. |
| **Backtesting Engine** | `lib-pybroker >= 2.0`, `numba`, `xfinlink >= 0.13` (`1.0.0`), `yfinance` | Event-driven portfolio simulation, PIT survivorship-free index rosters & OHLCV bars, bootstrap Sharpe/Profit Factor confidence intervals. |
| **Observability** | `structlog`, Python `logging` | Structured console logging and UTC daily rotating files (`logs/YYYY-MM-DD.log`). |
| **Quality, CI & Docs** | `ruff`, `mypy` (`strict`), `pytest`, `pytest-cov`, `pytest-asyncio`, `sphinx`, GitHub Actions, CodeQL, Dependabot | Formatting/linting (88-char line length), 100% offline deterministic unit test suite (`>= 80%` branch coverage), automated API reference HTML docs. |

---

## 2. Active APIs & Data Providers

| Provider | Type | Auth Env Var(s) | Used By | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI API** | LLM & Embeddings | `OPENAI_API_KEY` | `TopicExtractor`, `UpperPathAnalyzer`, `LowerPathAnalyzer`, `MacroOverlayAnalyzer` | Event extraction, 5-point instrument sentiment mapping, macro cluster synthesis, climate overlay, and 1536-d topic embeddings. |
| **Live News Feeds (config-driven)** | RSS / HTML | None (`source_registry.yaml` & `robots.txt` enforced) | Config-driven `RSSScraper`, `HTMLHubScraper`, and custom `BaseScraper` subclasses | Real-time financial & macro news ingestion every 15 minutes (`run_real_scrapers`); only `allowed` registry domains are fetched. |
| **Alpaca News API** | Historical REST API | `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY` | `AlpacaNewsFetcher` | Paginated historical news streaming into Hive-partitioned Parquet (`year=YYYY/month=M`). |
| **SEC EDGAR Form 8-K** | Historical REST API | `SEC_USER_AGENT` | `SecEdgarFetcher`, `scripts/fetch_sec_edgar_8k.py` | Official SEC Form 8-K material corporate event filings & Exhibit 99 press releases stored in Hive-partitioned Parquet (`sec_edgar`). |
| **Hugging Face News (`datasets`)** | Historical Dataset | None (optional `[backtest]` extra) | `hf_news`, `scripts/download_hf_financial_news.py` | Multi-source historical financial news (`idleengine/financial-news-multisource`) streamed into Hive-partitioned Parquet (`hf_multisource`; pending registry review). |
| **Xfinlink SDK** | Point-in-Time Market & SEC Data | `XFINLINK_API_KEY` | `XfinlinkClient`, `scripts/dump_xfinlink_data.py`, `BacktestDataLoader` | Survivorship-free S&P 500 / NDX 100 / DJIA constituent histories, addition/removal events, split-adjusted daily OHLCV (including delisted equities), SEC XBRL as-reported fundamentals, valuation metrics, Form 4 insiders, and 13F holdings. |
| **Yahoo Finance (`yfinance`)** | Historical ETF Prices | None (optional `[backtest]` extra) | `YahooPriceFetcher`, `BacktestDataLoader` | Fallback daily OHLCV cache for the 27 macroeconomic, commodity, bond, sector, and volatility ETFs (`"macro_etf"` group). |

---

## 3. Environment Variables (`.env`)

Copy [`.env.example`](../../.env.example) to `.env` in the repository root:

| Variable | Required For | Description |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | Live ticks, topic extraction, historical replay | OpenAI API secret key (`gpt-5-nano`, `text-embedding-3-small`). Not needed for offline unit tests (`pytest`). |
| `ALPACA_API_KEY_ID` | Historical Alpaca news download | Alpaca Market Data API key ID. |
| `ALPACA_API_SECRET_KEY` | Historical Alpaca news download | Alpaca Market Data API secret key. |
| `XFINLINK_API_KEY` | Full-history PIT market/SEC dumps | Xfinlink API key for `scripts/dump_xfinlink_data.py`. |
| `KAGGLE_API_TOKEN` | Optional dataset downloads | Kaggle API token for external research datasets. |
| `SEC_USER_AGENT` | Historical SEC EDGAR 8-K download | Declared contact header (`"Org Name email@domain"`) required by SEC fair-access policy. |
