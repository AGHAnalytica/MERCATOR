# References, News Sources & Research Foundations

This document catalogs MERCATOR's live and historical news sources, publisher credibility weights, instrument universe composition, and the quantitative finance / NLP literature underpinning the pipeline.

---

## 1. Live News Sources & Publisher Credibility Weights

Credibility weights `w ∈ [0, 1]` in [`configs/sources.yaml`](../../configs/sources.yaml) scale article impact in both Upper Path severity models (`baseline`, `dcim`, `abnormal_volume`) and Lower Path macro intensity (`decayed_weighted`). Unknown or unconfigured publishers default conservatively to `0.5`.

| Publisher | Credibility Weight | Live Scraper | Ingestion Mode | Notes |
| :--- | :---: | :--- | :--- | :--- |
| **SEC EDGAR** | `1.00` | Historical (`SecEdgarFetcher`) | Official REST API | Form 8-K material events & Exhibit 99 press releases (`allowed` in `source_registry.yaml`) |
| **Bloomberg** | `1.00` | — | Weight table / wire | Institutional benchmark weight |
| **Reuters** | `0.95` | Planned (GDELT / sitemap) | Historical / wire | Global wire agency |
| **Wall Street Journal** | `0.90` | — | Weight table | Tier-1 US financial press |
| **Financial Times** | `0.90` | — | Weight table | Tier-1 global financial press |
| **AP News** | `0.90` | `HTMLHubScraper` (`apnews`) | HTML Hub + Full Article | Business & Climate hubs; `robots.txt` enforced |
| **BBC** | `0.85` | `RSSScraper` (`bbc`) | RSS + Full Article | Business & Science/Environment; excludes `/av/` & `/sounds` |
| **PAP Biznes** | `0.85` | `RSSScraper` (`pap_biznes`) | RSS Feed-Only | Polish GPW wire; feed-only due to bot protection |
| **CNBC** | `0.80` | `RSSScraper` (`cnbc`) | RSS + Full Article | Top & Finance feeds; skips paywalled `/pro/` links |
| **Benzinga** | `0.75` | Historical (`AlpacaNewsFetcher`) | REST API | Primary publisher in Alpaca Historical News |
| **Bankier.pl** | `0.70` | `RSSScraper` (`bankier`) | RSS + Full Article | Polish news & GPW feeds; query-string canonicalization |
| **MarketWatch** | `0.70` | `RSSScraper` (`marketwatch`) | RSS Feed-Only | Dow Jones Top Stories / MarketPulse / Realtime Headlines |
| **Yahoo Finance** | `0.60` | — | Weight table | Retail financial news aggregator |
| **Seeking Alpha** | `0.40` | — | Weight table | Opinion / retail commentary |
| **Motley Fool** | `0.30` | — | Weight table | Retail investment commentary |

All live scrapers inherit from `BaseScraper`, enforcing **`configs/source_registry.yaml`** allow-listing (`status: allowed` required), **RFC 9309 `robots.txt`** rules, per-domain `Crawl-delay` throttling, explicit identifying `User-Agent` headers, and O(1) URL + SHA-256 content deduplication.

---

## 2. Historical Data & Market Reference Sources

| Dataset | Source | Coverage | Role |
| :--- | :--- | :--- | :--- |
| **Historical Financial News** | Alpaca Market Data API (`v1beta1/news`) | 2010–2025 (configured backtest window: `2020-01-01` to `2025-12-31`) | Hive-partitioned raw archive (`news/raw/alpaca`) filtered into high-signal corpus (`clean_news.py`). |
| **SEC EDGAR Form 8-K Filings** | SEC EDGAR Submissions & Archives API (`sec_edgar.py`) | Backtest universe (`2020-01-01` to `2025-12-31`) | Material corporate events (Items 1.01, 1.02, 2.02, 4.02 + Exhibit 99) stored under `news/raw/sec_edgar`. |
| **Hugging Face Multi-Source News** | `idleengine/financial-news-multisource` (`hf_news.py`) | Multi-publisher historical corpus | Streamed & deduplicated into `news/raw/hf_multisource` (`source_registry.yaml` review pending). |
| **PIT Equity Prices & Index Rosters** | Xfinlink SDK (`xfinlink`) | S&P 500, Nasdaq-100, DJIA (`2015-01-01`+, incl. delisted stocks) | Survivorship-bias-free constituent intervals (`added_date`, `removed_date`), split-adjusted OHLCV, as-reported SEC XBRL fundamentals, valuation ratios, Form 4 insiders, Form 13F holdings. |
| **Macro & Sector ETF Benchmarks** | Yahoo Finance (`yfinance`) | 27 US liquid ETFs (`2020-01-01` to `2025-12-31`) | Broad equity, Treasury bond, commodity, sector, and VIX proxy prices. |
| **Planned Historical News Expansion** | IBKR (3 feeds), GDELT & XML Sitemaps, Tiingo News API | Multi-publisher US & global coverage | Expands cross-publisher consensus (DCIM Phase 3) and material corporate event coverage. |

---

## 3. Tracked Instrument Universe (`configs/instruments.yaml`)

MERCATOR maintains **98 unique, real, exchange-traded US symbols** with zero synthetic placeholders:

- **`"sample"` (10 flagship S&P 500 equities)**: `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `JPM`, `XOM`, `JNJ`, `WMT` — fast default runs and smoke tests.
- **`"large"` (71 S&P 500 equities, superset of `"sample"`)**: 100% survivorship-verified in Xfinlink across Tech, Financials, Energy, Healthcare, Consumer, Industrials, and Telecom for `UpperPathAnalyzer` and `PyBrokerBacktester`.
- **`"macro_etf"` (27 liquid US ETFs, disjoint from equity groups)**:
  - *Equity Benchmarks (9)*: `SPY`, `QQQ`, `DIA`, `IWM`, `EFA`, `EEM`, `FXI`, `EWJ`, `VGK`
  - *Fixed Income (5)*: `TLT`, `IEF`, `LQD`, `HYG`, `BND`
  - *Commodities (5)*: `GLD`, `SLV`, `USO`, `DBC`, `DBA`
  - *Sectors (6)*: `XLF`, `XLE`, `XLK`, `XLV`, `XRT`, `VNQ`
  - *Volatility (2)*: `VXX`, `VIXY`

---

## 4. Academic & Quantitative Finance References

MERCATOR's mathematical design and backtesting methodology draw on the following literature:

1. **Slow Information Diffusion & News Momentum**:
   - Hong, H., & Stein, J. C. (1999). *A Unified Theory of Underreaction, Momentum Trading, and Overreaction in Asset Markets*. The Journal of Finance, 54(6), 2143–2184. — Motivates MERCATOR's 12–24h DCIM decay windows and 1–3 bar (`holding_period_bars = 2`) holding horizon.
2. **News Sentiment, Media Coverage & Abnormal Attention**:
   - Tetlock, P. C. (2007). *Giving Content to Investor Sentiment: The Role of Media in the Stock Market*. The Journal of Finance, 62(3), 1139–1168.
   - Barber, B. M., & Odean, T. (2008). *All That Glitters: The Effect of Attention and News on the Buying Behavior of Individual and Institutional Investors*. Review of Financial Studies, 21(2), 785–818. — Motivates the `abnormal_volume` severity benchmark and DCIM echo-chamber / velocity adjustments.
3. **Financial Domain Sentiment Modeling**:
   - Loughran, T., & McDonald, B. (2011). *When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks*. The Journal of Finance, 66(1), 35–65. — Motivates domain-specific financial prompting and discrete 5-point impact quantization.
4. **Density-Based Semantic Clustering (Lower Path)**:
   - Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-Based Clustering Based on Hierarchical Density Estimates* (HDBSCAN). PAKDD 2013. — Used via `scikit-learn` to discover variable-density macroeconomic narratives without pre-specifying cluster count `k` while automatically rejecting noise.
5. **Backtesting Rigor, Look-Ahead & Survivorship Bias**:
   - Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014). *Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance*. Notices of the AMS, 61(5), 458–471.
   - López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. — Motivates point-in-time constituent checks (`in_index`), as-reported (`version="original"`) SEC filings, T+1 execution lag (`buy_delay = 1`), transaction fee modeling, and PyBroker bootstrap confidence intervals.
