# Attributions, Licenses & Disclaimer

---

## 1. Project & Organization Attribution

**MERCATOR** (*Market Event Radar & Clustered AI Trading Orchestrator*) is developed and maintained by the **[AGH Analytica Student Research Group](https://analytica.agh.edu.pl/)** at **[AGH University of Krakow](https://www.agh.edu.pl/)**.

- **Repository:** [AGHAnalytica/MERCATOR](https://github.com/AGHAnalytica/MERCATOR)
- **License:** [MIT License](../../LICENSE.md)
- **Contact:** `analytica@agh.edu.pl`

Full individual contributor credits are listed in the [Contributors](../../README.md#contributors) section of the root `README.md` and in [`pyproject.toml`](../../pyproject.toml).

---

## 2. Open-Source Software Attributions

MERCATOR is made possible by the following open-source projects:

| Project | License | Role |
| :--- | :--- | :--- |
| [**PyBroker** (`lib-pybroker`)](https://www.pybroker.com/) | Apache-2.0 | Event-driven quantitative backtesting & bootstrap metrics |
| [**scikit-learn**](https://scikit-learn.org/) | BSD-3-Clause | `HDBSCAN` density-based semantic clustering |
| [**Pydantic**](https://docs.pydantic.dev/) | MIT | Typed YAML configuration & LLM structured output validation |
| [**pandas**](https://pandas.pydata.org/) | BSD-3-Clause | Tabular time-series analytics |
| [**Apache Arrow / PyArrow**](https://arrow.apache.org/) | Apache-2.0 | Columnar Parquet persistence & Hive-partitioned datasets |
| [**NumPy**](https://numpy.org/) & [**SciPy**](https://scipy.org/) | BSD-3-Clause | Vectorized numerical & statistical computing |
| [**Numba**](https://numba.pydata.org/) | BSD-2-Clause | JIT-accelerated backtesting internals via PyBroker |
| [**OpenAI Python SDK**](https://github.com/openai/openai-python) | Apache-2.0 | Structured Outputs and Embeddings API client |
| [**Trafilatura**](https://trafilatura.readthedocs.io/) | Apache-2.0 | Boilerplate-free main article text extraction from HTML |
| [**BeautifulSoup4**](https://www.crummy.com/software/BeautifulSoup/) | MIT | HTML hub and metadata parsing |
| [**aiohttp**](https://docs.aiohttp.org/) | Apache-2.0 | Concurrent asynchronous HTTP fetching |
| [**Requests**](https://requests.readthedocs.io/) | Apache-2.0 | Synchronous HTTP fetching & REST API pagination |
| [**Tenacity**](https://tenacity.readthedocs.io/) | Apache-2.0 | Resilient exponential-backoff retry loops |
| [**dateparser**](https://dateparser.readthedocs.io/) | BSD-3-Clause | Multilingual UTC timestamp parsing |
| [**structlog**](https://www.structlog.org/) | MIT / Apache-2.0 | Structured application logging |
| [**uv**](https://docs.astral.sh/uv/) & [**Ruff**](https://docs.astral.sh/ruff/) | MIT / Apache-2.0 | Fast Python packaging, formatting, and linting |
| [**pytest**](https://docs.pytest.org/) & [**Sphinx**](https://www.sphinx-doc.org/) | MIT / BSD-2-Clause | Automated offline testing and HTML API documentation |

---

## 3. Data & API Provider Attributions

- **OpenAI**: LLM structured inference and text embeddings via the OpenAI API. Usage is subject to [OpenAI Terms of Use](https://openai.com/policies/terms-of-use).
- **Alpaca Markets**: Historical market news retrieved via the Alpaca Market Data API (`v1beta1/news`). Usage is subject to Alpaca's API terms.
- **Xfinlink**: Point-in-time index constituents, SEC XBRL as-reported fundamentals, valuation metrics, insider transactions, 13F institutional holdings, and historical equity prices accessed via the official `xfinlink` SDK.
- **Yahoo Finance (`yfinance`)**: Historical daily ETF OHLCV data fetched for research and benchmark analysis only; `yfinance` is not affiliated with or endorsed by Yahoo! Inc.
- **News Publishers (AP News, BBC, CNBC, Bankier.pl, PAP Biznes, MarketWatch)**: All article headlines, summaries, and text remain the intellectual property of their respective publishers. Scrapers strictly observe `robots.txt` (RFC 9309), respect `Crawl-delay` directives, skip paywalled sections (e.g., CNBC Pro), and use feed-only summaries where full article scraping is restricted. Raw article content is gitignored and never redistributed in this repository.

---

## 4. Research & Financial Disclaimer

> **Important:** MERCATOR is developed strictly for **academic research, educational purposes, and quantitative strategy prototyping** within the AGH Analytica Student Research Group. Nothing in this repository, its documentation, or its generated signals constitutes financial, investment, legal, or tax advice. Past backtest performance does not guarantee future results. Use at your own risk.
