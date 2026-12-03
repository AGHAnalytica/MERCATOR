# Setup, Execution & Documentation Deployment

This guide covers local environment setup, CLI execution for live and historical workflows, mandatory verification checks, CI/CD pipelines, and Sphinx API documentation deployment.

---

## 1. Local Development Setup

### Prerequisites
- **Python `>= 3.11.5`**
- **[`uv`](https://docs.astral.sh/uv/)** (Astral Python package & environment manager)
- **Git**

### Installation

```bash
git clone https://github.com/AGHAnalytica/MERCATOR.git
cd MERCATOR
uv sync --all-extras
```

Create your local `.env` from the template and fill in the keys you need (only `OPENAI_API_KEY` is required for live ticks; no API keys are required to run offline unit tests):

```bash
cp .env.example .env
```

Verify the installation offline:

```bash
uv run pytest --no-cov
```

---

## 2. CLI Execution Cookbook

### 2.1 Live Pipeline (15-Minute Evaluation Tick)

Runs one complete cycle: scrape live feeds → ingest only unseen articles into `FeatureStore` → score all 6 severity variants in `configs/severity.yaml` against a single shared macro climate → append to `SignalLog`.

```bash
uv run main
```

To run continuously every 15 minutes on Linux/macOS (`crontab -e`):

```cron
*/15 * * * * cd /path/to/MERCATOR && /path/to/uv run main >> logs/cron.log 2>&1
```

### 2.2 Historical Data Acquisition & Filtering

1. **Dump Xfinlink point-in-time index rosters, OHLCV bars, and SEC fundamentals** (requires `XFINLINK_API_KEY`):
   ```bash
   uv run python scripts/dump_xfinlink_data.py --dump-everything
   ```
2. **Download 27 macroeconomic ETF price series via Yahoo Finance**:
   ```bash
   uv run python -m analytica_mercator.backtesting.data.price_fetcher
   ```
3. **Download historical Alpaca news into Hive-partitioned Parquet** (requires `ALPACA_API_KEY_ID` & `ALPACA_API_SECRET_KEY`):
   ```bash
   uv run python -m analytica_mercator.backtesting.data.alpaca_news
   ```
4. **Filter spam, short snippets, and irrelevant articles before LLM ingestion**:
   ```bash
   uv run python scripts/filter_historical_news.py --start-date 2020-01-01 --end-date 2025-12-31
   ```

### 2.3 Historical Replay & Multi-Variant PyBroker Backtest

Execute the full historical replay and A/B/n PyBroker simulation end-to-end:

```bash
uv run python scripts/run_backtest.py \
  --start-date 2020-01-01 \
  --end-date 2025-12-31 \
  --refresh-universe
```

Useful resumable stage flags (avoids repeating LLM calls once `FeatureStore` / `SignalLog` are populated):

```bash
# Re-run only PyBroker portfolio simulation using existing historical signals
uv run python scripts/run_backtest.py --skip-ingest --skip-replay

# Re-run chronological tick replay + PyBroker using existing historical FeatureStore
uv run python scripts/run_backtest.py --skip-ingest
```

### 2.4 Diagnostic & Calibration Scripts

```bash
# Quantify DCIM elasticity & Shapley R^2 variance decomposition
uv run python scripts/quantify_signal_source.py

# Probe MacroOverlay LLM accuracy on risk-on / risk-off / oil / hawkish Fed scenarios
uv run python scripts/probe_macro_mapping.py

# Ad-hoc end-to-end run over a sample article corpus
uv run python scripts/run_large_test.py
```

---

## 3. Mandatory Quality Gates

Before opening a Pull Request, run all four verification checks locally:

```bash
uv run ruff format src tests scripts
uv run ruff check src tests scripts
uv run pytest --no-cov
uv run sphinx-build -b html -E docs/source docs/build/html
```

To check full branch coverage locally (CI enforces `>= 80%` branch coverage):

```bash
uv run pytest
```

---

## 4. Documentation Build & Deployment Procedure

MERCATOR maintains two complementary documentation layers:
1. **Narrative Guides (`docs/guides/*.md`)** — architecture, equations, stack, deployment, references, and attributions rendered directly on GitHub.
2. **API Reference (`docs/source/*.rst`)** — auto-generated from Google-style docstrings using **Sphinx** (`autodoc`, `napoleon`, `viewcode`).

### 4.1 Building Sphinx HTML Locally

```bash
uv run sphinx-build -b html -E docs/source docs/build/html
```

- `-b html` builds static HTML output into `docs/build/html/` (gitignored).
- `-E` forces a clean environment rebuild so docstring and module edits are never missed.
- Open `docs/build/html/index.html` in a browser to inspect the rendered API reference.

Alternatively, using the Sphinx helper scripts inside `docs/`:

```bash
# Linux / macOS
cd docs && uv run make html

# Windows
cd docs && .\make.bat html
```

### 4.2 Adding New Modules to Sphinx

Whenever a new subpackage or Python module is added under `src/analytica_mercator/`, add a corresponding `.. automodule::` block to the matching `docs/source/analytica_mercator.<pkg>.rst` file (or regenerate `.rst` stubs via `uv run sphinx-apidoc -o docs/source src/analytica_mercator`) and rebuild with `sphinx-build -b html -E`.

### 4.3 Publishing Documentation (GitHub Pages / Read the Docs)

To deploy the built `docs/build/html/` site automatically on pushes to `main`:

1. **GitHub Pages (recommended via GitHub Actions)**:
   - Enable GitHub Pages in **Settings → Pages → Source: GitHub Actions**.
   - Run `uv sync --all-extras` and `uv run sphinx-build -b html -E docs/source docs/build/html`, upload `docs/build/html` via `actions/upload-pages-artifact`, and publish via `actions/deploy-pages`.
2. **GitHub Wiki**:
   - Mirror or link curated developer guides from `docs/guides/` in the [Project Wiki](https://github.com/AGHAnalytica/MERCATOR/wiki).

---

## 5. CI/CD Workflows (`.github/`)

| Workflow | Trigger | Purpose |
| :--- | :--- | :--- |
| [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) | Push & PR to `main` / `develop` | Runs `ruff format --check`, `ruff check`, and `pytest` (with `>= 80%` coverage gate) on Python 3.12, plus automatic approval & squash-merge for non-major Dependabot PRs. |
| [`.github/workflows/codeql.yml`](../../.github/workflows/codeql.yml) | Push & PR to `main` / `develop` + weekly cron | Runs GitHub CodeQL `security-and-quality` static analysis across Python and GitHub Actions workflows (active once repository is public or GHAS is enabled). |
| [`.github/dependabot.yml`](../../.github/dependabot.yml) | Weekly schedule | Keeps `uv` Python dependencies (`develop` & `main`) and GitHub Actions versions up to date via grouped PRs. |
