<div align="center">

![AGH Analytica — MERCATOR](assets/agh_analytica_mercator_baner.png)

[![Status](https://img.shields.io/badge/Status-Active-0077B5?style=flat-square&labelColor=2f3436)](https://github.com/AGHAnalytica/MERCATOR)
[![License](https://img.shields.io/badge/License-MIT-0077B5?style=flat-square&labelColor=2f3436)](LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.11.5+-0077B5?style=flat-square&labelColor=2f3436&logo=python&logoColor=white)](https://www.python.org/)
[![OpenAI](https://img.shields.io/badge/LLM-OpenAI-0077B5?style=flat-square&labelColor=2f3436)](https://platform.openai.com/)
[![PyBroker](https://img.shields.io/badge/Backtest-PyBroker-0077B5?style=flat-square&labelColor=2f3436)](https://www.pybroker.com/)
[![uv](https://img.shields.io/badge/uv-Astral-0077B5?style=flat-square&labelColor=2f3436&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/Lint-Ruff-0077B5?style=flat-square&labelColor=2f3436&logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)
[![Sphinx](https://img.shields.io/badge/Docs-Sphinx-0077B5?style=flat-square&labelColor=2f3436&logo=sphinx&logoColor=white)](docs/guides/DEPLOYMENT.md#4-documentation-build--deployment-procedure)
[![Wiki](https://img.shields.io/badge/Docs-Wiki-0077B5?style=flat-square&labelColor=2f3436&logo=github&logoColor=white)](https://github.com/AGHAnalytica/MERCATOR/wiki)

</div>

> *"Mercator mapped the world’s winds to navigate the storm — we map the storm of financial news, turning market noise into clear trading directions."*

**MERCATOR** (**M**arket **E**vent **R**adar & **C**lustered **A**I **T**rading **OR**chestrator) is an AI-driven financial news radar and quantitative trading research system developed by the **[AGH Analytica Student Research Group](https://analytica.agh.edu.pl/)** at **[AGH University of Krakow](https://www.agh.edu.pl/)**.

Every day, thousands of articles move the markets — some affect individual companies, while others shift the entire macroeconomic climate. **MERCATOR** continuously scans global news streams, caches LLM-extracted events once per article, and evaluates them through two strictly isolated paths — combining company-specific sentiment scoring (**Upper Path**) with unsupervised HDBSCAN macro clustering (**Lower Path**) to emit deterministic trading signals evaluated in a survivorship-free **PyBroker** backtester.

---

## Key Capabilities

- **Dual-Path Financial NLP**: Strictly decoupled micro sentiment mapping (`upper_path`) and HDBSCAN macroeconomic narrative clustering + climate overlay (`lower_path`).
- **Compute-Once Parquet `FeatureStore`**: Extracts topics, embeddings, and instrument impacts once per SHA-256 `doc_hash`; every 15-minute tick scores all 6 configured A/B/n severity variants with **zero** repeated upper-path LLM calls.
- **5-Phase DCIM & Deterministic Signal Fusion**: Exponential time decay, per-publisher echo-chamber penalty, cross-source consensus bonus, breaking-news velocity surge, and macro-veto confidence gating.
- **Survivorship-Free Historical Replay & Backtesting**: Chronological replay over historical news archives paired with **Xfinlink** point-in-time index rosters (`in_index` guard), **Yahoo Finance** macro ETFs, T+1 execution lag, and **PyBroker** portfolio evaluation.
- **Typed YAML Configuration**: Every path, instrument, publisher credibility weight, severity variant, and backtest knob is Pydantic-validated in [`configs/`](configs/).

---

## Architecture at a Glance

```mermaid
flowchart LR
    NEWS["Live Scrapers & Historical Archives"] --> FS[("FeatureStore\nCompute-Once Parquet Cache")]
    FS --> UP["Upper Path\n5-Point Sentiment + A/B/n DCIM"]
    FS --> LP["Lower Path\nHDBSCAN + MacroOverlay"]
    UP --> FUSE["SignalGenerator\nConfidence + Macro Veto"]
    LP --> FUSE
    FUSE --> LOG[("SignalLog\nMulti-Variant Parquet")]
    LOG --> LIVE["Live Signals"]
    LOG --> BT["PyBrokerBacktester\nXfinlink PIT + Yahoo ETFs"]
```

For detailed sequence diagrams, module boundaries, and historical replay architecture, see **[System Architecture](docs/guides/ARCHITECTURE.md)**.

---

## Getting Started

### Prerequisites
- **Python `>= 3.11.5`** and **[`uv`](https://docs.astral.sh/uv/)**

### Quick Start

```bash
# 1. Clone and install all dependencies (including dev, test, lint, backtest)
git clone https://github.com/AGHAnalytica/MERCATOR.git
cd MERCATOR
uv sync --all-extras

# 2. Configure environment variables (only OPENAI_API_KEY is needed for live ticks)
cp .env.example .env

# 3. Verify everything passes 100% offline (no API keys required)
uv run pytest --no-cov

# 4. Run a single live scrape -> ingest -> multi-variant signal tick
uv run main
```

For full CLI workflows (Xfinlink PIT dumps, historical news filtering, resumable PyBroker backtests, and Sphinx deployment), see **[Setup, Execution & Deployment](docs/guides/DEPLOYMENT.md)**.

---

## Documentation

| Guide | What You Will Find |
| :--- | :--- |
| **[System Architecture](docs/guides/ARCHITECTURE.md)** | Dual-Path Mermaid diagrams, 15-min tick sequence, historical replay flow, package map, and YAML config overview. |
| **[Math & Models](docs/guides/MATH_AND_MODELS.md)** | Full LaTeX equations for 5-phase DCIM, `baseline`, `abnormal_volume`, HDBSCAN macro intensity, signal fusion + veto, and PyBroker sizing. |
| **[Tech Stack & APIs](docs/guides/TECH_STACK.md)** | Python libraries, OpenAI / Alpaca / Xfinlink / Yahoo Finance integrations, planned multi-source roadmap, and `.env` reference. |
| **[Deployment & CLI Cookbook](docs/guides/DEPLOYMENT.md)** | Local setup, cron scheduling, backtesting CLI cookbook, quality gates, Sphinx HTML build & publishing, and CI/CD workflows. |
| **[References & Sources](docs/guides/REFERENCES_AND_SOURCES.md)** | Live & historical news sources, credibility weights, 98-ticker instrument universe, and academic quantitative finance literature. |
| **[Attributions & Disclaimer](docs/guides/ATTRIBUTIONS.md)** | Open-source library licenses, API/data provider attributions, and research disclaimer. |
| **[Project Wiki](https://github.com/AGHAnalytica/MERCATOR/wiki)** | Developer onboarding notes and research logs. |
| **API Reference (Sphinx)** | Build locally via `uv run sphinx-build -b html -E docs/source docs/build/html`. |

---

## Adding a New Source

Every new news source must be registered and reviewed in
[`configs/source_registry.yaml`](configs/source_registry.yaml) before writing or
enabling a scraper. Complete this checklist before opening a PR:

1. Check the publisher's `robots.txt` in a browser and with the scraper's
   user-agent; responses can differ.
2. Review the publisher's Terms of Service for automated-access restrictions
   and identify legal alternatives such as an official API, RSS, or licensed data.
3. Add an entry with `status` (`allowed`, `forbidden`, `unknown`, or
   `license_required`), `robots`, `tos`, `checked_by`, and `checked_at`.
   `load_sources()` validates the YAML with Pydantic; use `unknown` while review
   is pending.
4. `BaseScraper` refuses unregistered domains and any status other than
   `allowed`. Changing a source to `allowed` requires PR review.

The registry, keyed by `.hostname`, tracks legal and scraping compliance.
[`configs/sources.yaml`](configs/sources.yaml) separately stores publisher
credibility weights used for sentiment scoring.

---

## Contributors

| Name | GitHub & Socials | Role |
| :--- | :--- | :--- |
| **Konrad Zatorski** | [![GitHub][github-badge]](https://github.com/K0D1Z)<br>[![LinkedIn][linkedin-badge]](https://www.linkedin.com/in/konrad-zatorski/) | Team Leader · Lead Architecture, Dual-Path NLP & Backtesting Engineer |
| **Jakub Bakalus** | [![GitHub][github-badge]](https://github.com/AGHAnalytica/MERCATOR) | Head of Investment Strategy · Quantitative & Financial Market Researcher |
| **Filip Wojtczak** | [![GitHub][github-badge]](https://github.com/imnotbruhwe)<br>[![LinkedIn][linkedin-badge]](https://www.linkedin.com/in/filip-wojtczak/) | Python Developer · Data Ingestion, Web Scraping & NLP Researcher |
| **Filip Kontek** | [![GitHub][github-badge]](https://github.com/napewnoniefixu) | Python Developer · Upper Path & Sentiment Modeling Researcher |
| **Andrii-Dmytro Kilnytskyi** | [![GitHub][github-badge]](https://github.com/AGHAnalytica/MERCATOR) | Python Developer |
| **Norbert Jarzmik** | [![GitHub][github-badge]](https://github.com/njarzmik)<br>[![LinkedIn][linkedin-badge]](https://pl.linkedin.com/in/norbert-jarzmik-38802431b) | Former Team Leader · Founding Python Developer & Researcher |
| **Rafał Mazur** | [![GitHub][github-badge]](https://github.com/Rafek731) | Past Contributor · Python Developer & Researcher |
| **Wojciech Kocemba** | [![GitHub][github-badge]](https://github.com/Operative88) | Past Contributor · Researcher |
| **Olga Ehrenfeld** | — | Contributor |
| **Bartek Tasak** | — | Contributor |
| **Mikołaj Zaśko** | — | Contributor |
| **Mateusz Kruk** | — | Contributor |
| **Zuzanna Paździorek** | — | Contributor |
| **Kamil Kręcigłowa** | — | Contributor |
| **Krystian Gajdur** | — | Contributor |
| **Piotr Szymura** | — | Contributor |
| **Maria Klempka** | — | Contributor |
| **Emilia Garb** | — | Contributor |
| **Michał Hałas** | — | Contributor |
| **Paweł Kowalski** | — | Contributor |
| **Julia Lelito** | — | Contributor |

---

## License & Disclaimer

Licensed under the **[MIT License](LICENSE.md)**. This software is intended solely for **academic research and educational purposes** — it does not constitute financial or investment advice. See [Attributions & Disclaimer](docs/guides/ATTRIBUTIONS.md) for full third-party notices.

[github-badge]: https://img.shields.io/badge/-GitHub-2f3436?style=flat-square&logo=github&logoColor=white
[linkedin-badge]: https://img.shields.io/badge/in-LinkedIn-0077B5?style=flat-square&labelColor=0077B5
