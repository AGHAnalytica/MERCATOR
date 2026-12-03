"""Filesystem path schemas resolved relative to the repository root."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, field_validator

REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_repo_path(v: Any) -> Path:
    """Resolve relative paths against ``REPO_ROOT`` into absolute ``Path`` objects."""
    p = Path(v)
    if not p.is_absolute():
        return (REPO_ROOT / p).resolve()
    return p.resolve()


class InputPaths(BaseModel):
    """Static reference tables and ad-hoc test inputs."""

    instruments_large: Path = Path("data/instruments/instruments_sample_large.csv")
    articles_large: Path = Path("data/scraping/articles_sample_large.csv")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all input paths relative to the repository root."""
        return _resolve_repo_path(v)


class OutputPaths(BaseModel):
    """CSV and Parquet destinations for pipeline analytical outputs."""

    test_results_dir: Path = Path("data/test_results")
    topics_csv: Path
    topics_parquet: Path
    global_trends_csv: Path
    global_trends_parquet: Path
    instrument_trends_csv: Path
    instrument_trends_parquet: Path
    signals_csv: Path
    signals_parquet: Path
    topics_large_csv: Path = Path("data/test_results/topics_report_large.csv")
    global_trends_large_csv: Path = Path(
        "data/test_results/global_trends_report_large.csv"
    )
    instrument_trends_large_csv: Path = Path(
        "data/test_results/instrument_trends_report_large.csv"
    )
    signals_large_csv: Path = Path("data/test_results/signals_report_large.csv")
    backtest_results_dir: Path = Path("data/backtest_results")
    backtest_metrics_parquet: Path = Path(
        "data/backtest_results/variant_metrics.parquet"
    )
    backtest_portfolio_parquet: Path = Path(
        "data/backtest_results/portfolio_equity.parquet"
    )
    backtest_trades_parquet: Path = Path("data/backtest_results/trades.parquet")
    backtest_orders_parquet: Path = Path("data/backtest_results/orders.parquet")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all output paths relative to the repository root."""
        return _resolve_repo_path(v)


class LogsPaths(BaseModel):
    """Application log file template and append-only signal evaluation dataset."""

    log: Path
    signal_log: Path

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all log paths relative to the repository root."""
        return _resolve_repo_path(v)


class CachePaths(BaseModel):
    """Rolling Parquet caches for topic features, scraper history, and latest batch."""

    feature_store: Path
    scraped_history: Path = Path("data/scraping/scraped_history.parquet")
    latest_articles: Path = Path("data/scraping/latest_articles.parquet")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all cache paths relative to the repository root."""
        return _resolve_repo_path(v)


class HistoricalPaths(BaseModel):
    """Storage paths for raw, partitioned, and cleaned historical news archives."""

    news_csv: Path = Path("data/historical/alpaca_news.csv")
    news_parquet: Path = Path("data/historical/alpaca_news.parquet")
    news_clean: Path = Path("data/historical/alpaca_news_clean.parquet")
    news_filtered: Path = Path("data/historical/alpaca_news_filtered.parquet")
    partitioned_dir: Path = Path("data/historical/alpaca_news_partitioned")
    xfinlink: Path = Path("data/historical/xfinlink")
    feature_store: Path = Path("data/historical/historical_topic_features.parquet")
    signal_log: Path = Path("data/historical/historical_signals_log.parquet")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all historical data paths relative to the repository root."""
        return _resolve_repo_path(v)


class Paths(BaseModel):
    """Aggregated filesystem path configuration across all pipeline stages."""

    input: InputPaths
    output: OutputPaths
    logs: LogsPaths
    cache: CachePaths
    historical: HistoricalPaths = HistoricalPaths()
