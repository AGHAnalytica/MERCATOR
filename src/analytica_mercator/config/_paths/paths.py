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


class LivePaths(BaseModel):
    """Ephemeral local runtime caches and logs for live 15-minute pipeline ticks."""

    scraped_history: Path = Path("data/live/scraped_history.parquet")
    latest_articles: Path = Path("data/live/latest_articles.parquet")
    feature_store: Path = Path("data/live/topic_features.parquet")
    signal_log: Path = Path("data/live/signals_log.parquet")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all live runtime paths relative to the repository root."""
        return _resolve_repo_path(v)


class HistoricalPaths(BaseModel):
    """Multi-source historical news, market data, and replay archive paths."""

    news_raw_dir: Path = Path("data/historical/news/raw")
    news_filtered: Path = Path("data/historical/news/corpus/news_filtered.parquet")
    news_parquet: Path = Path("data/historical/news/corpus/news_raw.parquet")
    news_clean: Path = Path("data/historical/news/corpus/news_clean.parquet")
    xfinlink: Path = Path("data/historical/market/xfinlink")
    market_prices: Path = Path("data/historical/market/yahoo")
    universe_instruments: Path = Path("data/historical/market/universe_instruments.csv")
    feature_store: Path = Path("data/historical/replay/topic_features.parquet")
    signal_log: Path = Path("data/historical/replay/signals_log.parquet")
    batch_dir: Path = Path("data/historical/replay/openai_batches")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all historical data paths relative to the repository root."""
        return _resolve_repo_path(v)

    def raw_news_dir(self, provider: str) -> Path:
        """Return the Hive-partitioned raw news directory for a given ``provider``.

        Args:
            provider: Provider identifier (e.g. ``"alpaca"``, ``"ibkr"``,
                ``"gdelt"``, ``"finnlp"``, ``"sec_edgar"``).

        Returns:
            Resolved ``Path`` inside :attr:`news_raw_dir`.

        Raises:
            ValueError: If ``provider`` is blank.
        """
        cleaned = provider.strip().lower()
        if not cleaned:
            raise ValueError("News provider name cannot be empty.")
        return (self.news_raw_dir / cleaned).resolve()


class OutputPaths(BaseModel):
    """Locally generated PyBroker backtest and ad-hoc debugging outputs."""

    backtests_dir: Path = Path("data/outputs/backtests")
    backtest_metrics: Path = Path("data/outputs/backtests/variant_metrics.parquet")
    backtest_portfolio: Path = Path("data/outputs/backtests/portfolio_equity.parquet")
    backtest_trades: Path = Path("data/outputs/backtests/trades.parquet")
    backtest_orders: Path = Path("data/outputs/backtests/orders.parquet")
    ad_hoc_dir: Path = Path("data/outputs/ad_hoc")
    topics_csv: Path = Path("data/outputs/ad_hoc/topics_report.csv")
    global_trends_csv: Path = Path("data/outputs/ad_hoc/global_trends_report.csv")
    instrument_trends_csv: Path = Path(
        "data/outputs/ad_hoc/instrument_trends_report.csv"
    )
    signals_csv: Path = Path("data/outputs/ad_hoc/signals_report.csv")
    topics_large_csv: Path = Path("data/outputs/ad_hoc/topics_report_large.csv")
    global_trends_large_csv: Path = Path(
        "data/outputs/ad_hoc/global_trends_report_large.csv"
    )
    instrument_trends_large_csv: Path = Path(
        "data/outputs/ad_hoc/instrument_trends_report_large.csv"
    )
    signals_large_csv: Path = Path("data/outputs/ad_hoc/signals_report_large.csv")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all output paths relative to the repository root."""
        return _resolve_repo_path(v)


class LogsPaths(BaseModel):
    """Application rotating log file template."""

    log: Path = Path("logs/{date}.log")

    @field_validator("*", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve all log paths relative to the repository root."""
        return _resolve_repo_path(v)


class Paths(BaseModel):
    """Aggregated filesystem path configuration across all pipeline stages."""

    live: LivePaths = LivePaths()
    historical: HistoricalPaths = HistoricalPaths()
    outputs: OutputPaths = OutputPaths()
    logs: LogsPaths = LogsPaths()
