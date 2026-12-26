"""Backtesting configuration schemas for date ranges, fetchers, and PyBroker."""

from typing import Literal

from pydantic import BaseModel, Field


class TimeframeConfig(BaseModel):
    """Synchronized ISO date range (YYYY-MM-DD) for historical news and market
    prices.
    """

    start_date: str = "2020-01-01"
    end_date: str = "2025-12-31"


class BacktestingDataConfig(BaseModel):
    """Pacing settings for historical market price downloads."""

    price_fetch_delay: float = 0.2


class AlpacaConfig(BaseModel):
    """Alpaca Historical News API connection and pagination parameters."""

    api_url: str = "https://data.alpaca.markets/v1beta1/news"
    max_articles: int = 1_000_000
    batch_flush_size: int = 5_000
    page_limit: int = 50
    max_retries: int = 5
    request_timeout: int = 30
    request_delay: float = 0.1


class SecEdgarConfig(BaseModel):
    """SEC EDGAR submissions API endpoints, rate limits, and Form 8-K item filter."""

    submissions_url: str = "https://data.sec.gov/submissions/CIK{cik}.json"
    submissions_file_url: str = "https://data.sec.gov/submissions/{name}"
    archives_url: str = (
        "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
    )
    tickers_url: str = "https://www.sec.gov/files/company_tickers.json"
    max_requests_per_second: float = Field(default=8.0, gt=0, le=10)
    request_timeout: int = 30
    max_retries: int = 5
    target_items: list[str] = ["1.01", "1.02", "2.02", "4.02"]
    batch_flush_size: int = Field(default=200, gt=0)


class XfinlinkConfig(BaseModel):
    """Xfinlink point-in-time dataset download parameters."""

    indices: list[str] = ["sp500", "ndx100", "djia"]
    start_date: str = "2015-01-01"
    snapshots_frequency: str = "yearly"
    fundamentals_periods: list[str] = ["annual", "quarterly"]
    fundamentals_version: str = "original"
    metrics_periods: list[str] = ["annual", "quarterly", "ttm"]
    request_delay: float = 0.1
    events_page_limit: int = 1000


class NewsFilteringConfig(BaseModel):
    """Parameters for pre-LLM historical news filtering and deduplication."""

    min_article_length: int = 200
    macro_lead_chars: int = 600
    sp500_constituents_file: str = "constituents_sp500_latest.parquet"


class PyBrokerStrategyConfig(BaseModel):
    """PyBroker execution, portfolio sizing, and point-in-time universe parameters."""

    initial_cash: float = 100_000.0
    fee_mode: str = "order_percent"
    fee_amount: float = 0.05
    enable_fractional_shares: bool = False
    position_mode: str = "default"
    max_long_positions: int = 10
    max_short_positions: int = 10
    allow_short: bool = False
    buy_delay: int = Field(default=1, ge=0)
    sell_delay: int = Field(default=1, ge=0)
    holding_period_bars: int = 2
    min_confidence: float = 0.15
    position_sizing: str = "confidence"
    max_position_weight: float = 0.15
    max_positions_per_sector: int = Field(default=0, ge=0)
    stop_loss_pct: float | None = Field(default=None, gt=0.0, le=100.0)
    stop_trailing_pct: float | None = Field(default=None, gt=0.0, le=100.0)
    execution_mode: Literal["next_open", "moc"] = "next_open"
    # TODO(issue-43): Wire hysteresis_band rebalancing into PyBrokerBacktester.
    hysteresis_band: float = Field(default=0.02, ge=0.0, le=1.0)
    bars_per_year: int = 252
    exit_on_last_bar: bool = True
    calc_bootstrap: bool = False
    bootstrap_samples: int = 1_000
    enforce_point_in_time_universe: bool = True
    universe_index: str = "sp500"
    use_adjusted_close: bool = True
    default_variant: str = "dcim_16h"
    benchmark_symbol: str = "SPY"


class OpenAIBatchConfig(BaseModel):
    """Settings for asynchronous OpenAI Batch API backtest execution (-50% cost)."""

    completion_window: Literal["24h"] = "24h"
    poll_interval_seconds: float = Field(default=30.0, gt=0.0)
    max_requests_per_batch: int = Field(default=40_000, ge=1, le=50_000)
    max_batch_bytes: int = Field(default=150_000_000, ge=1_024)


class HistoricalReplayConfig(BaseModel):
    """Parameters for batch historical feature ingestion and chronological tick
    replay.
    """

    llm_mode: Literal["realtime", "batch"] = "realtime"
    single_pass_extraction: bool = True
    ingest_batch_size: int = 250
    tick_frequency: str = "B"
    decision_hour_utc: int = 21
    decision_minute_utc: int = 0
    decision_timezone: str = "UTC"
    signal_flush_every: int = Field(default=50, ge=1)
    retain_window_hours: float = 1_000_000.0
    skip_empty_windows: bool = True


class BacktestingConfig(BaseModel):
    """Top-level backtesting configuration combining timeframe and data settings."""

    timeframe: TimeframeConfig = TimeframeConfig()
    data: BacktestingDataConfig = BacktestingDataConfig()
    alpaca: AlpacaConfig = AlpacaConfig()
    sec_edgar: SecEdgarConfig = SecEdgarConfig()
    xfinlink: XfinlinkConfig = XfinlinkConfig()
    filtering: NewsFilteringConfig = NewsFilteringConfig()
    strategy: PyBrokerStrategyConfig = PyBrokerStrategyConfig()
    replay: HistoricalReplayConfig = HistoricalReplayConfig()
    openai_batch: OpenAIBatchConfig = OpenAIBatchConfig()
