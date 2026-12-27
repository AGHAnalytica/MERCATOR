"""Pydantic response schemas for the MERCATOR visualization dashboard API."""

from pydantic import BaseModel, Field


class FeaturedEventView(BaseModel):
    """Curated high-impact market article for one-click Open Days demos."""

    label: str
    tag: str
    doc_hash: str
    date: str
    title: str
    source: str
    primary_tickers: list[str] = Field(default_factory=list)


class OverviewResponse(BaseModel):
    """Top-level dataset statistics and metadata for the dashboard header."""

    total_corpus_articles: int
    total_cached_topics: int
    total_cached_articles: int
    total_signals: int
    total_trades: int
    date_min: str | None = None
    date_max: str | None = None
    variants: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    tickers: list[str] = Field(default_factory=list)
    featured_events: list[FeaturedEventView] = Field(default_factory=list)
    data_sources: dict[str, str] = Field(default_factory=dict)


class ArticleSummary(BaseModel):
    """Compact article row displayed in the Pipeline Inspector browser."""

    doc_hash: str
    date: str
    title: str
    source: str
    source_weight: float
    topic_count: int
    tickers: list[str] = Field(default_factory=list)
    top_signal: str | None = None
    top_confidence: float | None = None
    avg_sentiment: float = 0.0


class ArticleListResponse(BaseModel):
    """Paginated article query result."""

    total: int
    items: list[ArticleSummary]


class TopicImpactView(BaseModel):
    """Single instrument sentiment impact extracted for a topic."""

    instrument: str
    sentiment: float


class ExtractedTopicView(BaseModel):
    """Single LLM-extracted event topic belonging to an article."""

    topic_id: str
    topic_name: str
    topic_description: str
    date: str
    source_name: str
    source_weight: float
    impacts: list[TopicImpactView] = Field(default_factory=list)


class VariantSignalView(BaseModel):
    """Downstream fused signal produced for an instrument and severity variant."""

    tick_time: str
    variant: str
    instrument: str
    signal: str
    confidence: float
    instrument_severity: float
    macro_context: str
    macro_summary: str = ""
    macro_strength: int | None = None
    macro_veto: bool = False
    n_topics: int
    rationale: str


class ArticleTraceResponse(BaseModel):
    """Full 4-stage pipeline trace for one selected news headline."""

    doc_hash: str
    date: str
    cluster_date: str
    title: str
    source: str
    url: str
    source_weight: float
    topics: list[ExtractedTopicView] = Field(default_factory=list)
    affected_instruments: list[str] = Field(default_factory=list)
    signals: list[VariantSignalView] = Field(default_factory=list)
    available_variants: list[str] = Field(default_factory=list)


class ClusterDatesResponse(BaseModel):
    """Available replay dates with topic counts for the 2D cluster map."""

    dates: list[str]
    counts: dict[str, int]
    featured_dates: list[dict[str, str]]


class ClusterPointView(BaseModel):
    """Single topic embedding projected onto 2D space with HDBSCAN label."""

    topic_id: str
    doc_hash: str
    topic_name: str
    topic_description: str
    date: str
    source_name: str
    source_weight: float
    cluster_id: int
    cluster_label: str
    x: float
    y: float
    tickers: list[str] = Field(default_factory=list)
    avg_sentiment: float = 0.0


class ClusterSummaryView(BaseModel):
    """Aggregated macro narrative card for one HDBSCAN topic cluster."""

    cluster_id: int
    label: str
    representative_topic: str
    representative_description: str
    n_topics: int
    severity: float
    passes_threshold: bool
    avg_sentiment: float
    direction: str
    top_tickers: list[str] = Field(default_factory=list)
    top_sources: list[str] = Field(default_factory=list)


class ClusterMapResponse(BaseModel):
    """Complete HDBSCAN 2D semantic projection payload for one trading date."""

    date: str
    window_start: str
    window_end: str
    method: str
    total_topics: int
    clustered_topics: int
    noise_topics: int
    min_cluster_size: int
    severity_threshold: float
    clusters: list[ClusterSummaryView] = Field(default_factory=list)
    points: list[ClusterPointView] = Field(default_factory=list)


class BacktestMetricRow(BaseModel):
    """Performance KPIs for a single severity variant or benchmark."""

    variant: str
    is_benchmark: bool = False
    trade_count: int = 0
    total_return_pct: float = 0.0
    excess_return_vs_benchmark_pct: float | None = None
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_pnl: float = 0.0
    end_market_value: float = 0.0
    annual_volatility_pct: float = 0.0
    avg_trade_bars: float = 0.0


class BacktestSummaryResponse(BaseModel):
    """Summary metrics table for all evaluated variants and SPY benchmark."""

    metrics: list[BacktestMetricRow]
    best_variant: str | None = None
    benchmark_return_pct: float | None = None


class EquitySeriesView(BaseModel):
    """Normalized equity and drawdown time series for one backtest variant."""

    variant: str
    is_benchmark: bool = False
    dates: list[str]
    equity: list[float]
    return_pct: list[float]
    drawdown_pct: list[float]


class BacktestEquityResponse(BaseModel):
    """Multi-variant equity and drawdown curves."""

    series: list[EquitySeriesView]


class TradeRowView(BaseModel):
    """Single completed round-trip trade from PyBroker simulation."""

    id: int
    variant: str
    symbol: str
    type: str
    entry_date: str
    exit_date: str
    entry: float
    exit: float
    shares: int
    pnl: float
    return_pct: float
    bars: int
    stop: str | None = None


class BacktestTradesResponse(BaseModel):
    """Filtered, paginated PyBroker trade log."""

    total: int
    variants: list[str]
    symbols: list[str]
    items: list[TradeRowView]
