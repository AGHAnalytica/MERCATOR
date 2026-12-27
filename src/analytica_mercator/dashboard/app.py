"""FastAPI web application serving the offline MERCATOR visualization dashboard.

Exposes JSON endpoints for the Pipeline Inspector, HDBSCAN 2D Macro Cluster Map,
and Backtest Arena, plus self-contained static HTML/CSS/JS and offline Plotly JS.
"""

from __future__ import annotations

import gzip
import logging
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from plotly.offline import get_plotlyjs

from analytica_mercator.dashboard.data_service import DashboardDataService
from analytica_mercator.dashboard.schemas import (
    ArticleListResponse,
    ArticleTraceResponse,
    BacktestEquityResponse,
    BacktestSummaryResponse,
    BacktestTradesResponse,
    ClusterDatesResponse,
    ClusterMapResponse,
    OverviewResponse,
)

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@lru_cache(maxsize=1)
def _cached_plotly_js() -> bytes:
    """Load the bundled offline Plotly JavaScript source once into memory."""
    return str(get_plotlyjs()).encode("utf-8")


@lru_cache(maxsize=1)
def _cached_plotly_js_gzip() -> bytes:
    """Pre-compress the offline Plotly JS bundle once for fast mobile QR loads."""
    return gzip.compress(_cached_plotly_js(), compresslevel=6)


def create_app(service: DashboardDataService | None = None) -> FastAPI:
    """Create and wire the FastAPI dashboard application.

    Args:
        service: Optional injected :class:`DashboardDataService`. When omitted,
            :meth:`DashboardDataService.build_default` is used.

    Returns:
        Configured :class:`FastAPI` application ready for Uvicorn or ``TestClient``.
    """
    data_service = service or DashboardDataService.build_default()

    app = FastAPI(
        title="AGH Analytica MERCATOR Dashboard",
        description=(
            "Offline-first visualization of the MERCATOR dual-path NLP pipeline, "
            "HDBSCAN macro clustering, and multi-variant backtesting arena."
        ),
        version="0.1.0",
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.get("/health")
    def healthcheck() -> dict[str, str]:
        """Lightweight liveness probe for local servers and cloud deployments."""
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        """Serve the main multi-tab kiosk dashboard HTML page."""
        index_path = _STATIC_DIR / "index.html"
        return HTMLResponse(
            content=index_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/styles.css")
    def serve_styles() -> FileResponse:
        """Serve the custom MERCATOR design-system stylesheet."""
        return FileResponse(
            _STATIC_DIR / "styles.css",
            media_type="text/css",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/app.js")
    def serve_app_js() -> FileResponse:
        """Serve the vanilla JavaScript dashboard controller."""
        return FileResponse(
            _STATIC_DIR / "app.js",
            media_type="application/javascript",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/logo-light.png")
    def serve_logo_light() -> FileResponse:
        """Serve the inverted light-theme MERCATOR logo and favicon."""
        return FileResponse(
            _STATIC_DIR / "logo-light.png",
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/favicon.ico")
    def serve_favicon() -> FileResponse:
        """Serve the default dark MERCATOR favicon."""
        dark_logo = (
            data_service.paths.assets_dir / "agh_analytica_mercator_logo.png"
        ).resolve()
        target = dark_logo if dark_logo.is_file() else _STATIC_DIR / "logo-light.png"
        return FileResponse(
            target,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/static/plotly.min.js")
    def serve_plotly_js(request: Request) -> Response:
        """Serve the offline Plotly JS bundle (pre-gzipped when supported)."""
        accept_enc = request.headers.get("accept-encoding", "")
        if "gzip" in accept_enc.lower():
            return Response(
                content=_cached_plotly_js_gzip(),
                media_type="application/javascript",
                headers={
                    "Content-Encoding": "gzip",
                    "Vary": "Accept-Encoding",
                    "Cache-Control": "public, max-age=86400",
                },
            )
        return Response(
            content=_cached_plotly_js(),
            media_type="application/javascript",
            headers={
                "Vary": "Accept-Encoding",
                "Cache-Control": "public, max-age=86400",
            },
        )

    @app.get("/assets/{filename}")
    def serve_asset(filename: str) -> FileResponse:
        """Serve repository branding images (logo and banner) safely."""
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid asset filename.")
        assets_root = data_service.paths.assets_dir.resolve()
        asset_path = (assets_root / filename).resolve()
        if asset_path.parent != assets_root or not asset_path.is_file():
            raise HTTPException(status_code=404, detail="Asset not found.")
        return FileResponse(
            asset_path, headers={"Cache-Control": "public, max-age=86400"}
        )

    @app.get("/api/overview", response_model=OverviewResponse)
    def api_overview() -> OverviewResponse:
        """Return dataset statistics, available variants, and featured demo events."""
        return data_service.get_overview()

    @app.get("/api/articles", response_model=ArticleListResponse)
    def api_articles(
        query: str = Query(default="", max_length=120),
        ticker: str = Query(default="", max_length=16),
        source: str = Query(default="", max_length=80),
        date: str = Query(default="", max_length=20),
        signal_only: bool = Query(default=False),
        limit: int = Query(default=40, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> ArticleListResponse:
        """Search and filter cached historical articles for the Pipeline Inspector."""
        return data_service.list_articles(
            query=query,
            ticker=ticker,
            source=source,
            date=date,
            signal_only=signal_only,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/articles/{doc_hash}/trace", response_model=ArticleTraceResponse)
    def api_article_trace(doc_hash: str) -> ArticleTraceResponse:
        """Return the complete 5-stage pipeline trace for one article."""
        trace = data_service.get_article_trace(doc_hash)
        if trace is None:
            raise HTTPException(status_code=404, detail="Article not found in cache.")
        return trace

    @app.get("/api/clusters/dates", response_model=ClusterDatesResponse)
    def api_cluster_dates() -> ClusterDatesResponse:
        """List available trading dates and topic counts for the 2D cluster map."""
        return data_service.get_cluster_dates()

    @app.get("/api/clusters", response_model=ClusterMapResponse)
    def api_clusters(
        date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
        method: str = Query(default="tsne", pattern=r"^(tsne|pca)$"),
        window_hours: float = Query(default=24.0, ge=4.0, le=72.0),
    ) -> ClusterMapResponse:
        """Compute or return cached 2D HDBSCAN semantic cluster map for ``date``."""
        try:
            return data_service.get_cluster_map(
                date_str=date, method=method, window_hours=window_hours
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/backtest/summary", response_model=BacktestSummaryResponse)
    def api_backtest_summary() -> BacktestSummaryResponse:
        """Return variant KPI metrics compared against the SPY benchmark."""
        return data_service.get_backtest_summary()

    @app.get("/api/backtest/equity", response_model=BacktestEquityResponse)
    def api_backtest_equity() -> BacktestEquityResponse:
        """Return normalized cumulative return and drawdown curves per variant."""
        return data_service.get_backtest_equity()

    @app.get("/api/backtest/trades", response_model=BacktestTradesResponse)
    def api_backtest_trades(
        variant: str = Query(default="", max_length=64),
        symbol: str = Query(default="", max_length=16),
        outcome: str = Query(default="all", pattern=r"^(all|win|loss)$"),
        sort_by: str = Query(
            default="exit_date", pattern=r"^(exit_date|pnl_desc|pnl_asc|abs_pnl)$"
        ),
        limit: int = Query(default=50, ge=1, le=250),
        offset: int = Query(default=0, ge=0),
    ) -> BacktestTradesResponse:
        """Return filtered, paginated PyBroker round-trip trades."""
        return data_service.get_backtest_trades(
            variant=variant,
            symbol=symbol,
            outcome=outcome,
            sort_by=sort_by,
            limit=limit,
            offset=offset,
        )

    return app
