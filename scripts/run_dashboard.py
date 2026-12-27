"""Single-command CLI launcher for the offline MERCATOR visualization dashboard.

Usage:
    uv run python scripts/run_dashboard.py
    uv run python scripts/run_dashboard.py --port 8050 --open
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from analytica_mercator.core.logging_config import setup_logging
from analytica_mercator.dashboard import (
    DashboardDataService,
    DashboardPaths,
    create_app,
)

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the MERCATOR dashboard server."""
    parser = argparse.ArgumentParser(
        description="Launch the offline AGH Analytica MERCATOR visualization dashboard."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="TCP port to serve on (default: 8050).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the dashboard URL in the default browser.",
    )
    parser.add_argument(
        "--feature-store",
        type=Path,
        default=None,
        help="Optional override path for the cached FeatureStore Parquet file.",
    )
    parser.add_argument(
        "--signal-log",
        type=Path,
        default=None,
        help="Optional override path for the multi-variant SignalLog Parquet file.",
    )
    parser.add_argument(
        "--news-corpus",
        type=Path,
        default=None,
        help="Optional override path for the historical news corpus Parquet file.",
    )
    parser.add_argument(
        "--backtests-dir",
        type=Path,
        default=None,
        help="Optional override directory containing PyBroker backtest Parquet files.",
    )
    return parser.parse_args()


def _resolve_paths(args: argparse.Namespace) -> DashboardPaths:
    """Apply optional CLI path overrides onto :meth:`DashboardPaths.build_default`."""
    defaults = DashboardPaths.build_default()
    bt_dir = args.backtests_dir
    return DashboardPaths(
        news_corpus=args.news_corpus or defaults.news_corpus,
        feature_store=args.feature_store or defaults.feature_store,
        signal_log=args.signal_log or defaults.signal_log,
        backtest_metrics=(
            bt_dir / "variant_metrics.parquet" if bt_dir else defaults.backtest_metrics
        ),
        backtest_portfolio=(
            bt_dir / "portfolio_equity.parquet"
            if bt_dir
            else defaults.backtest_portfolio
        ),
        backtest_trades=(
            bt_dir / "trades.parquet" if bt_dir else defaults.backtest_trades
        ),
        assets_dir=defaults.assets_dir,
    )


def _open_browser_later(url: str, delay_seconds: float = 1.2) -> None:
    """Open ``url`` in the default browser once Uvicorn finishes binding."""
    time.sleep(delay_seconds)
    webbrowser.open(url)


def main() -> None:
    """Configure logging, preload metadata, and start the Uvicorn dashboard server."""
    setup_logging()
    args = _parse_args()
    paths = _resolve_paths(args)
    service = DashboardDataService(paths=paths)

    logger.info("Starting AGH Analytica MERCATOR Dashboard")
    logger.info("FeatureStore: %s", paths.feature_store)
    logger.info("SignalLog:    %s", paths.signal_log)
    logger.info("NewsCorpus:   %s", paths.news_corpus)
    logger.info("Backtests:    %s", paths.backtest_metrics.parent)

    app = create_app(service=service)
    url = f"http://{args.host}:{args.port}"
    logger.info("Dashboard URL: %s", url)

    threading.Thread(target=service.warm_caches, daemon=True).start()

    if args.open:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
