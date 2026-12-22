"""CLI entry point to download SEC EDGAR Form 8-K material events as historical news.

Usage:
    uv run python scripts/fetch_sec_edgar_8k.py --tickers AAPL MSFT
    uv run python scripts/fetch_sec_edgar_8k.py --start-date 2024-01-01

Requires ``SEC_USER_AGENT`` in ``.env``. Without ``--tickers`` the backtest universe
from :func:`load_universe_tickers` is used. Re-running resumes after the last
stored filing.
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path

from analytica_mercator.backtesting.data.clean_news import load_universe_tickers
from analytica_mercator.backtesting.data.sec_edgar import SecEdgarFetcher

logger = logging.getLogger(__name__)


def _parse_iso_date(value: str) -> str:
    """Validate a CLI date and normalise it to zero-padded ``YYYY-MM-DD``.

    Downstream filters compare dates as strings, so padding must be canonical.

    Args:
        value: Raw year-month-day argument, e.g. ``2024-01-05`` or ``2024-1-5``.

    Returns:
        The same calendar date formatted as ``YYYY-MM-DD``.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a real calendar date.
    """
    try:
        return datetime.strptime(value, "%Y-%m-%d").date().isoformat()
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"invalid date {value!r}, expected YYYY-MM-DD"
        ) from error


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the SEC EDGAR 8-K download.

    Returns:
        Namespace with ``tickers``, ``start_date``, ``end_date`` and ``output_dir``.
    """
    parser = argparse.ArgumentParser(
        description="Download SEC EDGAR Form 8-K material events as historical news."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Tickers to cover (defaults to the backtest universe).",
    )
    parser.add_argument(
        "--start-date",
        type=_parse_iso_date,
        default=None,
        help="Inclusive start date YYYY-MM-DD (defaults to backtesting timeframe).",
    )
    parser.add_argument(
        "--end-date",
        type=_parse_iso_date,
        default=None,
        help="Inclusive end date YYYY-MM-DD (defaults to backtesting timeframe).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination root (defaults to data/historical/news/raw/sec_edgar).",
    )
    args = parser.parse_args()
    if args.start_date and args.end_date and args.start_date > args.end_date:
        parser.error(
            f"--start-date {args.start_date} is after --end-date {args.end_date}"
        )
    return args


def main() -> None:
    """Resolve tickers and run the SEC EDGAR 8-K download."""
    args = parse_args()
    tickers = args.tickers or sorted(load_universe_tickers())
    logger.info(f"Fetching SEC 8-K filings for {len(tickers)} tickers.")
    SecEdgarFetcher.build_default().run(
        tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    )
    main()
