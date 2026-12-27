"""PyBroker backtesting engine evaluating single and multi-variant NLP signals."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd
import pybroker as pb
from pybroker import (
    ExecContext,
    FeeMode,
    PositionMode,
    PriceType,
    Strategy,
    StrategyConfig,
)

from analytica_mercator.backtesting.data_loader import (
    CUSTOM_PYBROKER_COLUMNS,
    BacktestDataLoader,
)
from analytica_mercator.config import config
from analytica_mercator.config._backtesting import PyBrokerStrategyConfig

logger = logging.getLogger(__name__)

_FEE_MODE_MAP: dict[str, FeeMode | None] = {
    "order_percent": FeeMode.ORDER_PERCENT,
    "per_order": FeeMode.PER_ORDER,
    "per_share": FeeMode.PER_SHARE,
    "none": None,
}

_POSITION_MODE_MAP: dict[str, PositionMode] = {
    "default": PositionMode.DEFAULT,
    "long_only": PositionMode.LONG_ONLY,
    "short_only": PositionMode.SHORT_ONLY,
}


@dataclass(frozen=True)
class BacktestRunOutput:
    """Structured output container for a single-variant PyBroker backtest run.

    Holds ``variant``, ``metrics_df``, ``metrics``, ``portfolio_df``,
    ``trades_df``, and ``orders_df`` tables returned by PyBroker.
    """

    variant: str
    metrics_df: pd.DataFrame
    metrics: dict[str, float]
    portfolio_df: pd.DataFrame
    trades_df: pd.DataFrame
    orders_df: pd.DataFrame


class PyBrokerBacktester:
    """Executes event-driven portfolio simulations via :mod:`pybroker`.

    Consumes survivorship-free daily price + signal panels from
    :class:`BacktestDataLoader`, enforces point-in-time index membership, applies
    confidence-weighted or equal-weighted position sizing, and exports PyBroker's
    native metrics, equity curve, trades, and orders to Parquet.
    """

    def __init__(
        self,
        *,
        data_loader: BacktestDataLoader,
        strategy_config: PyBrokerStrategyConfig | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> None:
        """Initialize the PyBroker backtester with injected data loader and config.

        Args:
            data_loader: Collaborator loading aligned OHLCV and signal panels.
            strategy_config: Optional typed strategy configuration override.
            start_date: Default backtest start date (``YYYY-MM-DD``).
            end_date: Default backtest end date (``YYYY-MM-DD``).
        """
        self.data_loader = data_loader
        self.strategy_config = strategy_config or config.backtesting.strategy
        self.start_date = start_date or config.backtesting.timeframe.start_date
        self.end_date = end_date or config.backtesting.timeframe.end_date
        self._ticker_sectors: dict[str, str] = {}
        pb.register_columns(list(CUSTOM_PYBROKER_COLUMNS))

    @classmethod
    def build_default(cls) -> "PyBrokerBacktester":
        """Construct a production :class:`PyBrokerBacktester` with default wiring."""
        return cls(data_loader=BacktestDataLoader.build_default())

    def _build_pybroker_config(self) -> StrategyConfig:
        """Translate :attr:`strategy_config` into a :class:`pybroker.StrategyConfig`."""
        cfg = self.strategy_config
        fee_key = cfg.fee_mode.strip().lower()
        pos_key = cfg.position_mode.strip().lower()

        fee_mode = _FEE_MODE_MAP.get(fee_key, FeeMode.ORDER_PERCENT)
        if not cfg.allow_short and pos_key == "default":
            position_mode = PositionMode.LONG_ONLY
        else:
            position_mode = _POSITION_MODE_MAP.get(pos_key, PositionMode.DEFAULT)

        if int(cfg.buy_delay) == 0:
            logger.warning(
                "PyBrokerStrategyConfig.buy_delay is 0: daily signals are aligned to "
                "the same bar date, so zero execution lag may introduce look-ahead "
                "bias. Use buy_delay >= 1 for realistic T+1 execution."
            )

        return StrategyConfig(
            initial_cash=float(cfg.initial_cash),
            fee_mode=fee_mode,
            fee_amount=float(cfg.fee_amount),
            enable_fractional_shares=bool(cfg.enable_fractional_shares),
            position_mode=position_mode,
            buy_delay=int(cfg.buy_delay),
            sell_delay=int(cfg.sell_delay),
            bootstrap_samples=int(cfg.bootstrap_samples),
            bars_per_year=int(cfg.bars_per_year),
            exit_on_last_bar=bool(cfg.exit_on_last_bar),
        )

    def _compute_target_weight(
        self, confidence: float, is_short: bool = False
    ) -> float:
        """Compute portfolio allocation weight for a signal with given confidence."""
        cfg = self.strategy_config
        max_positions = (
            max(1, int(cfg.max_short_positions))
            if is_short
            else max(1, int(cfg.max_long_positions))
        )
        base_slot = 1.0 / float(max_positions)
        max_weight = float(cfg.max_position_weight)

        scheme = cfg.position_sizing.strip().lower()
        if scheme == "equal":
            raw_weight = base_slot
        else:
            raw_weight = base_slot * max(0.0, min(1.0, float(confidence)))

        return min(max_weight, max(0.0, raw_weight))

    def _execute_bar(self, ctxs: Mapping[str, ExecContext]) -> None:
        """Multi-symbol execution callback invoked by PyBroker on every trading bar."""
        cfg = self.strategy_config
        min_conf = float(cfg.min_confidence)
        hold_bars = int(cfg.holding_period_bars)
        enforce_pit = bool(cfg.enforce_point_in_time_universe)
        allow_short = bool(cfg.allow_short)
        max_per_sector = int(cfg.max_positions_per_sector)
        stop_loss_pct = (
            float(cfg.stop_loss_pct) if cfg.stop_loss_pct is not None else None
        )
        stop_trailing_pct = (
            float(cfg.stop_trailing_pct) if cfg.stop_trailing_pct is not None else None
        )
        use_moc = cfg.execution_mode == "moc"

        long_candidates: list[tuple[float, str, ExecContext]] = []
        short_candidates: list[tuple[float, str, ExecContext]] = []
        long_sector_counts: dict[str, int] = {}
        short_sector_counts: dict[str, int] = {}

        for sym, ctx in ctxs.items():
            sig_dir = int(ctx.signal_dir[-1])
            conf = float(ctx.confidence[-1])
            in_idx = int(ctx.in_index[-1]) == 1

            has_long = bool(ctx.long_pos())
            has_short = bool(ctx.short_pos())

            if has_long and (sig_dir < 0 or (enforce_pit and not in_idx)):
                ctx.sell_all_shares()  # type: ignore[no-untyped-call]
                if use_moc:
                    ctx.sell_fill_price = PriceType.CLOSE
                continue

            if has_short and (sig_dir > 0 or (enforce_pit and not in_idx)):
                ctx.cover_all_shares()  # type: ignore[no-untyped-call]
                if use_moc:
                    ctx.buy_fill_price = PriceType.CLOSE
                continue

            if has_long and max_per_sector > 0:
                sector = self._ticker_sectors.get(sym)
                if sector:
                    long_sector_counts[sector] = long_sector_counts.get(sector, 0) + 1
            if has_short and max_per_sector > 0:
                sector = self._ticker_sectors.get(sym)
                if sector:
                    short_sector_counts[sector] = short_sector_counts.get(sector, 0) + 1

            if enforce_pit and not in_idx:
                continue

            if conf < min_conf:
                continue

            if sig_dir > 0 and not has_long:
                long_candidates.append((conf, sym, ctx))
            elif sig_dir < 0 and allow_short and not has_short:
                short_candidates.append((conf, sym, ctx))
            # TODO(issue-43): Rebalance open positions when
            # abs(target_weight - current_weight) > cfg.hysteresis_band.

        long_candidates.sort(key=lambda item: item[0], reverse=True)
        for conf, sym, ctx in long_candidates:
            sector = self._ticker_sectors.get(sym) if max_per_sector > 0 else None
            if sector and long_sector_counts.get(sector, 0) >= max_per_sector:
                continue
            target_weight = self._compute_target_weight(conf, is_short=False)
            shares = ctx.calc_target_shares(target_weight)
            if shares > 0:
                ctx.buy_shares = shares
                ctx.long_score = conf
                if use_moc:
                    ctx.buy_fill_price = PriceType.CLOSE
                    ctx.sell_fill_price = PriceType.CLOSE
                if hold_bars > 0:
                    ctx.hold_bars = hold_bars
                if stop_loss_pct is not None:
                    ctx.stop_loss_pct = stop_loss_pct
                if stop_trailing_pct is not None:
                    ctx.stop_trailing_pct = stop_trailing_pct
                if sector:
                    long_sector_counts[sector] = long_sector_counts.get(sector, 0) + 1

        if allow_short:
            short_candidates.sort(key=lambda item: item[0], reverse=True)
            for conf, sym, ctx in short_candidates:
                sector = self._ticker_sectors.get(sym) if max_per_sector > 0 else None
                if sector and short_sector_counts.get(sector, 0) >= max_per_sector:
                    continue
                target_weight = self._compute_target_weight(conf, is_short=True)
                shares = ctx.calc_target_shares(target_weight)
                if shares > 0:
                    ctx.sell_shares = shares
                    ctx.short_score = conf
                    if use_moc:
                        ctx.sell_fill_price = PriceType.CLOSE
                        ctx.buy_fill_price = PriceType.CLOSE
                    if hold_bars > 0:
                        ctx.hold_bars = hold_bars
                    if stop_loss_pct is not None:
                        ctx.stop_loss_pct = stop_loss_pct
                    if stop_trailing_pct is not None:
                        ctx.stop_trailing_pct = stop_trailing_pct
                    if sector:
                        short_sector_counts[sector] = (
                            short_sector_counts.get(sector, 0) + 1
                        )

    @staticmethod
    def _extract_numeric_metrics(metrics_df: pd.DataFrame) -> dict[str, float]:
        """Extract finite numeric PyBroker metrics, ignoring non-numeric metadata."""
        metrics: dict[str, float] = {}
        for row in metrics_df.to_dict(orient="records"):
            value = row.get("value")
            if (
                isinstance(value, Real)
                and not isinstance(value, bool)
                and pd.notna(value)
            ):
                metrics[str(row["name"])] = float(value)
        return metrics

    def run_panel(
        self,
        panel_df: pd.DataFrame,
        *,
        variant: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> BacktestRunOutput:
        """Execute a PyBroker backtest directly on a prepared OHLCV + signal panel.

        Args:
            panel_df: DataFrame produced by
                :meth:`BacktestDataLoader.build_pybroker_dataframe`.
            variant: Variant identifier tag for the output container.
            start_date: Optional override for backtest start date.
            end_date: Optional override for backtest end date.

        Returns:
            :class:`BacktestRunOutput` containing metrics, portfolio, trades, and
            orders.
        """
        variant_name = variant or self.strategy_config.default_variant
        if panel_df is None or panel_df.empty:
            logger.warning(f"Empty panel for variant '{variant_name}'; skipping run.")
            return BacktestRunOutput(
                variant=variant_name,
                metrics_df=pd.DataFrame(columns=["name", "value"]),
                metrics={},
                portfolio_df=pd.DataFrame(),
                trades_df=pd.DataFrame(),
                orders_df=pd.DataFrame(),
            )

        symbols = sorted(panel_df["symbol"].unique().tolist())
        if int(self.strategy_config.max_positions_per_sector) > 0:
            self._ticker_sectors = self.data_loader.load_ticker_sectors(symbols)
        else:
            self._ticker_sectors = {}
        min_panel_date = pd.to_datetime(panel_df["date"].min()).strftime("%Y-%m-%d")
        max_panel_date = pd.to_datetime(panel_df["date"].max()).strftime("%Y-%m-%d")
        start_dt = start_date or min_panel_date or self.start_date
        end_dt = end_date or max_panel_date or self.end_date

        pb_config = self._build_pybroker_config()
        strategy = Strategy(
            data_source=panel_df,
            start_date=start_dt,
            end_date=end_dt,
            config=pb_config,
        )
        if int(self.strategy_config.max_long_positions) > 0:
            strategy.set_max_long_positions(
                int(self.strategy_config.max_long_positions)
            )
        if (
            bool(self.strategy_config.allow_short)
            and int(self.strategy_config.max_short_positions) > 0
        ):
            strategy.set_max_short_positions(
                int(self.strategy_config.max_short_positions)
            )
        strategy.add_execution(
            None,
            symbols,
            config=pb_config,
        )
        strategy.set_after_exec(self._execute_bar)

        logger.info(
            f"Running PyBroker backtest for variant='{variant_name}' "
            f"across {len(symbols)} symbol(s) [{start_dt} -> {end_dt}]..."
        )
        result = strategy.backtest(
            start_date=start_dt,
            end_date=end_dt,
            calc_bootstrap=bool(self.strategy_config.calc_bootstrap),
        )

        metrics_df = result.metrics_df.copy()
        metrics_dict = self._extract_numeric_metrics(metrics_df)

        portfolio_df = result.portfolio.reset_index()
        portfolio_df["variant"] = variant_name

        trades_df = result.trades.reset_index()
        trades_df["variant"] = variant_name

        orders_df = result.orders.reset_index()
        orders_df["variant"] = variant_name

        return BacktestRunOutput(
            variant=variant_name,
            metrics_df=metrics_df,
            metrics=metrics_dict,
            portfolio_df=portfolio_df,
            trades_df=trades_df,
            orders_df=orders_df,
        )

    def run_variant(
        self,
        variant: str | None = None,
        *,
        signals_df: pd.DataFrame | None = None,
        tickers: Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> BacktestRunOutput:
        """Assemble panel data and run PyBroker for a single severity variant.

        Args:
            variant: Severity variant name (defaults to ``default_variant`` in config).
            signals_df: Optional pre-loaded signals DataFrame.
            tickers: Optional explicit list of tickers to include.
            start_date: Optional start date override (``YYYY-MM-DD``).
            end_date: Optional end date override (``YYYY-MM-DD``).

        Returns:
            :class:`BacktestRunOutput` with all PyBroker evaluation tables.
        """
        variant_name = variant or self.strategy_config.default_variant
        start_dt = start_date or self.start_date
        end_dt = end_date or self.end_date

        panel_df = self.data_loader.build_pybroker_dataframe(
            signals_df=signals_df,
            variant=variant_name,
            tickers=tickers,
            start_date=start_dt,
            end_date=end_dt,
            enforce_point_in_time=self.strategy_config.enforce_point_in_time_universe,
            execution_mode=self.strategy_config.execution_mode,
        )
        return self.run_panel(
            panel_df,
            variant=variant_name,
            start_date=start_dt,
            end_date=end_dt,
        )

    @staticmethod
    def _execute_benchmark_bar(ctxs: Mapping[str, ExecContext]) -> None:
        """Buy-and-hold callback allocating 100% portfolio weight on entry."""
        for ctx in ctxs.values():
            if not ctx.long_pos():
                shares = ctx.calc_target_shares(1.0)
                if shares > 0:
                    ctx.buy_shares = shares

    def run_benchmark(
        self,
        symbol: str | None = None,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> BacktestRunOutput:
        """Run a buy-and-hold PyBroker benchmark (e.g. ``SPY``) on identical settings.

        Uses the same initial cash, transaction fee schedule, execution delay,
        annualization factor, and bootstrap settings as strategy variants for an
        apples-to-apples performance baseline.

        Args:
            symbol: Benchmark ticker symbol (defaults to
                ``strategy_config.benchmark_symbol``).
            start_date: Optional start date override (``YYYY-MM-DD``).
            end_date: Optional end date override (``YYYY-MM-DD``).

        Returns:
            :class:`BacktestRunOutput` tagged ``benchmark_<SYMBOL>`` (or empty
            output if the benchmark price file is unavailable).
        """
        bench_sym = (symbol or self.strategy_config.benchmark_symbol).strip().upper()
        variant_tag = f"benchmark_{bench_sym}" if bench_sym else "benchmark"
        if not bench_sym:
            return BacktestRunOutput(
                variant=variant_tag,
                metrics_df=pd.DataFrame(columns=["name", "value"]),
                metrics={},
                portfolio_df=pd.DataFrame(),
                trades_df=pd.DataFrame(),
                orders_df=pd.DataFrame(),
            )

        start_dt = start_date or self.start_date
        end_dt = end_date or self.end_date
        price_df = self.data_loader.load_ticker_prices(
            bench_sym, start_date=start_dt, end_date=end_dt
        )
        if price_df.empty:
            logger.warning(
                f"Benchmark price data not found for '{bench_sym}' "
                f"[{start_dt} -> {end_dt}]; skipping benchmark comparison."
            )
            return BacktestRunOutput(
                variant=variant_tag,
                metrics_df=pd.DataFrame(columns=["name", "value"]),
                metrics={},
                portfolio_df=pd.DataFrame(),
                trades_df=pd.DataFrame(),
                orders_df=pd.DataFrame(),
            )

        min_panel_date = pd.to_datetime(price_df["date"].min()).strftime("%Y-%m-%d")
        max_panel_date = pd.to_datetime(price_df["date"].max()).strftime("%Y-%m-%d")
        eff_start = start_dt or min_panel_date
        eff_end = end_dt or max_panel_date

        pb_config = self._build_pybroker_config()
        strategy = Strategy(
            data_source=price_df,
            start_date=eff_start,
            end_date=eff_end,
            config=pb_config,
        )
        strategy.set_max_long_positions(1)
        strategy.add_execution(
            None,
            [bench_sym],
            config=pb_config,
        )
        strategy.set_after_exec(self._execute_benchmark_bar)

        logger.info(
            f"Running PyBroker buy-and-hold benchmark '{bench_sym}' "
            f"[{eff_start} -> {eff_end}]..."
        )
        result = strategy.backtest(
            start_date=eff_start,
            end_date=eff_end,
            calc_bootstrap=bool(self.strategy_config.calc_bootstrap),
        )

        metrics_df = result.metrics_df.copy()
        metrics_dict = self._extract_numeric_metrics(metrics_df)

        portfolio_df = result.portfolio.reset_index()
        portfolio_df["variant"] = variant_tag

        trades_df = result.trades.reset_index()
        trades_df["variant"] = variant_tag

        orders_df = result.orders.reset_index()
        orders_df["variant"] = variant_tag

        return BacktestRunOutput(
            variant=variant_tag,
            metrics_df=metrics_df,
            metrics=metrics_dict,
            portfolio_df=portfolio_df,
            trades_df=trades_df,
            orders_df=orders_df,
        )

    def run_all_variants(
        self,
        *,
        signals_df: pd.DataFrame | None = None,
        variants: Sequence[str] | None = None,
        tickers: Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        save_outputs: bool = True,
        include_benchmark: bool = True,
        benchmark_symbol: str | None = None,
    ) -> pd.DataFrame:
        """Evaluate multiple A/B/n severity variants and persist comparison tables.

        When ``include_benchmark`` is ``True`` and benchmark price data is available,
        appends a buy-and-hold ``benchmark_<SYMBOL>`` row and computes
        ``excess_return_vs_benchmark_pct`` and ``sharpe_diff_vs_benchmark`` across
        all rows.

        Args:
            signals_df: Optional signals DataFrame (loaded from :class:`SignalLog` if
                ``None``).
            variants: Sequence of variant names to evaluate (defaults to variants
                present in ``signals_df`` or ``config.severity.variants``).
            tickers: Optional ticker universe override.
            start_date: Backtest start date (``YYYY-MM-DD``).
            end_date: Backtest end date (``YYYY-MM-DD``).
            save_outputs: Whether to save consolidated Parquet outputs to
                ``config.paths.outputs.backtest_*``.
            include_benchmark: Whether to run and append a buy-and-hold benchmark.
            benchmark_symbol: Optional benchmark ticker override (defaults to
                ``strategy_config.benchmark_symbol``).

        Returns:
            Comparison DataFrame with one row per variant (plus benchmark when
            available) and all PyBroker metrics.
        """
        raw_signals = (
            signals_df if signals_df is not None else self.data_loader.signal_log.load()
        )
        if variants is not None:
            target_variants = list(variants)
        elif not raw_signals.empty and "variant" in raw_signals.columns:
            target_variants = sorted(
                raw_signals["variant"].dropna().astype(str).unique().tolist()
            )
        else:
            target_variants = [v["name"] for v in config.severity.variants_list]

        metric_rows: list[dict[str, Any]] = []
        portfolios: list[pd.DataFrame] = []
        trades: list[pd.DataFrame] = []
        orders: list[pd.DataFrame] = []

        for var_name in target_variants:
            output = self.run_variant(
                var_name,
                signals_df=raw_signals,
                tickers=tickers,
                start_date=start_date,
                end_date=end_date,
            )
            if not output.metrics:
                continue
            row: dict[str, Any] = {"variant": var_name, **output.metrics}
            metric_rows.append(row)
            if not output.portfolio_df.empty:
                portfolios.append(output.portfolio_df)
            if not output.trades_df.empty:
                trades.append(output.trades_df)
            if not output.orders_df.empty:
                orders.append(output.orders_df)

        bench_metrics: dict[str, float] = {}
        bench_sym = (
            benchmark_symbol
            if benchmark_symbol is not None
            else self.strategy_config.benchmark_symbol
        ).strip()
        if include_benchmark and bench_sym and metric_rows:
            bench_out = self.run_benchmark(
                symbol=bench_sym,
                start_date=start_date,
                end_date=end_date,
            )
            if bench_out.metrics:
                bench_metrics = bench_out.metrics
                metric_rows.append({"variant": bench_out.variant, **bench_out.metrics})
                if not bench_out.portfolio_df.empty:
                    portfolios.append(bench_out.portfolio_df)
                if not bench_out.trades_df.empty:
                    trades.append(bench_out.trades_df)
                if not bench_out.orders_df.empty:
                    orders.append(bench_out.orders_df)

        summary_df = pd.DataFrame.from_records(metric_rows)
        if not summary_df.empty:
            if "total_return_pct" in summary_df.columns:
                summary_df["gross_return_pct"] = summary_df["total_return_pct"]
            if (
                "end_market_value" in summary_df.columns
                and "initial_market_value" in summary_df.columns
            ):
                init_val = summary_df["initial_market_value"].replace(0.0, float("nan"))
                summary_df["net_return_pct"] = (
                    (summary_df["end_market_value"] / init_val) - 1.0
                ) * 100.0

        if not summary_df.empty and bench_metrics:
            if (
                "total_return_pct" in summary_df.columns
                and "total_return_pct" in bench_metrics
            ):
                summary_df["excess_return_vs_benchmark_pct"] = (
                    summary_df["total_return_pct"] - bench_metrics["total_return_pct"]
                )
            if (
                "net_return_pct" in summary_df.columns
                and bench_metrics.get("initial_market_value", 0.0) > 0
            ):
                bench_net = (
                    (
                        bench_metrics["end_market_value"]
                        / bench_metrics["initial_market_value"]
                    )
                    - 1.0
                ) * 100.0
                summary_df["excess_net_return_vs_benchmark_pct"] = (
                    summary_df["net_return_pct"] - bench_net
                )
            if "sharpe" in summary_df.columns and "sharpe" in bench_metrics:
                summary_df["sharpe_diff_vs_benchmark"] = (
                    summary_df["sharpe"] - bench_metrics["sharpe"]
                )

        if save_outputs and not summary_df.empty:
            self._persist_results(
                summary_df=summary_df,
                portfolios=portfolios,
                trades=trades,
                orders=orders,
            )
        return summary_df

    @staticmethod
    def _persist_results(
        *,
        summary_df: pd.DataFrame,
        portfolios: list[pd.DataFrame],
        trades: list[pd.DataFrame],
        orders: list[pd.DataFrame],
    ) -> None:
        """Persist consolidated A/B/n backtest tables to Parquet."""
        out_paths = config.paths.outputs
        out_dir = Path(out_paths.backtests_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        summary_df.to_parquet(out_paths.backtest_metrics, index=False, engine="pyarrow")
        if portfolios:
            pd.concat(portfolios, ignore_index=True).to_parquet(
                out_paths.backtest_portfolio, index=False, engine="pyarrow"
            )
        if trades:
            pd.concat(trades, ignore_index=True).to_parquet(
                out_paths.backtest_trades, index=False, engine="pyarrow"
            )
        if orders:
            pd.concat(orders, ignore_index=True).to_parquet(
                out_paths.backtest_orders, index=False, engine="pyarrow"
            )
        logger.info(f"Saved backtest outputs to {out_dir}")
