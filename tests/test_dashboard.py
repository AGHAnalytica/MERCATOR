"""Offline unit tests for the MERCATOR visualization dashboard service and API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from analytica_mercator.dashboard import (
    DashboardDataService,
    DashboardPaths,
    create_app,
)


def _build_synthetic_paths(tmp_path: Path) -> DashboardPaths:
    """Write deterministic synthetic Parquet fixtures covering all 3 dashboard tabs."""
    news_path = tmp_path / "news_filtered.parquet"
    features_path = tmp_path / "features.parquet"
    signals_path = tmp_path / "signals.parquet"
    metrics_path = tmp_path / "variant_metrics.parquet"
    equity_path = tmp_path / "portfolio_equity.parquet"
    trades_path = tmp_path / "trades.parquet"
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "agh_analytica_mercator_logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    # 1. Synthetic news corpus (12 articles on 2025-01-27)
    news_rows = []
    feature_rows = []
    rng = np.random.default_rng(42)

    for idx in range(12):
        doc_hash = f"hash_{idx:03d}"
        is_deepseek = idx < 6
        base_vec = (
            np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            if is_deepseek
            else np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        )
        emb = (base_vec + rng.normal(0.0, 0.03, size=6)).tolist()
        ts = pd.Timestamp(f"2025-01-27 {12 + (idx % 7):02d}:15:00+00:00")

        title = (
            f"DeepSeek AI Shock Sends NVDA Lower #{idx}"
            if is_deepseek
            else f"Federal Reserve Signals Steady Rates #{idx}"
        )
        source = "Reuters" if idx % 2 == 0 else "Benzinga"
        weight = 0.9 if source == "Reuters" else 0.7

        news_rows.append(
            {
                "doc_hash": doc_hash,
                "source": source,
                "url": f"https://example.com/{doc_hash}",
                "date": ts,
                "title": title,
                "content": f"Full cleaned financial article body for {title}. " * 5,
                "provider": "alpaca",
            }
        )
        impacts = (
            [{"instrument": "NVDA", "sentiment": -0.8}]
            if is_deepseek
            else [{"instrument": "JPM", "sentiment": 0.6}]
        )
        feature_rows.append(
            {
                "doc_hash": doc_hash,
                "topic_id": f"topic_{idx:03d}",
                "topic_name": (
                    f"DeepSeek R1 AI Competition #{idx}"
                    if is_deepseek
                    else f"Fed Rate Hold Guidance #{idx}"
                ),
                "topic_description": (
                    "Low-cost AI model challenges hyperscaler GPU demand."
                    if is_deepseek
                    else "Central bank maintains policy stance amid steady inflation."
                ),
                "date": ts,
                "source_name": source,
                "source_weight": weight,
                "embedding": json.dumps(emb),
                "impacts": json.dumps(impacts),
                "cached_at": ts,
            }
        )

    pd.DataFrame(news_rows).to_parquet(news_path, index=False, engine="pyarrow")
    pd.DataFrame(feature_rows).to_parquet(features_path, index=False, engine="pyarrow")

    # 2. Synthetic multi-variant signals
    signal_rows = [
        {
            "tick_id": "tick_1",
            "tick_time": "2025-01-27 21:00:00",
            "variant": "dcim_16h",
            "instrument": "NVDA",
            "signal": "DOWN",
            "confidence": 0.84,
            "instrument_severity": -0.78,
            "macro_context": "AGREE",
            "n_topics": 6,
            "topic_ids": json.dumps([f"topic_{i:03d}" for i in range(6)]),
            "rationale": (
                "Instrument severity -0.78 (strong down) over 6 topic(s). "
                "Macro climate 'AI capex slowdown pressures GPU leaders.' "
                "aligns (strength 85%), reinforcing confidence. "
                "Final: DOWN @ 0.84 confidence."
            ),
        },
        {
            "tick_id": "tick_1",
            "tick_time": "2025-01-27 21:00:00",
            "variant": "abnvol_16h",
            "instrument": "NVDA",
            "signal": "DOWN",
            "confidence": 0.88,
            "instrument_severity": -0.82,
            "macro_context": "AGREE",
            "n_topics": 6,
            "topic_ids": json.dumps([f"topic_{i:03d}" for i in range(6)]),
            "rationale": "Abnormal volume surge confirms negative NVDA reaction.",
        },
        {
            "tick_id": "tick_1",
            "tick_time": "2025-01-27 21:00:00",
            "variant": "dcim_16h",
            "instrument": "JPM",
            "signal": "UP",
            "confidence": 0.66,
            "instrument_severity": 0.54,
            "macro_context": "NONE",
            "n_topics": 6,
            "topic_ids": json.dumps([f"topic_{i:03d}" for i in range(6, 12)]),
            "rationale": "Positive banking sentiment from rate stability.",
        },
    ]
    pd.DataFrame(signal_rows).to_parquet(signals_path, index=False, engine="pyarrow")

    # 3. Synthetic backtest outputs (including PyBroker gross vs net fee gap)
    metrics_rows = [
        {
            "variant": "abnvol_16h",
            "trade_count": 42.0,
            "initial_market_value": 100000.0,
            "total_return_pct": 12.74,  # gross of fees in PyBroker
            "excess_return_vs_benchmark_pct": 7.45,
            "sharpe": 1.39,
            "sortino": 2.11,
            "max_drawdown_pct": -11.19,
            "win_rate": 57.1,
            "profit_factor": 1.42,
            "total_pnl": 12740.0,
            "end_market_value": 102000.0,  # net of fees, matches equity curve end
            "annual_volatility_pct": 14.2,
            "avg_trade_bars": 4.8,
        },
        {
            "variant": "benchmark_SPY",
            "trade_count": 1.0,
            "initial_market_value": 100000.0,
            "total_return_pct": 5.29,
            "excess_return_vs_benchmark_pct": 0.0,
            "sharpe": 0.55,
            "sortino": 0.72,
            "max_drawdown_pct": -18.71,
            "win_rate": 100.0,
            "profit_factor": 1.10,
            "total_pnl": 5290.0,
            "end_market_value": 102500.0,  # net of fees, matches equity curve end
            "annual_volatility_pct": 17.5,
            "avg_trade_bars": 120.0,
        },
    ]
    pd.DataFrame(metrics_rows).to_parquet(metrics_path, index=False, engine="pyarrow")

    equity_rows = [
        {
            "date": pd.Timestamp("2025-01-02"),
            "equity": 100000.0,
            "variant": "abnvol_16h",
        },
        {
            "date": pd.Timestamp("2025-01-27"),
            "equity": 104500.0,
            "variant": "abnvol_16h",
        },
        {
            "date": pd.Timestamp("2025-02-10"),
            "equity": 102000.0,
            "variant": "abnvol_16h",
        },
        {
            "date": pd.Timestamp("2025-01-02"),
            "equity": 100000.0,
            "variant": "benchmark_SPY",
        },
        {
            "date": pd.Timestamp("2025-01-27"),
            "equity": 101200.0,
            "variant": "benchmark_SPY",
        },
        {
            "date": pd.Timestamp("2025-02-10"),
            "equity": 102500.0,
            "variant": "benchmark_SPY",
        },
    ]
    pd.DataFrame(equity_rows).to_parquet(equity_path, index=False, engine="pyarrow")

    trades_rows = [
        {
            "id": 1,
            "type": "long",
            "symbol": "JPM",
            "entry_date": pd.Timestamp("2025-01-28"),
            "exit_date": pd.Timestamp("2025-02-03"),
            "entry": 250.0,
            "exit": 265.0,
            "shares": 20,
            "pnl": 300.0,
            "return_pct": 6.0,
            "bars": 4,
            "stop": None,
            "variant": "abnvol_16h",
        },
        {
            "id": 2,
            "type": "long",
            "symbol": "NVDA",
            "entry_date": pd.Timestamp("2025-01-22"),
            "exit_date": pd.Timestamp("2025-01-28"),
            "entry": 140.0,
            "exit": 125.0,
            "shares": 30,
            "pnl": -450.0,
            "return_pct": -10.71,
            "bars": 4,
            "stop": "stop_loss",
            "variant": "abnvol_16h",
        },
    ]
    pd.DataFrame(trades_rows).to_parquet(trades_path, index=False, engine="pyarrow")

    return DashboardPaths(
        news_corpus=news_path,
        feature_store=features_path,
        signal_log=signals_path,
        backtest_metrics=metrics_path,
        backtest_portfolio=equity_path,
        backtest_trades=trades_path,
        assets_dir=assets_dir,
    )


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Create a FastAPI TestClient wired to isolated synthetic Parquet fixtures."""
    paths = _build_synthetic_paths(tmp_path)
    service = DashboardDataService(paths=paths)
    return TestClient(create_app(service=service))


def test_dashboard_static_and_offline_plotly(client: TestClient) -> None:
    """Verify HTML shell, CSS, JS, offline Plotly JS bundle, and branding assets."""
    idx = client.get("/")
    assert idx.status_code == 200
    assert "M E R C A T O R" in idx.text
    assert "/static/plotly.min.js" in idx.text
    assert 'id="favicon"' in idx.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert 'data-theme="inverted"' in css.text

    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200

    plotly_js = client.get("/static/plotly.min.js")
    assert plotly_js.status_code == 200
    assert len(plotly_js.content) > 100_000

    logo = client.get("/assets/agh_analytica_mercator_logo.png")
    assert logo.status_code == 200

    logo_light = client.get("/static/logo-light.png")
    assert logo_light.status_code == 200
    assert logo_light.content[:8] == b"\x89PNG\r\n\x1a\n"

    favicon = client.get("/favicon.ico")
    assert favicon.status_code == 200

    missing_asset = client.get("/assets/does_not_exist.png")
    assert missing_asset.status_code == 404

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    bad_date = client.get("/api/clusters?date=2025-02-30")
    assert bad_date.status_code == 400


def test_overview_and_article_pipeline_trace(client: TestClient) -> None:
    """Verify overview KPIs, article filtering, and 5-stage pipeline trace."""
    overview = client.get("/api/overview").json()
    assert overview["total_corpus_articles"] == 12
    assert overview["total_cached_topics"] == 12
    assert overview["total_signals"] == 3
    assert overview["total_trades"] == 2
    assert "NVDA" in overview["tickers"]
    assert len(overview["featured_events"]) >= 2

    nvda_list = client.get("/api/articles?ticker=NVDA&signal_only=true").json()
    assert nvda_list["total"] == 6
    assert all("NVDA" in item["tickers"] for item in nvda_list["items"])

    trace = client.get("/api/articles/hash_000/trace").json()
    assert trace["doc_hash"] == "hash_000"
    assert trace["cluster_date"] == "2025-01-27"
    assert "DeepSeek AI Shock" in trace["title"]
    assert "content" not in trace
    assert len(trace["topics"]) == 1
    assert trace["affected_instruments"] == ["NVDA"]
    assert {s["variant"] for s in trace["signals"]} == {"dcim_16h", "abnvol_16h"}
    dcim_sig = next(s for s in trace["signals"] if s["variant"] == "dcim_16h")
    assert dcim_sig["macro_summary"] == "AI capex slowdown pressures GPU leaders."
    assert dcim_sig["macro_strength"] == 85
    assert dcim_sig["macro_veto"] is False

    not_found = client.get("/api/articles/nonexistent_hash/trace")
    assert not_found.status_code == 404


def test_hdbscan_cluster_map_pca_and_tsne(client: TestClient) -> None:
    """Verify HDBSCAN discovers both synthetic clusters in PCA and t-SNE modes."""
    dates = client.get("/api/clusters/dates").json()
    assert dates["dates"] == ["2025-01-27"]
    assert dates["counts"]["2025-01-27"] == 12

    pca_map = client.get("/api/clusters?date=2025-01-27&method=pca").json()
    assert pca_map["total_topics"] == 12
    assert pca_map["method"] == "pca"
    assert len(pca_map["clusters"]) == 2
    assert pca_map["clustered_topics"] == 12
    assert len(pca_map["points"]) == 12

    tsne_map = client.get("/api/clusters?date=2025-01-27&method=tsne").json()
    assert tsne_map["method"] == "tsne"
    assert len(tsne_map["clusters"]) == 2


def test_backtest_summary_equity_and_trades(client: TestClient) -> None:
    """Verify backtest metrics use net account return matching equity curve."""
    summary = client.get("/api/backtest/summary").json()
    assert summary["best_variant"] == "abnvol_16h"
    assert summary["benchmark_return_pct"] == 2.5
    assert len(summary["metrics"]) == 2
    abn_row = next(m for m in summary["metrics"] if m["variant"] == "abnvol_16h")
    assert abn_row["total_return_pct"] == 2.0
    assert abn_row["excess_return_vs_benchmark_pct"] == -0.5

    equity = client.get("/api/backtest/equity").json()
    assert len(equity["series"]) == 2
    abn = next(s for s in equity["series"] if s["variant"] == "abnvol_16h")
    assert abn["return_pct"] == [0.0, 4.5, 2.0]
    assert abn["return_pct"][-1] == abn_row["total_return_pct"]
    assert abn["drawdown_pct"][2] < 0.0

    winners = client.get("/api/backtest/trades?outcome=win").json()
    assert winners["total"] == 1
    assert winners["items"][0]["symbol"] == "JPM"

    losers = client.get("/api/backtest/trades?outcome=loss&symbol=NVDA").json()
    assert losers["total"] == 1
    assert losers["items"][0]["stop"] == "stop_loss"


def test_empty_parquet_stores_graceful_fallback(tmp_path: Path) -> None:
    """Verify endpoints return clean empty responses when Parquet files are absent."""
    empty_paths = DashboardPaths(
        news_corpus=tmp_path / "missing_news.parquet",
        feature_store=tmp_path / "missing_features.parquet",
        signal_log=tmp_path / "missing_signals.parquet",
        backtest_metrics=tmp_path / "missing_metrics.parquet",
        backtest_portfolio=tmp_path / "missing_equity.parquet",
        backtest_trades=tmp_path / "missing_trades.parquet",
        assets_dir=tmp_path / "missing_assets",
    )
    app_client = TestClient(create_app(service=DashboardDataService(empty_paths)))

    assert app_client.get("/api/overview").json()["total_cached_topics"] == 0
    assert app_client.get("/api/articles").json()["total"] == 0
    assert app_client.get("/api/clusters?date=2025-01-27").json()["total_topics"] == 0
    assert app_client.get("/api/backtest/summary").json()["metrics"] == []
    assert app_client.get("/api/backtest/equity").json()["series"] == []
    assert app_client.get("/api/backtest/trades").json()["total"] == 0
