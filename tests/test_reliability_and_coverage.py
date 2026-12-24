"""Offline tests for reliability fixes, atomic I/O, retries, and edge-case coverage."""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pandas as pd
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel

from analytica_mercator.backtesting.data_loader import BacktestDataLoader
from analytica_mercator.backtesting.engine import PyBrokerBacktester
from analytica_mercator.backtesting.replayer import HistoricalReplayer
from analytica_mercator.config._backtesting import (
    HistoricalReplayConfig,
    PyBrokerStrategyConfig,
)
from analytica_mercator.core.base_analyzer import (
    BaseAnalyzer,
    _is_transient_openai_error,
)
from analytica_mercator.core.parquet_io import (
    deserialize_json_cell,
    read_raw_parquet,
    serialize_json_cell,
    write_raw_parquet,
)
from analytica_mercator.lower_path.lower_path_analyzer import LowerPathAnalyzer
from analytica_mercator.lower_path.macro_overlay import MacroOverlay
from analytica_mercator.preprocessing.feature_ingestor import FeatureIngestor
from analytica_mercator.preprocessing.feature_store import FeatureStore
from analytica_mercator.preprocessing.topic_extractor import TopicExtractor
from analytica_mercator.signal.signal_generator import SignalGenerator, _as_id_list
from analytica_mercator.signal.signal_log import SignalLog
from analytica_mercator.tick.tick_runner import TickRunner
from analytica_mercator.upper_path.upper_path_analyzer import UpperPathAnalyzer


class _SampleSchema(BaseModel):
    value: str


def test_parquet_io_serialization_and_atomic_write(tmp_path: Path) -> None:
    """Cover all parquet_io branches including atomic write and temp cleanup."""
    assert serialize_json_cell('["a"]') == '["a"]'
    assert serialize_json_cell(None, empty_default="[]") == "[]"
    assert serialize_json_cell(float("nan"), empty_default="[]") == "[]"
    assert serialize_json_cell(np.array([1, 2])) == "[1, 2]"
    assert serialize_json_cell(("x", "y")) == '["x", "y"]'
    assert serialize_json_cell({"only"}) == '["only"]'

    assert deserialize_json_cell(np.array([3, 4])) == [3, 4]
    assert deserialize_json_cell("[1, 2]") == [1, 2]
    assert deserialize_json_cell("{broken", error_default=[]) == []
    assert deserialize_json_cell(["raw"]) == ["raw"]

    empty_path = tmp_path / "nested" / "empty.parquet"
    assert read_raw_parquet(str(empty_path), ["a", "b"]).empty
    write_raw_parquet(pd.DataFrame(columns=["a", "b"]), str(empty_path), ["a", "b"])
    assert empty_path.exists()
    assert read_raw_parquet(str(empty_path), ["a", "b"]).empty
    assert list(empty_path.parent.glob("*.tmp")) == []

    # Verify atomic write cleans up its temp file on failure
    broken_path = tmp_path / "nested" / "fail.parquet"
    with (
        patch.object(pd.DataFrame, "to_parquet", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        write_raw_parquet(pd.DataFrame([{"a": 1}]), str(broken_path), ["a"])
    assert not broken_path.exists()
    assert list(broken_path.parent.glob("*.tmp")) == []


def test_is_transient_openai_error_covers_timeout_connection_and_5xx() -> None:
    """Classify timeouts, connection errors, 5xx, and transient 429s as retryable."""
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_500 = httpx.Response(500, request=req)
    resp_429 = httpx.Response(429, request=req)

    assert _is_transient_openai_error(APITimeoutError(request=req)) is True
    assert _is_transient_openai_error(APIConnectionError(request=req)) is True
    assert (
        _is_transient_openai_error(
            InternalServerError("server error", response=resp_500, body=None)
        )
        is True
    )
    assert (
        _is_transient_openai_error(
            RateLimitError("tpm limit", response=resp_429, body=None)
        )
        is True
    )

    exhausted = RateLimitError(
        "no credits",
        response=resp_429,
        body={"error": {"code": "credit_balance_exhausted"}},
    )
    assert _is_transient_openai_error(exhausted) is False
    assert _is_transient_openai_error(ValueError("bad input")) is False


def test_call_openai_api_rejects_empty_or_refused_parsed_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise ValueError when OpenAI returns parsed=None (e.g. model refusal)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    analyzer = BaseAnalyzer.__new__(BaseAnalyzer)
    mock_client = MagicMock()
    mock_message = MagicMock(parsed=None, refusal="Policy refusal")
    mock_client.beta.chat.completions.parse.return_value = MagicMock(
        choices=[MagicMock(message=mock_message)]
    )
    analyzer.client = mock_client

    with pytest.raises(ValueError, match="Policy refusal"):
        analyzer._call_openai_api_with_retry("prompt", _SampleSchema)


def test_lower_path_embeddings_retries_on_transient_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry OpenAI embedding batches on transient APITimeoutError."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    analyzer = LowerPathAnalyzer.__new__(LowerPathAnalyzer)
    req = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = [
        APITimeoutError(request=req),
        MagicMock(data=[MagicMock(embedding=[0.5, 0.25])]),
    ]
    analyzer.client = mock_client

    with patch("tenacity.nap.time.sleep"):
        result = analyzer.generate_embeddings_batch(["Fed holds rates steady"])

    assert result == [[0.5, 0.25]]
    assert mock_client.embeddings.create.call_count == 2


def test_upper_path_window_frame_excludes_future_articles() -> None:
    """Ensure ``score_variants`` never includes articles published after ``now``."""
    now = datetime(2026, 6, 4, 12, 0, tzinfo=UTC)
    mapped = pd.DataFrame(
        [
            {
                "instrument": "AAPL",
                "sentiment": 1.0,
                "date": now - timedelta(hours=2),
                "source_name": "Bloomberg",
                "source_weight": 1.0,
                "topic_id": "past-1",
            },
            {
                "instrument": "AAPL",
                "sentiment": -1.0,
                "date": now + timedelta(hours=3),
                "source_name": "Reuters",
                "source_weight": 1.0,
                "topic_id": "future-1",
            },
        ]
    )
    analyzer = UpperPathAnalyzer.__new__(UpperPathAnalyzer)
    variants = [
        {
            "name": "baseline_16h",
            "model": "baseline",
            "window_hours": 16.0,
            "params": {"half_life_hours": 12.0, "kappa_scale": 0.8},
        }
    ]
    scored = analyzer.score_variants(mapped, variants=variants, now=now)
    assert len(scored) == 1
    assert scored.iloc[0]["topic_ids"] == ["past-1"]
    assert scored.iloc[0]["severity"] > 0.0


def test_feature_ingestor_remembers_zero_topic_articles_in_session(
    tmp_path: Path,
) -> None:
    """Avoid re-sending 0-topic noise articles to the LLM on repeated ingest calls."""
    calls: list[list[str]] = []

    class _EmptyExtractor:
        def extract_topics(self, df: pd.DataFrame) -> pd.DataFrame:
            calls.append(df["doc_hash"].astype(str).tolist())
            return pd.DataFrame()

    store = FeatureStore(path=str(tmp_path / "fs.parquet"), max_window_hours=36.0)
    ingestor = FeatureIngestor(
        store=store,
        extractor=_EmptyExtractor(),  # type: ignore[arg-type]
        upper=MagicMock(),
        lower=MagicMock(),
    )
    articles = pd.DataFrame(
        [
            {
                "doc_hash": "noise-1",
                "source_name": "Reuters",
                "date": datetime(2026, 6, 4, 10, 0, tzinfo=UTC),
                "title": "Noise",
                "content": "Irrelevant chatter",
            }
        ]
    )
    assert ingestor.ingest(articles) == 0
    assert ingestor.ingest(articles) == 0
    assert calls == [["noise-1"]]
    assert store.load().empty


def test_tick_runner_empty_impacts_and_deferred_flush(tmp_path: Path) -> None:
    """Handle topics without impacts and support ``defer_log_flush=True``."""
    now = datetime(2026, 6, 4, 12, 0, tzinfo=UTC)
    store = FeatureStore(path=str(tmp_path / "fs.parquet"), max_window_hours=36.0)
    store.add(
        pd.DataFrame(
            [
                {
                    "doc_hash": "h1",
                    "topic_id": "t1",
                    "topic_name": "Macro only",
                    "topic_description": "desc",
                    "date": now - timedelta(hours=1),
                    "source_name": "Reuters",
                    "source_weight": 0.9,
                    "embedding": [0.1, 0.2],
                    "impacts": [],
                }
            ]
        ),
        now=now,
    )
    log = SignalLog(path=str(tmp_path / "sig.parquet"))
    runner = TickRunner(
        store=store,
        upper=UpperPathAnalyzer.__new__(UpperPathAnalyzer),
        lower=MagicMock(),
        macro=MagicMock(),
        signal=SignalGenerator(),
        log=log,
        variants=[
            {
                "name": "baseline_16h",
                "model": "baseline",
                "window_hours": 16.0,
                "params": {"half_life_hours": 12.0, "kappa_scale": 0.8},
            }
        ],
    )
    assert runner.run(now=now).empty

    # Add an impacted topic and test deferred flush
    store.add(
        pd.DataFrame(
            [
                {
                    "doc_hash": "h2",
                    "topic_id": "t2",
                    "topic_name": "Apple launch",
                    "topic_description": "desc",
                    "date": now - timedelta(hours=1),
                    "source_name": "Reuters",
                    "source_weight": 0.9,
                    "embedding": [0.1, 0.2],
                    "impacts": [{"instrument": "AAPL", "sentiment": 1.0}],
                }
            ]
        ),
        now=now,
    )
    runner.lower.process_data = MagicMock(return_value=pd.DataFrame())
    runner.macro.build = MagicMock(return_value=MacroOverlay())

    out = runner.run(now=now, defer_log_flush=True)
    assert len(out) == 1
    assert log.buffered_count == 1
    assert log.load().empty
    assert log.flush() == 1
    assert len(log.load()) == 1


def test_signal_generator_topic_overlap_veto_and_as_id_list() -> None:
    """Exercise ``_as_id_list`` variants, empty trends, overlap alignment, and veto."""
    assert _as_id_list(["t1"]) == ["t1"]
    assert _as_id_list("['t1', 't2']") == ["t1", "t2"]
    assert _as_id_list("not-valid-python{") == []
    assert _as_id_list(12345) == []

    gen = SignalGenerator()
    assert gen.generate(pd.DataFrame()).empty

    trends = pd.DataFrame(
        [
            {
                "instrument": "AAPL",
                "severity": 0.2,
                "direction": "up",
                "topic_ids": ["t1", "t2"],
            },
            {
                "instrument": "MSFT",
                "severity": 0.6,
                "direction": "up",
                "topic_ids": ["t3"],
            },
        ]
    )
    global_trends = pd.DataFrame(
        [
            {
                "title": "Rate hike shock",
                "direction": "down",
                "severity": "bad-number",
                "topic_ids": ["t1", "t2"],
            },
            {
                "title": "Cloud boom",
                "direction": "up",
                "severity": 10.0,
                "topic_ids": ["t3"],
            },
            {
                "title": "Empty cluster",
                "direction": "up",
                "severity": 5.0,
                "topic_ids": [],
            },
        ]
    )
    signals = gen.generate(trends, global_trends, macro_overlay=None).set_index(
        "instrument"
    )
    assert signals.loc["AAPL", "macro_context"] == "CONFLICT"
    assert signals.loc["AAPL", "signal"] == "NEUTRAL"
    assert "veto" in signals.loc["AAPL", "rationale"]
    assert signals.loc["MSFT", "macro_context"] == "AGREE"
    assert signals.loc["MSFT", "signal"] == "UP"


def test_topic_extractor_edge_cases(caplog: pytest.LogCaptureFixture) -> None:
    """Cover empty input, missing date column, blank rows, and LLM errors."""
    extractor = TopicExtractor.__new__(TopicExtractor)
    extractor.max_workers = 1
    extractor.request_delay = 0.0

    assert extractor.extract_topics(pd.DataFrame()).empty

    caplog.set_level(logging.WARNING)
    articles = pd.DataFrame(
        [
            {"doc_hash": "blank", "title": "  ", "content": ""},
            {"doc_hash": "fail", "title": "Fed meeting", "content": "Rates steady."},
        ]
    )
    with patch.object(
        extractor, "_call_openai_api_with_retry", side_effect=RuntimeError("boom")
    ):
        out = extractor.extract_topics(articles)

    assert out.empty
    assert "No date column found" in caplog.text


def test_replayer_dst_timezone_schedule_and_buy_delay_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Convert NYSE 16:00 local close to 20:00 UTC in summer and 21:00 UTC in winter."""
    store = FeatureStore(path=str(tmp_path / "fs.parquet"), max_window_hours=1e6)
    log = SignalLog(path=str(tmp_path / "sig.parquet"))
    runner = TickRunner(
        store=store,
        upper=UpperPathAnalyzer.__new__(UpperPathAnalyzer),
        lower=MagicMock(),
        macro=MagicMock(),
        signal=SignalGenerator(),
        log=log,
        variants=[
            {
                "name": "baseline_16h",
                "model": "baseline",
                "window_hours": 16.0,
                "params": {},
            }
        ],
    )
    replayer = HistoricalReplayer(
        store=store,
        ingestor=MagicMock(),
        tick_runner=runner,
        signal_log=log,
        replay_config=HistoricalReplayConfig(
            tick_frequency="1D",
            decision_hour_utc=16,
            decision_minute_utc=0,
            decision_timezone="America/New_York",
            skip_empty_windows=False,
        ),
    )
    dummy_topics = pd.DataFrame([{"date": pd.Timestamp("2024-01-15T12:00:00Z")}])
    winter = replayer.generate_replay_schedule(
        start_date="2024-01-15",
        end_date="2024-01-15",
        cached_topics_df=dummy_topics,
    )
    summer = replayer.generate_replay_schedule(
        start_date="2024-07-15",
        end_date="2024-07-15",
        cached_topics_df=dummy_topics,
    )
    assert winter == [datetime(2024, 1, 15, 21, 0, tzinfo=UTC)]
    assert summer == [datetime(2024, 7, 15, 20, 0, tzinfo=UTC)]

    # Verify buy_delay=0 emits a look-ahead bias warning
    caplog.set_level(logging.WARNING, logger="analytica_mercator.backtesting.engine")
    loader = BacktestDataLoader(
        xfinlink_dir=tmp_path / "xfl",
        market_prices_dir=tmp_path / "mkt",
    )
    bt = PyBrokerBacktester(
        data_loader=loader,
        strategy_config=PyBrokerStrategyConfig(buy_delay=0),
    )
    bt._build_pybroker_config()
    assert "look-ahead" in caplog.text
