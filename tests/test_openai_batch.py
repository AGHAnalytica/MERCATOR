"""Offline unit tests for pluggable LLM backends and 4-wave Batch API backtesting."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import BaseModel
from scripts.run_backtest import parse_args

from analytica_mercator.backtesting.batch_runner import BatchBacktestOrchestrator
from analytica_mercator.config._backtesting import HistoricalReplayConfig
from analytica_mercator.core.base_analyzer import BaseAnalyzer, build_openai_client
from analytica_mercator.core.llm_backend import (
    LLMBackend,
    OpenAIBatchLLMBackend,
    RealtimeLLMBackend,
    _build_chat_jsonl_line,
    _write_jsonl_shards,
    build_llm_backend,
)
from analytica_mercator.lower_path.global_trend import GlobalTrend
from analytica_mercator.lower_path.lower_path_analyzer import LowerPathAnalyzer
from analytica_mercator.lower_path.macro_overlay import (
    MacroOverlayAnalyzer,
    _InstrumentEffect,
    _MacroMapping,
)
from analytica_mercator.preprocessing.feature_store import FeatureStore
from analytica_mercator.preprocessing.topic import (
    ExtractedTopic,
    ExtractedTopicImpact,
    ExtractedTopics,
    ExtractedTopicsWithImpacts,
    ExtractedTopicWithImpacts,
)
from analytica_mercator.signal.signal_generator import SignalGenerator
from analytica_mercator.signal.signal_log import SignalLog
from analytica_mercator.upper_path.models import InstrumentMapping, TickerImpact
from analytica_mercator.upper_path.upper_path_analyzer import UpperPathAnalyzer

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class _DummyOutput(BaseModel):
    label: str
    score: float


class _FakeBatchOpenAIClient:
    """In-memory fake mimicking ``openai.OpenAI`` Files + Batches API endpoints."""

    def __init__(self, handler: Any, *, polls_before_complete: int = 1) -> None:
        self._handler = handler
        self._polls_before_complete = polls_before_complete
        self._file_seq = 0
        self._batch_seq = 0
        self._uploaded_files: dict[str, bytes] = {}
        self._output_files: dict[str, str] = {}
        self._batches: dict[str, dict[str, Any]] = {}
        self.upload_calls = 0
        self.create_calls = 0
        self.retrieve_calls = 0

        self.files = self
        self.batches = self

    def create(self, **kwargs: Any) -> Any:
        """Handle both ``files.create(...)`` and ``batches.create(...)``."""
        if "file" in kwargs:
            self.upload_calls += 1
            self._file_seq += 1
            file_id = f"file_{self._file_seq}"
            self._uploaded_files[file_id] = kwargs["file"].read()
            return MagicMock(id=file_id)

        self.create_calls += 1
        self._batch_seq += 1
        batch_id = f"batch_{self._batch_seq}"
        input_file_id = kwargs["input_file_id"]
        endpoint = kwargs["endpoint"]
        self._batches[batch_id] = {
            "id": batch_id,
            "input_file_id": input_file_id,
            "endpoint": endpoint,
            "polls": 0,
            "status": "in_progress",
            "output_file_id": None,
            "error_file_id": None,
        }
        return MagicMock(id=batch_id, status="in_progress")

    def retrieve(self, batch_id: str) -> Any:
        """Advance poll counter and materialize handler outputs on completion."""
        self.retrieve_calls += 1
        state = self._batches[batch_id]
        state["polls"] += 1
        if state["polls"] >= self._polls_before_complete:
            if state["output_file_id"] is None:
                raw_input = self._uploaded_files[state["input_file_id"]].decode("utf-8")
                requests_list = [
                    json.loads(line) for line in raw_input.splitlines() if line.strip()
                ]
                out_lines = self._handler(state["endpoint"], requests_list)
                out_id = f"out_{batch_id}"
                self._output_files[out_id] = "\n".join(out_lines) + "\n"
                state["output_file_id"] = out_id
            state["status"] = "completed"
        return MagicMock(
            id=batch_id,
            status=state["status"],
            output_file_id=state["output_file_id"],
            error_file_id=state["error_file_id"],
            request_counts=MagicMock(completed=1, total=1, failed=0),
        )

    def content(self, file_id: str) -> Any:
        """Return stored output file text."""
        return MagicMock(text=self._output_files[file_id])


def test_write_jsonl_shards_respects_request_and_byte_limits(tmp_path: Path) -> None:
    """Split JSONL payloads across shards when request or byte limits are reached."""
    lines = [json.dumps({"i": i, "pad": "x" * 30}) for i in range(5)]

    by_count = _write_jsonl_shards(
        lines, tmp_path / "count", "stage", max_requests=2, max_bytes=10_000
    )
    assert len(by_count) == 3

    by_bytes = _write_jsonl_shards(
        lines, tmp_path / "bytes", "stage", max_requests=100, max_bytes=100
    )
    assert len(by_bytes) >= 3


def test_openai_batch_backend_structured_embeddings_and_resume(tmp_path: Path) -> None:
    """Submit, poll, parse structured + embedding batches, and resume from manifest."""

    def handler(endpoint: str, reqs: list[dict[str, Any]]) -> list[str]:
        out: list[str] = []
        for req in reqs:
            cid = req["custom_id"]
            if endpoint == "/v1/chat/completions":
                assert req["body"]["response_format"]["type"] == "json_schema"
                assert req["body"]["response_format"]["json_schema"]["strict"] is True
                if cid == "bad_status":
                    out.append(
                        json.dumps(
                            {
                                "custom_id": cid,
                                "response": {"status_code": 500, "body": {}},
                            }
                        )
                    )
                elif cid == "refused":
                    out.append(
                        json.dumps(
                            {
                                "custom_id": cid,
                                "response": {
                                    "status_code": 200,
                                    "body": {
                                        "choices": [
                                            {
                                                "message": {
                                                    "content": None,
                                                    "refusal": "declined",
                                                }
                                            }
                                        ]
                                    },
                                },
                            }
                        )
                    )
                else:
                    payload = json.dumps({"label": f"ok_{cid}", "score": 0.75})
                    out.append(
                        json.dumps(
                            {
                                "custom_id": cid,
                                "response": {
                                    "status_code": 200,
                                    "body": {
                                        "choices": [{"message": {"content": payload}}]
                                    },
                                },
                            }
                        )
                    )
            else:
                texts = req["body"]["input"]
                data = [
                    {"index": idx, "embedding": [float(idx + 1), 0.5]}
                    for idx, _ in enumerate(texts)
                ]
                out.append(
                    json.dumps(
                        {
                            "custom_id": cid,
                            "response": {"status_code": 200, "body": {"data": data}},
                        }
                    )
                )
        return out

    sleeps: list[float] = []
    client = _FakeBatchOpenAIClient(handler, polls_before_complete=2)
    backend = OpenAIBatchLLMBackend(
        client=client,  # type: ignore[arg-type]
        batch_dir=tmp_path / "batches",
        llm_model="gpt-5-nano",
        embedding_model="text-embedding-3-small",
        embedding_batch_size=2,
        poll_interval_seconds=0.1,
        max_requests_per_batch=2,
        sleep_fn=sleeps.append,
    )

    items = [("a", "p1"), ("b", "p2"), ("bad_status", "p3"), ("refused", "p4")]
    parsed = backend.parse_structured_batch(items, _DummyOutput, stage="s1")

    assert set(parsed.keys()) == {"a", "b"}
    assert parsed["a"] == _DummyOutput(label="ok_a", score=0.75)
    assert client.upload_calls == 2  # 4 items with max_requests=2 -> 2 shards
    assert len(sleeps) >= 1

    # Second run resumes from manifest & local output files with zero new API uploads
    prev_uploads = client.upload_calls
    prev_creates = client.create_calls
    parsed_again = backend.parse_structured_batch(items, _DummyOutput, stage="s1")
    assert parsed_again == parsed
    assert client.upload_calls == prev_uploads
    assert client.create_calls == prev_creates

    # Embeddings packed 2 per JSONL line -> 3 items = 2 embedding chunks
    embs = backend.embed_batch(
        [("t1", "txt1"), ("t2", "txt2"), ("t3", "txt3")], stage="e1"
    )
    assert set(embs.keys()) == {"t1", "t2", "t3"}
    assert embs["t1"] == [1.0, 0.5]
    assert embs["t2"] == [2.0, 0.5]
    assert embs["t3"] == [1.0, 0.5]


def test_openai_batch_backend_raises_on_failed_batch(tmp_path: Path) -> None:
    """Raise RuntimeError if an OpenAI Batch shard terminates with failed status."""
    mock_client = MagicMock()
    mock_client.files.create.return_value = MagicMock(id="file_1")
    mock_client.batches.create.return_value = MagicMock(
        id="batch_1", status="in_progress"
    )
    mock_client.batches.retrieve.return_value = MagicMock(
        id="batch_1",
        status="failed",
        output_file_id=None,
        error_file_id=None,
        request_counts=MagicMock(completed=0, total=1, failed=1),
    )

    backend = OpenAIBatchLLMBackend(
        client=mock_client,
        batch_dir=tmp_path / "fail_batches",
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RuntimeError, match="status 'failed'"):
        backend.parse_structured_batch([("x", "prompt")], _DummyOutput, stage="fail")


def test_realtime_backend_and_factory_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify RealtimeLLMBackend execution and ``build_llm_backend`` factory."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    analyzer = BaseAnalyzer.__new__(BaseAnalyzer)
    analyzer.max_workers = 1
    analyzer.request_delay = 0.0
    analyzer.client = MagicMock()
    analyzer.client.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[0.2, 0.8])]
    )

    def fake_parse(prompt: str, schema: type[BaseModel]) -> BaseModel:
        if "fail" in prompt:
            raise RuntimeError("transient")
        return _DummyOutput(label="rt", score=1.0)

    analyzer._call_openai_api_with_retry = fake_parse  # type: ignore[method-assign]
    rt = RealtimeLLMBackend(analyzer=analyzer)

    res = rt.parse_structured_batch(
        [("ok", "good"), ("bad", "fail")], _DummyOutput, stage="rt_stage"
    )
    assert res == {"ok": _DummyOutput(label="rt", score=1.0)}
    assert rt.embed_batch([("e1", "hello")], stage="rt_emb") == {"e1": [0.2, 0.8]}

    assert isinstance(build_llm_backend("realtime"), RealtimeLLMBackend)
    assert isinstance(
        build_llm_backend("batch", batch_dir=tmp_path), OpenAIBatchLLMBackend
    )
    with pytest.raises(ValueError, match="Unsupported llm_mode"):
        build_llm_backend("invalid")  # type: ignore[arg-type]


class _ScriptedBackend(LLMBackend):
    """Deterministic in-memory LLMBackend driving all 4 orchestrator waves offline."""

    def __init__(self) -> None:
        self.stages_called: list[str] = []
        self.system_prompts_seen: dict[str, str | None] = {}
        self.user_prompts_seen: dict[str, list[str]] = {}

    def parse_structured_batch(
        self,
        items: Sequence[tuple[str, str]],
        schema: type[SchemaT],
        *,
        stage: str,
        system_prompt: str | None = None,
    ) -> dict[str, SchemaT]:
        self.stages_called.append(stage)
        self.system_prompts_seen[stage] = system_prompt
        self.user_prompts_seen[stage] = [prompt for _, prompt in items]
        out: dict[str, Any] = {}
        for cid, _ in items:
            if schema is ExtractedTopicsWithImpacts:
                if cid == "empty_doc":
                    out[cid] = ExtractedTopicsWithImpacts(topics=[])
                else:
                    out[cid] = ExtractedTopicsWithImpacts(
                        topics=[
                            ExtractedTopicWithImpacts(
                                name=f"Apple AI event {cid}",
                                description="Apple expands AI server orders.",
                                impacts=[
                                    ExtractedTopicImpact(ticker="AAPL", sentiment=0.8),
                                    ExtractedTopicImpact(ticker="FAKE", sentiment=1.0),
                                ],
                            )
                        ]
                    )
            elif schema is ExtractedTopics:
                out[cid] = ExtractedTopics(
                    topics=[
                        ExtractedTopic(
                            name=f"Apple AI event {cid}",
                            description="Apple expands AI server orders.",
                        )
                    ]
                )
            elif schema is InstrumentMapping:
                # Includes one valid ticker (quantized 0.8 -> 1.0) + one unknown ticker
                out[cid] = InstrumentMapping(
                    impacts=[
                        TickerImpact(ticker="AAPL", sentiment=0.8),
                        TickerImpact(ticker="FAKE", sentiment=1.0),
                    ]
                )
            elif schema is GlobalTrend:
                out[cid] = GlobalTrend(
                    title="AI Infrastructure Expansion",
                    description="Tech leaders increase data center spending.",
                    direction="up",
                )
            elif schema is _MacroMapping:
                out[cid] = _MacroMapping(
                    effects=[
                        _InstrumentEffect(
                            ticker="AAPL",
                            effect="tailwind",
                            strength=0.9,
                            rationale="AI cycle supports Apple demand.",
                        )
                    ]
                )
        return out

    def embed_batch(
        self, items: Sequence[tuple[str, str]], *, stage: str
    ) -> dict[str, list[float]]:
        self.stages_called.append(stage)
        # Two tight separated clusters (3+3) so HDBSCAN forms genuine macro clusters
        out: dict[str, list[float]] = {}
        for idx, (cid, _) in enumerate(items):
            if idx < 3:
                out[cid] = [1.0 + idx * 0.001, 0.0, 0.0]
            else:
                out[cid] = [-1.0 - (idx - 3) * 0.001, 0.0, 0.0]
        return out


def test_four_wave_batch_orchestrator_end_to_end(tmp_path: Path) -> None:
    """Exercise all 4 batch waves producing FeatureStore and multi-variant SignalLog."""
    backend = _ScriptedBackend()
    store = FeatureStore(
        path=str(tmp_path / "hist_features.parquet"), max_window_hours=1_000_000.0
    )
    signal_log = SignalLog(path=str(tmp_path / "hist_signals.parquet"))

    upper = UpperPathAnalyzer.__new__(UpperPathAnalyzer)
    upper.valid_tickers = {"AAPL", "MSFT"}
    upper.available_instruments = {"AAPL": "Apple Inc.", "MSFT": "Microsoft Corp."}
    upper._mapping_failures = []

    lower = LowerPathAnalyzer.__new__(LowerPathAnalyzer)
    lower.instrument_path = None
    lower.group = "sample"

    macro = MacroOverlayAnalyzer.__new__(MacroOverlayAnalyzer)
    macro.valid_tickers = {"AAPL", "MSFT"}
    macro.available_instruments = {"AAPL": "Apple Inc.", "MSFT": "Microsoft Corp."}

    variants = [
        {
            "name": "baseline_16h",
            "model": "baseline",
            "window_hours": 16.0,
            "params": {"half_life_hours": 12.0, "kappa_scale": 0.8},
        },
        {
            "name": "dcim_16h",
            "model": "dcim",
            "window_hours": 16.0,
            "params": {
                "half_life_hours": 12.0,
                "beta_penalty": 0.2,
                "gamma_consensus": 0.3,
                "delta_velocity": 0.25,
                "kappa_scale": 0.7,
                "recent_window_hours": 1.5,
            },
        },
    ]
    orchestrator = BatchBacktestOrchestrator(
        backend=backend,
        store=store,
        signal_log=signal_log,
        upper=upper,
        lower=lower,
        macro=macro,
        signal=SignalGenerator(),
        variants=variants,
        replay_config=HistoricalReplayConfig(
            llm_mode="batch",
            single_pass_extraction=False,
            tick_frequency="1D",
            decision_hour_utc=16,
            decision_minute_utc=0,
            decision_timezone="America/New_York",
            signal_flush_every=10,
            skip_empty_windows=True,
        ),
        source_weights={"Reuters": 0.95, "Bloomberg": 1.0},
    )

    articles = pd.DataFrame(
        [
            {
                "doc_hash": f"doc_{i}",
                "source": "Reuters" if i % 2 == 0 else "Bloomberg",
                "date": datetime(2024, 5, 10, 12 + i, 0, tzinfo=UTC),
                "title": f"Apple AI update {i}",
                "content": f"Apple ($AAPL) expands AI supply chain detail {i}.",
            }
            for i in range(6)
        ]
    )

    result = orchestrator.run_full_pipeline(
        articles_df=articles,
        start_date="2024-05-10",
        end_date="2024-05-10",
    )

    assert result["cached_topics"] == 6
    cached = store.load()
    assert len(cached) == 6
    # Unknown ticker FAKE filtered out; sentiment 0.8 quantized to 1.0
    assert cached.iloc[0]["impacts"] == [{"instrument": "AAPL", "sentiment": 1.0}]

    signals_df = result["signals_df"]
    assert len(signals_df) == 2  # baseline_16h + dcim_16h for AAPL
    assert set(signals_df["variant"]) == {"baseline_16h", "dcim_16h"}
    assert (signals_df["signal"] == "UP").all()
    assert (signals_df["macro_context"] == "AGREE").all()
    assert backend.stages_called == [
        "wave1_topics",
        "wave2_embeddings",
        "wave2_impacts",
        "wave3_global_trends",
        "wave4_macro_overlay",
    ]

    # Idempotent re-run performs zero additional LLM calls
    prev_stages = list(backend.stages_called)
    assert orchestrator.ingest_historical_articles(articles_df=articles) == 0
    orchestrator.replay_ticks(start_date="2024-05-10", end_date="2024-05-10")
    assert backend.stages_called == prev_stages


def test_run_backtest_cli_parses_llm_mode_and_batch_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify ``scripts/run_backtest.py`` parses ``--llm-mode`` and ``--batch-dir``."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_backtest.py",
            "--llm-mode",
            "batch",
            "--batch-dir",
            str(tmp_path / "b"),
            "--skip-pybroker",
        ],
    )
    args = parse_args()
    assert args.llm_mode == "batch"
    assert args.batch_dir == tmp_path / "b"
    assert args.skip_pybroker is True


def test_openai_batch_backend_isolates_different_runs_and_sets_reasoning_effort(
    tmp_path: Path,
) -> None:
    """Different prompt sets in the same ``batch_dir`` must not collide on manifests."""
    captured_bodies: list[dict[str, Any]] = []

    def handler(endpoint: str, reqs: list[dict[str, Any]]) -> list[str]:
        out: list[str] = []
        for req in reqs:
            captured_bodies.append(req["body"])
            payload = json.dumps({"label": f"ok_{req['custom_id']}", "score": 1.0})
            out.append(
                json.dumps(
                    {
                        "custom_id": req["custom_id"],
                        "response": {
                            "status_code": 200,
                            "body": {"choices": [{"message": {"content": payload}}]},
                        },
                    }
                )
            )
        return out

    client = _FakeBatchOpenAIClient(handler, polls_before_complete=1)
    backend = OpenAIBatchLLMBackend(
        client=client,  # type: ignore[arg-type]
        batch_dir=tmp_path / "shared_batches",
        llm_model="gpt-5-nano",
        reasoning_effort="low",
        sleep_fn=lambda _: None,
    )

    first = backend.parse_structured_batch([("p1", "january")], _DummyOutput, stage="w")
    second = backend.parse_structured_batch([("p2", "full")], _DummyOutput, stage="w")

    assert set(first.keys()) == {"p1"}
    assert set(second.keys()) == {"p2"}
    assert client.create_calls == 2
    assert captured_bodies[0]["reasoning_effort"] == "low"

    # Non-reasoning models must omit reasoning_effort
    non_reasoning_line = json.loads(
        _build_chat_jsonl_line(
            "id1",
            "hello",
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            reasoning_effort="low",
        )
    )
    assert "reasoning_effort" not in non_reasoning_line["body"]


def test_batch_orchestrator_truncates_oversized_article_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truncate giant SEC filings to ``max_article_chars`` before building prompts."""
    from analytica_mercator.config import config

    monkeypatch.setattr(config.hyperparams.models, "max_article_chars", 500)

    seen_prompts: list[str] = []

    class _CaptureBackend(_ScriptedBackend):
        def parse_structured_batch(
            self,
            items: Sequence[tuple[str, str]],
            schema: type[SchemaT],
            *,
            stage: str,
            system_prompt: str | None = None,
        ) -> dict[str, SchemaT]:
            if stage in ("wave1_topics", "wave1_single_pass"):
                seen_prompts.extend(prompt for _, prompt in items)
            return super().parse_structured_batch(
                items, schema, stage=stage, system_prompt=system_prompt
            )

    backend = _CaptureBackend()
    store = FeatureStore(
        path=str(tmp_path / "features.parquet"), max_window_hours=1_000_000.0
    )
    upper = UpperPathAnalyzer.__new__(UpperPathAnalyzer)
    upper.valid_tickers = {"AAPL"}
    upper.available_instruments = {"AAPL": "Apple Inc."}
    upper._mapping_failures = []

    orchestrator = BatchBacktestOrchestrator(
        backend=backend,
        store=store,
        signal_log=SignalLog(path=str(tmp_path / "signals.parquet")),
        upper=upper,
        lower=LowerPathAnalyzer.__new__(LowerPathAnalyzer),
        macro=MacroOverlayAnalyzer.__new__(MacroOverlayAnalyzer),
        signal=SignalGenerator(),
    )

    giant_df = pd.DataFrame(
        [
            {
                "doc_hash": "giant_1",
                "source": "SEC EDGAR",
                "date": datetime(2025, 1, 15, 14, 0, tzinfo=UTC),
                "title": "AAPL Form 8-K",
                "content": "A" * 100_000,
            }
        ]
    )
    orchestrator.ingest_historical_articles(articles_df=giant_df)
    assert len(seen_prompts) == 1
    assert len(seen_prompts[0]) < 5_000


def test_single_pass_shortlists_active_wave4_and_empty_hash_ledger(
    tmp_path: Path,
) -> None:
    """Verify single-pass 3-wave flow, candidate shortlisting, active-only Wave 4,
    system/user prefix separation, and zero-topic doc_hash persistence.
    """
    backend = _ScriptedBackend()
    store = FeatureStore(
        path=str(tmp_path / "hist_features.parquet"), max_window_hours=1_000_000.0
    )
    signal_log = SignalLog(path=str(tmp_path / "hist_signals.parquet"))

    # Large synthetic universe (>40 tickers) to exercise candidate shortlisting
    big_avail = {f"T{i:03d}": f"Synthetic Corp {i}" for i in range(60)}
    big_avail["AAPL"] = "Apple Inc."
    big_avail["MSFT"] = "Microsoft Corporation"
    big_avail["SPY"] = "SPDR S&P 500 ETF Trust"

    upper = UpperPathAnalyzer.__new__(UpperPathAnalyzer)
    upper.valid_tickers = set(big_avail.keys())
    upper.available_instruments = big_avail
    upper._mapping_failures = []

    lower = LowerPathAnalyzer.__new__(LowerPathAnalyzer)
    lower.instrument_path = None
    lower.group = "sample"

    macro = MacroOverlayAnalyzer.__new__(MacroOverlayAnalyzer)
    macro.valid_tickers = set(big_avail.keys())
    macro.available_instruments = big_avail

    orchestrator = BatchBacktestOrchestrator(
        backend=backend,
        store=store,
        signal_log=signal_log,
        upper=upper,
        lower=lower,
        macro=macro,
        signal=SignalGenerator(),
        variants=[
            {
                "name": "baseline_16h",
                "model": "baseline",
                "window_hours": 16.0,
                "params": {"half_life_hours": 12.0, "kappa_scale": 0.8},
            }
        ],
        replay_config=HistoricalReplayConfig(
            llm_mode="batch",
            single_pass_extraction=True,
            tick_frequency="B",
            decision_hour_utc=16,
            decision_minute_utc=0,
            decision_timezone="America/New_York",
        ),
        source_weights={"Reuters": 0.95},
    )

    articles = pd.DataFrame(
        [
            {
                "doc_hash": f"doc_{i}",
                "source": "Reuters",
                "date": datetime(2025, 1, 15, 10 + i, 0, tzinfo=UTC),
                "title": f"Apple AI update {i}",
                "content": f"Apple Inc. (NASDAQ: AAPL) expands server capacity {i}.",
            }
            for i in range(6)
        ]
        + [
            {
                "doc_hash": "empty_doc",
                "source": "Reuters",
                "date": datetime(2025, 1, 15, 12, 0, tzinfo=UTC),
                "title": "Market Holiday Notice",
                "content": "Exchanges observe a standard holiday schedule today.",
            }
        ]
    )

    res = orchestrator.run_full_pipeline(
        articles_df=articles, start_date="2025-01-15", end_date="2025-01-15"
    )
    assert res["cached_topics"] == 6
    # Single-pass skips wave2_impacts completely!
    assert backend.stages_called == [
        "wave1_single_pass",
        "wave2_embeddings",
        "wave3_global_trends",
        "wave4_macro_overlay",
    ]
    # Static system prompt passed separately for prefix caching
    assert backend.system_prompts_seen["wave1_single_pass"]
    assert backend.system_prompts_seen["wave4_macro_overlay"]

    # Candidate shortlist excluded unrelated T000..T059 tickers while keeping AAPL + SPY
    w1_prompt = backend.user_prompts_seen["wave1_single_pass"][0]
    assert "- AAPL: Apple Inc." in w1_prompt
    assert "- T050:" not in w1_prompt

    # Wave 4 MacroOverlay ONLY receives active instrument AAPL, not all 63 tickers!
    w4_prompt = backend.user_prompts_seen["wave4_macro_overlay"][0]
    assert "- AAPL — Apple Inc." in w4_prompt
    assert "MSFT" not in w4_prompt
    assert "T000" not in w4_prompt

    # Zero-topic doc_hash was recorded in ledger -> re-run makes zero LLM calls
    prev_len = len(backend.stages_called)
    assert orchestrator.ingest_historical_articles(articles_df=articles) == 0
    assert len(backend.stages_called) == prev_len


def test_build_openai_client_supports_ollama_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow local OpenAI-compatible Ollama servers via ``OPENAI_BASE_URL`` without
    requiring a paid OpenAI API key.
    """
    from analytica_mercator.config import config

    monkeypatch.setattr(config.hyperparams.models, "base_url", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://192.168.1.50:11434/v1")

    client = build_openai_client()
    assert str(client.base_url).rstrip("/") == "http://192.168.1.50:11434/v1"
    assert client.api_key == "ollama"

    # System/user split verified in Batch JSONL line helper
    line = json.loads(
        _build_chat_jsonl_line(
            "id1",
            "user text",
            model="gpt-5-nano",
            response_format={"type": "json_object"},
            reasoning_effort="minimal",
            system_prompt="static system rules",
        )
    )
    assert line["body"]["messages"] == [
        {"role": "system", "content": "static system rules"},
        {"role": "user", "content": "user text"},
    ]
    assert line["body"]["reasoning_effort"] == "minimal"
