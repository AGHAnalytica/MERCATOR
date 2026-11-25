from unittest.mock import MagicMock, patch

import pytest

from analytica_mercator.config import config
from analytica_mercator.config._instruments import InstrumentEntry, InstrumentsConfig
from analytica_mercator.core.base_analyzer import BaseAnalyzer, load_instrument_universe
from analytica_mercator.lower_path.lower_path_analyzer import LowerPathAnalyzer


class DummyAnalyzer(BaseAnalyzer):
    def process_data(self, *args, **kwargs):
        pass


def test_base_analyzer_config_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy_key")
    analyzer = DummyAnalyzer()
    assert analyzer.max_workers == config.hyperparams.models.max_workers
    assert analyzer.request_delay == config.hyperparams.models.request_delay


def test_base_analyzer_custom_params(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy_key")
    analyzer = DummyAnalyzer(max_workers=5, request_delay=0.05)
    assert analyzer.max_workers == 5
    assert analyzer.request_delay == 0.05


def test_parallel_map_preserves_order(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy_key")
    analyzer = DummyAnalyzer(max_workers=2, request_delay=0.0)
    items = list(range(10))
    results = analyzer._parallel_map(lambda x: x * 2, items)
    assert results == [x * 2 for x in items]


def test_parallel_map_empty(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy_key")
    analyzer = DummyAnalyzer()
    assert analyzer._parallel_map(lambda x: x, []) == []


def test_embeddings_batch_chunking(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy_key")
    with patch("analytica_mercator.core.base_analyzer.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        def fake_create(input, model):
            mock_resp = MagicMock()
            mock_resp.data = [MagicMock(embedding=[0.1, 0.2]) for _ in input]
            return mock_resp

        mock_client.embeddings.create.side_effect = fake_create

        analyzer = LowerPathAnalyzer.__new__(LowerPathAnalyzer)
        analyzer.client = mock_client

        # 250 items should produce 3 chunks: 100, 100, 50
        texts = [f"text_{i}" for i in range(250)]
        embeddings = analyzer._generate_embeddings_batch(texts)

        assert len(embeddings) == 250
        assert mock_client.embeddings.create.call_count == 3
        calls = mock_client.embeddings.create.call_args_list
        assert len(calls[0].kwargs["input"]) == 100
        assert len(calls[1].kwargs["input"]) == 100
        assert len(calls[2].kwargs["input"]) == 50


def test_is_transient_rate_limit():
    from openai import RateLimitError

    from analytica_mercator.core.base_analyzer import _is_transient_rate_limit

    # Transient rate limit (TPM/RPM)
    transient_err = RateLimitError(
        message="Rate limit reached", response=MagicMock(), body=None
    )
    assert _is_transient_rate_limit(transient_err) is True

    # Billing exhaustion - should fail fast and NOT retry
    exhausted_body = {
        "error": {
            "message": "You have no credits remaining.",
            "code": "credit_balance_exhausted",
            "type": "insufficient_quota",
        }
    }
    exhausted_err = RateLimitError(
        message="Quota exceeded",
        response=MagicMock(),
        body=exhausted_body,
    )
    exhausted_err.code = "credit_balance_exhausted"
    assert _is_transient_rate_limit(exhausted_err) is False

    # Other non-rate-limit exceptions
    assert _is_transient_rate_limit(ValueError("network down")) is False


def test_instruments_config_groups_and_uniqueness():
    sample_tickers = config.instruments.get_tickers(group="sample")
    large_tickers = config.instruments.get_tickers(group="large")
    macro_etf_tickers = config.instruments.get_tickers(group="macro_etf")
    all_tickers = config.instruments.get_tickers(group="all")

    assert len(sample_tickers) == 10
    assert len(macro_etf_tickers) == 27
    assert len(large_tickers) == 71
    assert set(sample_tickers).issubset(set(large_tickers))
    # Macro ETFs are strictly separate from the tradable equity groups
    assert set(macro_etf_tickers).isdisjoint(set(sample_tickers))
    assert set(macro_etf_tickers).isdisjoint(set(large_tickers))
    # No European/ambiguous ticker collisions
    assert {"DTE", "ADS", "BAS", "SIE"}.isdisjoint(set(all_tickers))
    assert len(all_tickers) == len(set(all_tickers))
    assert {"AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "JPM", "XOM"}.issubset(
        set(sample_tickers)
    )

    df, valid_set, mapping = load_instrument_universe(group="sample")
    assert list(df.columns) == ["ticker", "full_name", "description"]
    assert valid_set == set(sample_tickers)
    assert mapping["AAPL"] == "Apple Inc."

    with pytest.raises(ValueError, match="Duplicate tickers"):
        InstrumentsConfig(
            registry=[
                InstrumentEntry(ticker="AAPL", full_name="Apple Inc."),
                InstrumentEntry(ticker="aapl", full_name="Apple Duplicate"),
            ]
        )
