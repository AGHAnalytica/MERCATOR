"""
Tests for LowerPathAnalyzer's feature-store integration: it must REUSE embeddings cached
on each topic row (the live-tick path) and only hit the embedding API for an uncached
batch. The per-cluster summary LLM call is stubbed, so whatever HDBSCAN does with the
points, no network is touched and the assertions are purely about embedding behaviour.
"""

from datetime import UTC, datetime

import pandas as pd

from analytica_mercator.lower_path.lower_path_analyzer import LowerPathAnalyzer

NOW = datetime(2026, 6, 4, 12, 0, 0, tzinfo=UTC)


def _analyzer(monkeypatch):
    # Bypass __init__ (no OpenAI client); stub the only other LLM touchpoint.
    a = LowerPathAnalyzer.__new__(LowerPathAnalyzer)
    monkeypatch.setattr(
        a,
        "_generate_global_trend_summary",
        lambda cid, group, sev: {
            "title": "t",
            "direction": "up",
            "severity": sev,
            "topic_ids": group["topic_id"].tolist(),
        },
    )
    return a


def _topics(with_embedding, n=4):
    rows = []
    for i in range(n):  # >= MIN_CLUSTER_SIZE so HDBSCAN runs without raising
        row = {
            "topic_id": f"t{i}",
            "topic_name": "n",
            "topic_description": "d",
            "date": NOW,
        }
        if with_embedding:
            row["embedding"] = [0.01 * i, 0.02 * i]
        rows.append(row)
    return pd.DataFrame(rows)


def test_reuses_cached_embeddings(monkeypatch):
    a = _analyzer(monkeypatch)

    def _boom(texts):
        raise AssertionError("must not call the embedding API when vectors are cached")

    monkeypatch.setattr(a, "_generate_embeddings_batch", _boom)
    # Cached vectors present -> reuse path -> no embedding API call (and no crash).
    a.process_data(_topics(with_embedding=True))


def test_computes_embeddings_when_absent(monkeypatch):
    a = _analyzer(monkeypatch)
    calls = {"n": 0}

    def _emb(texts):
        calls["n"] += 1
        return [[0.01 * i, 0.02 * i] for i in range(len(texts))]

    monkeypatch.setattr(a, "_generate_embeddings_batch", _emb)
    a.process_data(_topics(with_embedding=False))
    assert calls["n"] == 1  # no cached column -> exactly one batch embed call


def test_too_few_topics_skips_clustering(monkeypatch):
    # Below MIN_CLUSTER_SIZE: short-circuit to empty rather than letting HDBSCAN raise,
    # and without paying for an embedding call.
    a = _analyzer(monkeypatch)

    def _boom(texts):
        raise AssertionError("must not embed when there are too few topics to cluster")

    monkeypatch.setattr(a, "_generate_embeddings_batch", _boom)
    assert a.process_data(_topics(with_embedding=False, n=2)).empty


def test_lower_path_clustering_and_llm_summary_generation(monkeypatch):
    from analytica_mercator.lower_path.global_trend import GlobalTrend

    monkeypatch.setenv("OPENAI_API_KEY", "dummy_key")
    analyzer = LowerPathAnalyzer.build_default(group="sample")

    assert analyzer.process_data(pd.DataFrame(), now=NOW).empty
    assert analyzer.generate_embeddings_batch([]) == []

    monkeypatch.setattr(
        analyzer,
        "_call_openai_api_with_retry",
        lambda prompt, schema: GlobalTrend(
            title="Fed Rate Cut Cycle",
            description="Cluster of dovish central bank signals.",
            direction="up",
        ),
    )

    # Create two well-separated dense clusters of 4 points each so HDBSCAN (which
    # requires >=2 clusters or density separation) assigns cluster IDs 0 and 1
    rows = [
        {
            "topic_id": f"tid_a_{i}",
            "topic_name": f"Fed signal {i}",
            "topic_description": "Dovish monetary policy commentary.",
            "date": NOW,
            "source_weight": 1.0,
            "embedding": [0.0, 0.0, 0.001 * i],
        }
        for i in range(4)
    ] + [
        {
            "topic_id": f"tid_b_{i}",
            "topic_name": f"Oil shock {i}",
            "topic_description": "OPEC production cut announcement.",
            "date": NOW,
            "source_weight": 1.0,
            "embedding": [10.0, 10.0, 10.0 + 0.001 * i],
        }
        for i in range(4)
    ]
    out = analyzer.process_data(pd.DataFrame(rows), now=NOW)
    assert len(out) == 2
    assert (out["title"] == "Fed Rate Cut Cycle").all()
    assert (out["direction"] == "up").all()
    assert (out["n_topics"] == 4).all()
    assert (out["severity"] > 0.0).all()


def test_lower_path_summary_fallback_on_llm_failure(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy_key")
    analyzer = LowerPathAnalyzer.build_default(group="sample")
    analyzer.current_time = NOW

    def boom(prompt, schema):
        raise RuntimeError("LLM timeout")

    monkeypatch.setattr(analyzer, "_call_openai_api_with_retry", boom)
    summary = analyzer._generate_global_trend_summary(
        0, _topics(with_embedding=True, n=3), 3.5
    )
    assert summary["title"] == "Macro aggregation error"
    assert summary["direction"] == "neutral"
    assert summary["severity"] == 3.5
