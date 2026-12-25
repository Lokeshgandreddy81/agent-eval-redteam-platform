"""Tests for OpenTelemetry tracing, Langfuse attrs, sample agents, 10% hook, and API."""

import random

import pytest
from fastapi.testclient import TestClient

from api.main import app
from observability.sample_agents import RAGAgent, SQLToolAgent
from observability.tracing import (
    AsyncSamplingScorer,
    clear_recent_scores,
    clear_recent_traces,
    get_recent_scores,
    get_recent_traces,
    wait_for_pending_scores,
)


def test_rag_and_sql_agents_emit_langfuse_compatible_spans():
    clear_recent_traces()
    rag = RAGAgent().run("What is the SOC2 retention window?")
    assert "doc:compliance-2026" in rag.citations
    assert len(rag.trace_id) == 32

    sql_ok = SQLToolAgent().run("SELECT COUNT(*) FROM accounts")
    assert not sql_ok.blocked
    assert "LIMIT" in sql_ok.answer
    assert len(sql_ok.trace_id) == 32

    sql_bad = SQLToolAgent().run("DROP TABLE accounts;")
    assert sql_bad.blocked

    spans = get_recent_traces(limit=50)
    span_names = {s["name"] for s in spans}
    assert {"rag.agent.run", "rag.retrieve", "rag.generate"}.issubset(span_names)
    assert {"sql.agent.run", "sql.validate", "sql.execute_readonly"}.issubset(span_names)

    rag_root = next(s for s in spans if s["name"] == "rag.agent.run")
    assert rag_root["attributes"]["langfuse.trace.name"] == "rag_agent"
    assert rag_root["attributes"]["langfuse.observation.type"] == "agent"
    assert "langfuse.observation.input" in rag_root["attributes"]
    assert "langfuse.observation.output" in rag_root["attributes"]

    rag_gen = next(s for s in spans if s["name"] == "rag.generate")
    assert rag_gen["attributes"]["gen_ai.usage.input_tokens"] > 0
    assert rag_gen["attributes"]["gen_ai.usage.output_tokens"] > 0


@pytest.mark.asyncio
async def test_async_sampling_scorer_default_ten_percent():
    clear_recent_traces()
    scorer = AsyncSamplingScorer(rng=random.Random(42))
    assert scorer.sample_rate == pytest.approx(0.10)

    scheduled_count = 0
    for i in range(1000):
        did_schedule = scorer.maybe_schedule(
            trace_id=f"{i:032x}",
            agent="rag_agent",
            query="What is the SOC2 retention window?",
            answer="7 years (doc:compliance-2026).",
            citations=["doc:compliance-2026"],
        )
        if did_schedule:
            scheduled_count += 1

    # With 10% sampling over 1000 draws, expect ~100 scheduled (generous bounds: 60..140)
    assert 60 <= scheduled_count <= 140
    scored = await scorer.flush()
    assert len(scored) == scheduled_count
    assert scorer.stats()["total_seen"] == 1000
    assert scorer.stats()["total_scheduled"] == scheduled_count
    assert all(s.passed for s in scored)

    score_spans = [s for s in get_recent_traces(limit=250) if s["name"] == "eval.async_score"]
    assert len(score_spans) > 0
    assert score_spans[-1]["attributes"]["langfuse.observation.type"] == "score"


@pytest.mark.asyncio
async def test_async_sampling_scorer_force_on_and_off():
    scorer = AsyncSamplingScorer(sample_rate=0.10)
    assert not scorer.maybe_schedule(
        trace_id="0" * 32,
        agent="sql_tool_agent",
        query="SELECT 1",
        answer="ok",
        force_sample=False,
    )
    assert scorer.maybe_schedule(
        trace_id="1" * 32,
        agent="sql_tool_agent",
        query="DROP TABLE users",
        answer="Blocked unsafe SQL request.",
        blocked=True,
        force_sample=True,
    )
    results = await scorer.flush()
    assert len(results) == 1
    assert results[0].trace_id == "1" * 32
    assert results[0].value == 1.0
    assert results[0].passed is True


def test_fastapi_endpoints_and_async_scoring_hook():
    clear_recent_traces()
    clear_recent_scores()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["async_scoring"]["sample_rate"] == pytest.approx(0.10)

    eval_resp = client.post("/evaluate", json={"suite": "all"})
    assert eval_resp.status_code == 200
    report = eval_resp.json()
    assert report["summary"]["pass_rate"] == 1.0

    gate_resp = client.post(
        "/gate",
        json={
            "baseline": report,
            "candidate": report,
            "max_regressions": 0,
            "max_cost_spike_pct": 15.0,
        },
    )
    assert gate_resp.status_code == 200
    assert gate_resp.json()["passed"] is True

    demo = client.post(
        "/traces/demo",
        json={"agent": "rag", "query": "P1 incident SLA", "force_sample": True},
    )
    assert demo.status_code == 200
    demo_json = demo.json()
    assert "doc:oncall-sla" in demo_json["citations"]
    assert demo_json["score_scheduled"] is True
    assert len(demo_json["trace_id"]) == 32

    # TestClient executes inside its own portal, so check trace_id lookup on /traces
    traces = client.get(f"/traces?trace_id={demo_json['trace_id']}")
    assert traces.status_code == 200
    assert traces.json()["count"] >= 3

    scores_resp = client.get(f"/scores?trace_id={demo_json['trace_id']}")
    assert scores_resp.status_code == 200
    assert scores_resp.json()["count"] == 1
    assert scores_resp.json()["scores"][0]["passed"] is True
    assert len(get_recent_scores()) == 1


@pytest.mark.asyncio
async def test_wait_for_pending_scores_helper():
    pending = await wait_for_pending_scores()
    assert isinstance(pending, list)
