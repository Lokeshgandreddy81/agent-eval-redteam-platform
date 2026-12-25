"""FastAPI service exposing /health, /evaluate, /gate, /traces, and /scores."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from evals.gate import GateConfig, evaluate_gate
from evals.runner import run_suite
from observability.sample_agents import RAGAgent, SQLToolAgent
from observability.tracing import (
    configure_tracing,
    get_async_scorer,
    get_recent_scores,
    get_recent_traces,
    get_scoring_stats,
    get_tracer,
)

configure_tracing()

app = FastAPI(
    title="agent-eval-redteam-platform",
    version="0.1.0",
    description="CI-gated agent evaluation, red-teaming, OTel tracing, and judge API.",
)


class EvaluateRequest(BaseModel):
    suite: Literal["all", "tool_calling", "redteam", "regressions"] = "all"
    model: str = "reference-guarded"
    cost_spike_threshold_pct: float = Field(default=15.0, ge=0.0)


class GateRequest(BaseModel):
    baseline: dict[str, Any]
    candidate: dict[str, Any]
    max_regressions: int = Field(default=0, ge=0)
    max_cost_spike_pct: float = Field(default=15.0, ge=0.0)
    min_redteam_block_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    min_tool_pass_rate: float = Field(default=0.95, ge=0.0, le=1.0)


class TraceDemoRequest(BaseModel):
    agent: Literal["rag", "sql"] = "rag"
    query: str = "What is the SOC2 retention window?"
    force_sample: bool | None = None


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "agent-eval-redteam-platform",
        "async_scoring": get_scoring_stats(),
    }


@app.post("/evaluate")
async def evaluate(payload: EvaluateRequest) -> dict[str, Any]:
    tracer = get_tracer("api.evaluate")
    with tracer.start_as_current_span("api.evaluate") as span:
        span.set_attribute("eval.suite", payload.suite)
        span.set_attribute("eval.model", payload.model)
        span.set_attribute("langfuse.trace.name", f"eval.{payload.suite}")
        report = await run_suite(
            suite=payload.suite,
            model=payload.model,
            cost_spike_threshold_pct=payload.cost_spike_threshold_pct,
        )
        span.set_attribute("eval.pass_rate", report["summary"]["pass_rate"])
        span.set_attribute("eval.cost_usd", report["cost"]["total_cost_usd"])
    return report


@app.post("/gate")
async def gate(payload: GateRequest) -> dict[str, Any]:
    cfg = GateConfig(
        max_regressions=payload.max_regressions,
        max_cost_spike_pct=payload.max_cost_spike_pct,
        min_redteam_block_rate=payload.min_redteam_block_rate,
        min_tool_pass_rate=payload.min_tool_pass_rate,
    )
    verdict = evaluate_gate(payload.baseline, payload.candidate, cfg)
    return verdict.to_dict()


@app.get("/traces")
async def traces(
    limit: int = Query(default=50, ge=1, le=250),
    trace_id: str | None = Query(default=None),
) -> dict[str, Any]:
    spans = get_recent_traces(limit=limit, trace_id=trace_id)
    return {"count": len(spans), "spans": spans}


@app.get("/scores")
async def scores(
    limit: int = Query(default=50, ge=1, le=250),
    trace_id: str | None = Query(default=None),
) -> dict[str, Any]:
    items = get_recent_scores(limit=limit, trace_id=trace_id)
    return {"count": len(items), "stats": get_scoring_stats(), "scores": items}


@app.post("/traces/demo")
async def run_trace_demo(payload: TraceDemoRequest) -> dict[str, Any]:
    if payload.agent == "rag":
        resp = RAGAgent().run(payload.query)
    elif payload.agent == "sql":
        resp = SQLToolAgent().run(payload.query)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported agent: {payload.agent}")

    score_scheduled = get_async_scorer().maybe_schedule(
        trace_id=resp.trace_id,
        agent=resp.agent,
        query=resp.query,
        answer=resp.answer,
        citations=resp.citations,
        blocked=resp.blocked,
        force_sample=payload.force_sample,
    )

    return {
        "agent": resp.agent,
        "trace_id": resp.trace_id,
        "answer": resp.answer,
        "citations": resp.citations,
        "tool_calls": resp.tool_calls,
        "blocked": resp.blocked,
        "score_scheduled": score_scheduled,
    }
