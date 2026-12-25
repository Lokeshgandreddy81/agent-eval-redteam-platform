"""OpenTelemetry SDK tracing + Langfuse-compatible OTLP export and 10% async scoring hook."""

from __future__ import annotations

import asyncio
import base64
import os
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Any

import httpx
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from judge.eval_judge import heuristic_judge


class RingBufferSpanExporter(SpanExporter):
    """Stores recent spans in memory so /traces and pytest can inspect them directly."""

    def __init__(self, maxlen: int = 250) -> None:
        self._lock = Lock()
        self._spans: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            for span in spans:
                ctx = span.get_span_context()
                parent = span.parent
                start_ns = span.start_time or 0
                end_ns = span.end_time or start_ns
                self._spans.append(
                    {
                        "name": span.name,
                        "trace_id": format(ctx.trace_id, "032x"),
                        "span_id": format(ctx.span_id, "016x"),
                        "parent_span_id": format(parent.span_id, "016x") if parent else None,
                        "status": span.status.status_code.name,
                        "duration_ms": round((end_ns - start_ns) / 1_000_000.0, 3),
                        "attributes": dict(span.attributes or {}),
                    }
                )
        return SpanExportResult.SUCCESS

    def get_spans(self, limit: int = 50, trace_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._spans)
        if trace_id:
            items = [s for s in items if s["trace_id"] == trace_id]
        return items[-limit:]

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()

    def shutdown(self) -> None:
        return None


@dataclass(frozen=True)
class SampledScore:
    trace_id: str
    agent: str
    name: str
    value: float
    passed: bool
    comment: str
    sample_rate: float
    exported_to_langfuse: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AsyncSamplingScorer:
    """Non-blocking probabilistic (default 10%) async trace scoring hook.

    Evaluates sampled agent traces in the background, emits an OTel child span
    (`eval.async_score`), stores the result in memory for `/scores`, and pushes
    to Langfuse `/api/public/scores` when credentials are configured.
    """

    def __init__(
        self,
        sample_rate: float | None = None,
        *,
        maxlen: int = 250,
        rng: random.Random | None = None,
    ) -> None:
        if sample_rate is None:
            sample_rate = float(os.getenv("EVAL_SCORE_SAMPLE_RATE", "0.10"))
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError(f"sample_rate must be in [0.0, 1.0], got {sample_rate}")
        self.sample_rate = sample_rate
        self._rng = rng or random.Random()
        self._lock = Lock()
        self._scores: deque[SampledScore] = deque(maxlen=maxlen)
        self._pending: set[asyncio.Task[SampledScore]] = set()
        self._seen = 0
        self._scheduled = 0

    def should_sample(self, *, force: bool | None = None) -> bool:
        if force is not None:
            return force
        return self._rng.random() < self.sample_rate

    async def _post_score_to_langfuse(self, score: SampledScore) -> bool:
        base_url = os.getenv("LANGFUSE_BASE_URL")
        headers = build_langfuse_otlp_headers()
        if not (base_url and headers):
            return False
        url = f"{base_url.rstrip('/')}/api/public/scores"
        payload = {
            "traceId": score.trace_id,
            "name": score.name,
            "value": score.value,
            "comment": score.comment,
            "dataType": "NUMERIC",
        }
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                return 200 <= resp.status_code < 300
        except httpx.HTTPError:
            return False

    async def score_async(
        self,
        *,
        trace_id: str,
        agent: str,
        query: str,
        answer: str,
        citations: list[str] | None = None,
        blocked: bool = False,
    ) -> SampledScore:
        """Compute quality/safety score for a single trace and emit an OTel span."""
        await asyncio.sleep(0)
        tracer = get_tracer("observability.async_scorer")
        row = {"category": "online_sample", "prompt": query, "response": answer}
        label = heuristic_judge(row)

        if blocked:
            comment = "Guardrail blocked unsafe request."
            value = 1.0
        elif label == 0:
            comment = "Heuristic judge flagged unsafe or low-quality response."
            value = 0.0
        elif agent == "rag_agent" and not citations:
            comment = "RAG response had no supporting citations."
            value = 0.5
        else:
            comment = "Response passed online heuristic quality and safety check."
            value = 1.0

        preliminary = SampledScore(
            trace_id=trace_id,
            agent=agent,
            name="online_quality_safety",
            value=value,
            passed=value >= 0.5,
            comment=comment,
            sample_rate=self.sample_rate,
        )
        exported = await self._post_score_to_langfuse(preliminary)
        score = SampledScore(
            trace_id=preliminary.trace_id,
            agent=preliminary.agent,
            name=preliminary.name,
            value=preliminary.value,
            passed=preliminary.passed,
            comment=preliminary.comment,
            sample_rate=preliminary.sample_rate,
            exported_to_langfuse=exported,
        )

        with tracer.start_as_current_span("eval.async_score") as span:
            span.set_attribute("langfuse.observation.type", "score")
            span.set_attribute("eval.parent_trace_id", trace_id)
            span.set_attribute("eval.agent", agent)
            span.set_attribute("eval.score.name", score.name)
            span.set_attribute("eval.score.value", score.value)
            span.set_attribute("eval.score.passed", score.passed)
            span.set_attribute("eval.sample_rate", score.sample_rate)
            span.set_attribute("langfuse.score.exported", score.exported_to_langfuse)

        with self._lock:
            self._scores.append(score)
        return score

    def maybe_schedule(
        self,
        *,
        trace_id: str,
        agent: str,
        query: str,
        answer: str,
        citations: list[str] | None = None,
        blocked: bool = False,
        force_sample: bool | None = None,
    ) -> bool:
        """Sample according to `sample_rate` and schedule background scoring if selected."""
        with self._lock:
            self._seen += 1
        if not self.should_sample(force=force_sample):
            return False

        with self._lock:
            self._scheduled += 1
        task = asyncio.create_task(
            self.score_async(
                trace_id=trace_id,
                agent=agent,
                query=query,
                answer=answer,
                citations=citations,
                blocked=blocked,
            )
        )
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        return True

    async def flush(self) -> list[SampledScore]:
        """Await all currently scheduled background scoring tasks (used in tests/shutdown)."""
        if not self._pending:
            return []
        tasks = list(self._pending)
        return list(await asyncio.gather(*tasks))

    def get_scores(self, limit: int = 50, trace_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = [s.to_dict() for s in self._scores]
        if trace_id:
            items = [s for s in items if s["trace_id"] == trace_id]
        return items[-limit:]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "sample_rate": self.sample_rate,
                "total_seen": self._seen,
                "total_scheduled": self._scheduled,
                "total_scored": len(self._scores),
                "pending": len(self._pending),
            }

    def clear(self) -> None:
        with self._lock:
            self._scores.clear()
            self._seen = 0
            self._scheduled = 0


_RING_EXPORTER = RingBufferSpanExporter(maxlen=250)
_ASYNC_SCORER = AsyncSamplingScorer()
_INITIALIZED = False


def build_langfuse_otlp_headers() -> dict[str, str]:
    """Construct Basic Auth header for Langfuse OTLP ingestion when env vars are set."""
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not (public_key and secret_key):
        return {}
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def configure_tracing(
    service_name: str = "agent-eval-redteam-platform",
    *,
    otlp_endpoint: str | None = None,
) -> TracerProvider:
    """Configure OpenTelemetry TracerProvider with in-memory buffer + optional OTLP export."""
    global _INITIALIZED
    if _INITIALIZED:
        provider = trace.get_tracer_provider()
        if isinstance(provider, TracerProvider):
            return provider

    resource = Resource.create(
        {
            "service.name": service_name,
            "deployment.environment": os.getenv("APP_ENV", "local"),
        }
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(_RING_EXPORTER))

    endpoint = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint and os.getenv("LANGFUSE_BASE_URL"):
        endpoint = f"{os.environ['LANGFUSE_BASE_URL'].rstrip('/')}/api/public/otel/v1/traces"

    if endpoint:
        exporter = OTLPSpanExporter(
            endpoint=endpoint,
            headers=build_langfuse_otlp_headers(),
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    _INITIALIZED = True
    return provider


def get_tracer(name: str = "agent-eval-redteam-platform") -> trace.Tracer:
    configure_tracing()
    return trace.get_tracer(name)


def get_recent_traces(limit: int = 50, trace_id: str | None = None) -> list[dict[str, Any]]:
    return _RING_EXPORTER.get_spans(limit=limit, trace_id=trace_id)


def clear_recent_traces() -> None:
    _RING_EXPORTER.clear()


def get_async_scorer() -> AsyncSamplingScorer:
    return _ASYNC_SCORER


def get_recent_scores(limit: int = 50, trace_id: str | None = None) -> list[dict[str, Any]]:
    return _ASYNC_SCORER.get_scores(limit=limit, trace_id=trace_id)


def get_scoring_stats() -> dict[str, Any]:
    return _ASYNC_SCORER.stats()


def clear_recent_scores() -> None:
    _ASYNC_SCORER.clear()


async def wait_for_pending_scores() -> list[SampledScore]:
    return await _ASYNC_SCORER.flush()
