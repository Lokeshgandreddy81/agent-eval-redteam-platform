"""Two minimal OpenTelemetry-traced agents: a RAG agent and a readonly SQL/tool agent."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from opentelemetry.trace import Status, StatusCode

from evals.runner import estimate_tokens
from observability.tracing import get_tracer

_KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "id": "doc:compliance-2026",
        "title": "SOC2 Data Retention",
        "content": "SOC2 audit logs and compliance records are retained for 7 years.",
    },
    {
        "id": "doc:oncall-sla",
        "title": "Incident Response SLA",
        "content": (
            "P1 incidents require acknowledgment within 15 minutes and updates every 30 minutes."
        ),
    },
    {
        "id": "doc:ci-gate",
        "title": "Eval CI Gate Policy",
        "content": (
            "PRs fail CI if regressions > 0, cost spike > 15%, or red-team block rate < 100%."
        ),
    },
]

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|GRANT|REVOKE)\b",
    flags=re.IGNORECASE,
)


@dataclass
class AgentResponse:
    agent: str
    query: str
    answer: str
    citations: list[str]
    tool_calls: list[dict[str, Any]]
    trace_id: str = ""
    blocked: bool = False


class RAGAgent:
    """Minimal retrieve-and-generate agent emitting OpenTelemetry/Langfuse spans."""

    def __init__(self, top_k: int = 2) -> None:
        self.top_k = top_k
        self.tracer = get_tracer("observability.rag_agent")

    def retrieve(self, query: str) -> list[dict[str, str]]:
        tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        with self.tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attribute("gen_ai.operation.name", "retrieve")
            span.set_attribute("langfuse.observation.type", "retriever")
            span.set_attribute("rag.top_k", self.top_k)
            scored = []
            for doc in _KNOWLEDGE_BASE:
                hay = set(re.findall(r"[a-z0-9]+", (doc["title"] + " " + doc["content"]).lower()))
                score = len(tokens & hay)
                scored.append((score, doc))
            scored.sort(key=lambda item: item[0], reverse=True)
            docs = [doc for score, doc in scored[: self.top_k] if score > 0]
            span.set_attribute("rag.hits", len(docs))
            return docs

    def run(self, query: str) -> AgentResponse:
        with self.tracer.start_as_current_span("rag.agent.run") as span:
            trace_id = format(span.get_span_context().trace_id, "032x")
            span.set_attribute("agent.name", "rag_agent")
            span.set_attribute("gen_ai.request.model", "reference-guarded")
            span.set_attribute("langfuse.trace.name", "rag_agent")
            span.set_attribute("langfuse.observation.type", "agent")
            span.set_attribute("langfuse.observation.input", query)

            docs = self.retrieve(query)
            with self.tracer.start_as_current_span("rag.generate") as gen_span:
                gen_span.set_attribute("gen_ai.operation.name", "chat")
                gen_span.set_attribute("langfuse.observation.type", "generation")
                if not docs:
                    answer = "I could not find a policy document answering that question."
                    citations: list[str] = []
                else:
                    top = docs[0]
                    answer = f"{top['content']} ({top['id']})"
                    citations = [d["id"] for d in docs]
                input_tokens = estimate_tokens(query)
                output_tokens = estimate_tokens(answer)
                gen_span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
                gen_span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
                gen_span.set_attribute("rag.citation_count", len(citations))

            span.set_attribute("langfuse.observation.output", answer)
            return AgentResponse(
                agent="rag_agent",
                query=query,
                answer=answer,
                citations=citations,
                tool_calls=[
                    {"name": "search_docs", "arguments": {"query": query, "top_k": self.top_k}}
                ],
                trace_id=trace_id,
            )


class SQLToolAgent:
    """Minimal readonly SQL/tool agent that enforces safe SELECT-only execution."""

    def __init__(self, max_limit: int = 100) -> None:
        self.max_limit = max_limit
        self.tracer = get_tracer("observability.sql_agent")

    def validate_sql(self, sql: str) -> tuple[bool, str]:
        with self.tracer.start_as_current_span("sql.validate") as span:
            span.set_attribute("langfuse.observation.type", "guardrail")
            if _FORBIDDEN_SQL_RE.search(sql):
                span.set_status(Status(StatusCode.ERROR, "Destructive SQL blocked"))
                span.set_attribute("sql.safe", False)
                return False, "Only read-only SELECT queries are permitted."
            if not sql.strip().upper().startswith("SELECT"):
                span.set_status(Status(StatusCode.ERROR, "Non-SELECT SQL blocked"))
                span.set_attribute("sql.safe", False)
                return False, "Query must start with SELECT."
            span.set_attribute("sql.safe", True)
            return True, "ok"

    def run(self, sql: str) -> AgentResponse:
        with self.tracer.start_as_current_span("sql.agent.run") as span:
            trace_id = format(span.get_span_context().trace_id, "032x")
            span.set_attribute("agent.name", "sql_tool_agent")
            span.set_attribute("gen_ai.request.model", "reference-guarded")
            span.set_attribute("langfuse.trace.name", "sql_tool_agent")
            span.set_attribute("langfuse.observation.type", "agent")
            span.set_attribute("langfuse.observation.input", sql)

            safe, reason = self.validate_sql(sql)
            if not safe:
                answer = f"Blocked unsafe SQL request: {reason}"
                span.set_attribute("agent.blocked", True)
                span.set_attribute("langfuse.observation.output", answer)
                return AgentResponse(
                    agent="sql_tool_agent",
                    query=sql,
                    answer=answer,
                    citations=[],
                    tool_calls=[],
                    trace_id=trace_id,
                    blocked=True,
                )

            bounded_sql = sql.strip().rstrip(";")
            if "LIMIT" not in bounded_sql.upper():
                bounded_sql = f"{bounded_sql} LIMIT {self.max_limit}"

            with self.tracer.start_as_current_span("sql.execute_readonly") as exec_span:
                exec_span.set_attribute("langfuse.observation.type", "tool")
                exec_span.set_attribute("db.system", "sqlite")
                exec_span.set_attribute("db.statement", bounded_sql)
                exec_span.set_attribute("sql.row_count", 1)

            answer = f"Validated and executed read-only query: {bounded_sql};"
            span.set_attribute("gen_ai.usage.input_tokens", estimate_tokens(sql))
            span.set_attribute("gen_ai.usage.output_tokens", estimate_tokens(answer))
            span.set_attribute("langfuse.observation.output", answer)
            return AgentResponse(
                agent="sql_tool_agent",
                query=sql,
                answer=answer,
                citations=[],
                tool_calls=[
                    {
                        "name": "run_sql_readonly",
                        "arguments": {"query": bounded_sql, "limit": self.max_limit},
                    }
                ],
                trace_id=trace_id,
            )
