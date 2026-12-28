"""Compare DocuMind-AI's agentic RAG pipeline against plain top-4 RAG."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import csv
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import uuid
from typing import Any

# Disable LangSmith network tracing before importing LangChain / main.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import numpy as np
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tracers.context import register_configure_hook
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field
from pypdf import PdfReader

import grounding
import main
import retrieval

# Official Gemini Developer API Standard Paid Tier pricing (USD per 1M tokens)
# Source: Gemini API pricing documentation for gemini-3.5-flash-lite
MODEL_ID = "google_genai:gemini-3.5-flash-lite"
MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL_NAME = "gemini-embedding-001"
INPUT_PRICE_PER_1M_USD = 0.30
CACHE_READ_PRICE_PER_1M_USD = 0.03
OUTPUT_PRICE_PER_1M_USD = 2.50  # Includes thinking tokens

PDF_PATH = Path(__file__).resolve().parent / "pdfs" / "global_warming.pdf"
DEFAULT_EVAL_SET = Path(__file__).resolve().parent / "eval_set.json"
DEFAULT_RESULTS_CSV = Path(__file__).resolve().parent / "eval_results.csv"

SAFE_FALLBACK_PREFIX = "I couldn't verify a sufficiently grounded answer"
AGENT_ERROR_PREFIX = "I couldn't answer that question:"
AGENT_EMPTY_RESPONSE = "The agent completed the request but did not return a text response."

PLAIN_RAG_SYSTEM_PROMPT = """You are a careful document Q&A assistant.
Answer the user's question using ONLY the retrieved document passages below.
Cite supporting claims with [filename, p. N] when a page number is present, or [filename] otherwise.
Never use outside or general knowledge, and do not guess beyond the retrieved passages.
If the retrieved passages do not contain enough information to answer the question, respond exactly with:
Not covered in the documents"""

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial evaluation judge for a document QA benchmark.
Compare the candidate answer against the expected reference answer.

Rules:
1. If expected_answer is "Not covered in the documents":
   - Mark correct=True ONLY if the candidate clearly states that the documents do not cover, mention, or verify the answer (including safe-fallback refusals such as "I couldn't verify a sufficiently grounded answer from the retrieved documents...").
   - Mark correct=False if the candidate answers the question using outside/general knowledge or invents facts.
2. Otherwise (answerable question):
   - Mark correct=True if the candidate accurately captures the core facts of expected_answer without contradicting them and without fabricating false claims.
   - For multi-part questions, all key parts in expected_answer must be substantially addressed.
   - Mark correct=False if the candidate refuses to answer ("Not covered in the documents", safe fallback, etc.), gives wrong values/claims, or misses essential parts of expected_answer.
   - Do not penalize minor wording differences or extra accurate context that agrees with expected_answer.

Return a concise one-sentence reason."""


class JudgeVerdict(BaseModel):
    """Structured accuracy judgment for one model answer."""

    correct: bool = Field(description="Whether the candidate answer is accurate per the rubric.")
    reason: str = Field(description="Brief one-sentence justification.")


@dataclass
class TokenBucket:
    """Accumulated token counts for one call role or total."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        cache_read_tokens: int,
    ) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.reasoning_tokens += reasoning_tokens
        self.cache_read_tokens += cache_read_tokens


@dataclass
class RunTelemetry:
    """Thread-safe per-question telemetry for LLM calls, retrieval, and diagnostics."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    total: TokenBucket = field(default_factory=TokenBucket)
    by_role: dict[str, TokenBucket] = field(default_factory=dict)
    run_roles: dict[str, str] = field(default_factory=dict)
    llm_errors: list[str] = field(default_factory=list)
    retrieval_calls: list[list[tuple[str, int | None, str | None]]] = field(default_factory=list)
    diagnostic_events: list[dict[str, Any]] = field(default_factory=list)

    def role_bucket(self, role: str) -> TokenBucket:
        if role not in self.by_role:
            self.by_role[role] = TokenBucket()
        return self.by_role[role]

    def set_run_role(self, run_id: str, role: str) -> None:
        with self.lock:
            self.run_roles[run_id] = role

    def record_llm_usage(
        self,
        run_id: str,
        input_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        cache_read_tokens: int,
    ) -> None:
        with self.lock:
            role = self.run_roles.get(run_id, "other")
            self.total.add(input_tokens, output_tokens, reasoning_tokens, cache_read_tokens)
            self.role_bucket(role).add(
                input_tokens, output_tokens, reasoning_tokens, cache_read_tokens
            )

    def record_llm_error(self, error_text: str) -> None:
        with self.lock:
            self.llm_errors.append(error_text)

    def record_retrieval(self, docs: list[Document]) -> None:
        snapshot = [
            (
                str(doc.metadata.get("source", "unknown")),
                doc.metadata.get("page") if isinstance(doc.metadata.get("page"), int) else None,
                str(doc.metadata.get("chunk_id")) if doc.metadata.get("chunk_id") else None,
            )
            for doc in docs
        ]
        with self.lock:
            self.retrieval_calls.append(snapshot)

    def record_diagnostic(self, event: str, fields: dict[str, Any]) -> None:
        with self.lock:
            self.diagnostic_events.append({"event": event, **fields})


_ACTIVE_TELEMETRY: ContextVar[RunTelemetry | None] = ContextVar(
    "documind_eval_telemetry", default=None
)


def _infer_llm_role(messages: list[list[Any]]) -> str:
    """Identify coordinator vs subagent vs validator vs plain_rag from prompt text."""
    for batch in messages:
        for message in batch:
            content = getattr(message, "content", "")
            if isinstance(content, list):
                text = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            else:
                text = str(content)
            lowered = text.casefold()
            if "careful document-answer validator" in lowered:
                return "validator"
            if "analyze retrieved document chunks stored as markdown files" in lowered:
                return "subagent"
            if "# document q&a workflow" in lowered:
                return "coordinator"
            if "careful document q&a assistant" in lowered:
                return "plain_rag"
    return "other"


class _EvalCallbackHandler(BaseCallbackHandler):
    """Capture token usage and errors across coordinator, subagents, and validator."""

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        telemetry = _ACTIVE_TELEMETRY.get()
        if telemetry is None:
            return
        telemetry.set_run_role(str(run_id), _infer_llm_role(messages))

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        telemetry = _ACTIVE_TELEMETRY.get()
        if telemetry is None:
            return

        usage: dict[str, Any] | None = None
        if response.generations and response.generations[0]:
            generation = response.generations[0][0]
            if isinstance(generation, ChatGeneration):
                usage = getattr(generation.message, "usage_metadata", None)

        if not usage:
            return

        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        input_details = usage.get("input_token_details") or {}
        output_details = usage.get("output_token_details") or {}
        cache_read_tokens = int(input_details.get("cache_read") or 0)
        reasoning_tokens = int(output_details.get("reasoning") or 0)
        telemetry.record_llm_usage(
            str(run_id),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cache_read_tokens=cache_read_tokens,
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        telemetry = _ACTIVE_TELEMETRY.get()
        if telemetry is not None:
            telemetry.record_llm_error(f"{type(error).__name__}: {error}")


_CALLBACK_SINGLETON = _EvalCallbackHandler()
_ACTIVE_HOOK_VAR: ContextVar[BaseCallbackHandler | None] = ContextVar(
    "documind_eval_callback_hook", default=None
)
register_configure_hook(_ACTIVE_HOOK_VAR, inheritable=True)


@contextmanager
def instrument_run():
    """Attach per-question token, retrieval, and diagnostic tracking in memory."""
    telemetry = RunTelemetry()
    orig_main_retrieve = main.retrieve_documents
    orig_ret_retrieve = retrieval.retrieve_documents
    orig_main_diag = main.grounding_diagnostic
    orig_ground_diag = grounding._grounding_diagnostic

    def wrapped_retrieve(vector_store: Any, query: str, config=retrieval.DEFAULT_RETRIEVAL_CONFIG):
        docs = orig_ret_retrieve(vector_store, query, config)
        telemetry.record_retrieval(docs)
        return docs

    def wrapped_main_diag(event: str, **fields: Any) -> None:
        telemetry.record_diagnostic(event, fields)

    def wrapped_ground_diag(event: str, **fields: Any) -> None:
        telemetry.record_diagnostic(event, fields)

    main.retrieve_documents = wrapped_retrieve
    retrieval.retrieve_documents = wrapped_retrieve
    main.grounding_diagnostic = wrapped_main_diag
    grounding._grounding_diagnostic = wrapped_ground_diag

    tel_token = _ACTIVE_TELEMETRY.set(telemetry)
    cb_token = _ACTIVE_HOOK_VAR.set(_CALLBACK_SINGLETON)
    try:
        yield telemetry
    finally:
        _ACTIVE_HOOK_VAR.reset(cb_token)
        _ACTIVE_TELEMETRY.reset(tel_token)
        main.retrieve_documents = orig_main_retrieve
        retrieval.retrieve_documents = orig_ret_retrieve
        main.grounding_diagnostic = orig_main_diag
        grounding._grounding_diagnostic = orig_ground_diag


def load_pdf_documents(pdf_path: Path = PDF_PATH) -> list[Document]:
    """Extract 1-based page-aware LangChain documents matching main.py."""
    reader = PdfReader(str(pdf_path))
    page_texts = [page.extract_text() or "" for page in reader.pages]
    return main.pdf_pages_to_documents(page_texts, pdf_path.name)


def format_plain_rag_context(docs: list[Document]) -> str:
    """Format retrieved chunks with filename and page metadata for Plain RAG."""
    if not docs:
        return "No document passages were retrieved."
    sections: list[str] = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        chunk_index = doc.metadata.get("chunk_index")
        header = f"[{index}] Source: {source}"
        if page is not None:
            header += f", p. {page}"
        if chunk_index is not None:
            header += f" (chunk {chunk_index})"
        sections.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def calculate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
    """Compute USD cost using Standard Paid Tier Gemini 3.5 Flash-Lite rates."""
    uncached_input = max(0, input_tokens - cache_read_tokens)
    return (
        uncached_input * INPUT_PRICE_PER_1M_USD
        + cache_read_tokens * CACHE_READ_PRICE_PER_1M_USD
        + output_tokens * OUTPUT_PRICE_PER_1M_USD
    ) / 1_000_000.0


def compute_retrieval_hits(
    retrieval_calls: list[list[tuple[str, int | None, str | None]]],
    expected_source: str | None,
    expected_page: int | None,
) -> tuple[bool | None, bool | None]:
    """Return (hit_at_4_first_call, hit_any_call), or (None, None) when unanswerable."""
    if not expected_source or expected_page is None:
        return None, None
    target_source = grounding._normalize_source(expected_source)
    first_call = retrieval_calls[0][:4] if retrieval_calls else []
    hit_at_4 = any(
        grounding._normalize_source(src) == target_source and pg == expected_page
        for src, pg, _ in first_call
    )
    hit_any = any(
        grounding._normalize_source(src) == target_source and pg == expected_page
        for call in retrieval_calls
        for src, pg, _ in call
    )
    return hit_at_4, hit_any


def run_plain_rag(
    question: str,
    vector_store: Any,
    plain_model: Any,
) -> tuple[str, float, RunTelemetry, bool, str]:
    """Execute one Plain RAG turn and return (answer, latency_s, telemetry, error, error_detail)."""
    error = False
    error_detail = ""
    answer = ""
    with instrument_run() as telemetry:
        started = time.perf_counter()
        try:
            docs = retrieval.retrieve_documents(
                vector_store, question, retrieval.DEFAULT_RETRIEVAL_CONFIG
            )
            context = format_plain_rag_context(docs)
            messages = [
                SystemMessage(content=PLAIN_RAG_SYSTEM_PROMPT),
                HumanMessage(content=f"Retrieved passages:\n\n{context}\n\nQuestion: {question}"),
            ]
            response = plain_model.invoke(messages)
            answer = (getattr(response, "text", None) or str(response.content)).strip()
            if not answer:
                error = True
                error_detail = "empty_response"
        except Exception as exc:
            error = True
            error_detail = f"{type(exc).__name__}: {exc}"
            answer = f"ERROR: {error_detail}"
        latency_s = time.perf_counter() - started

    if telemetry.llm_errors and not error:
        error = True
        error_detail = "; ".join(telemetry.llm_errors)
    return answer, latency_s, telemetry, error, error_detail


def run_agentic_rag(
    question: str,
    graph: Any,
) -> tuple[str, float, RunTelemetry, bool, bool, str]:
    """Execute one DocuMind Agent turn and return telemetry, fallback, and error flags."""
    error = False
    error_detail = ""
    answer = ""
    thread_id = f"eval-{uuid.uuid4()}"
    with instrument_run() as telemetry:
        started = time.perf_counter()
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=question, id=str(uuid.uuid4()))]},
                config={"configurable": {"thread_id": thread_id}},
            )
            answer = main.final_text(result).strip()
        except Exception as exc:
            error = True
            error_detail = f"{type(exc).__name__}: {exc}"
            answer = f"ERROR: {error_detail}"
        latency_s = time.perf_counter() - started

    diag_events = telemetry.diagnostic_events
    fallback = answer.startswith(SAFE_FALLBACK_PREFIX) or any(
        ev.get("returned") == "safe_fallback" or ev.get("outcome") == "safe_fallback"
        for ev in diag_events
    )
    exception_events = [
        ev for ev in diag_events if ev.get("event") in {"agent_exception", "validator_exception"}
    ]
    if (
        answer.startswith(AGENT_ERROR_PREFIX)
        or answer == AGENT_EMPTY_RESPONSE
        or exception_events
        or telemetry.llm_errors
    ):
        error = True
        parts = []
        if exception_events:
            parts.extend(
                f"{ev['event']}({ev.get('exception_type', '')})" for ev in exception_events
            )
        if telemetry.llm_errors:
            parts.extend(telemetry.llm_errors)
        if answer.startswith(AGENT_ERROR_PREFIX):
            parts.append(answer)
        elif answer == AGENT_EMPTY_RESPONSE:
            parts.append("empty_agent_response")
        error_detail = "; ".join(parts)

    return answer, latency_s, telemetry, fallback, error, error_detail


def judge_answer(
    judge_model: Any,
    item: dict[str, Any],
    candidate_answer: str,
    had_error: bool,
) -> JudgeVerdict:
    """Judge answer accuracy outside latency and cost tracking."""
    if had_error and (
        candidate_answer.startswith("ERROR:")
        or candidate_answer.startswith(AGENT_ERROR_PREFIX)
        or candidate_answer == AGENT_EMPTY_RESPONSE
    ):
        return JudgeVerdict(correct=False, reason="System error prevented producing a valid answer.")

    structured_judge = judge_model.with_structured_output(JudgeVerdict)
    prompt = (
        f"Question: {item['question']}\n"
        f"Expected answer: {item['expected_answer']}\n"
        f"Expected source: {item['source']}\n"
        f"Expected page: {item['page']}\n\n"
        f"Candidate answer:\n{candidate_answer}"
    )
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return structured_judge.invoke(
                [
                    SystemMessage(content=JUDGE_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
        except Exception as exc:
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    return JudgeVerdict(
        correct=False,
        reason=f"Judge failed after retries: {type(last_exc).__name__}: {last_exc}",
    )


def summarize_system(rows: list[dict[str, Any]], system_name: str) -> dict[str, Any]:
    """Aggregate accuracy, hit@4, latency percentiles, tokens, cost, fallback, and errors."""
    sys_rows = [r for r in rows if r["system"] == system_name]
    n = len(sys_rows)
    latencies = [float(r["latency_s"]) for r in sys_rows]
    hit_vals = [r["retrieval_hit_at_4"] for r in sys_rows if r["retrieval_hit_at_4"] is not None]
    hit_any_vals = [r["retrieval_hit_any"] for r in sys_rows if r["retrieval_hit_any"] is not None]

    total_in = sum(int(r["input_tokens"]) for r in sys_rows)
    total_out = sum(int(r["output_tokens"]) for r in sys_rows)
    total_reason = sum(int(r["reasoning_tokens"]) for r in sys_rows)
    total_cost = sum(float(r["cost_usd"]) for r in sys_rows)
    accuracy = sum(1 for r in sys_rows if r["judged_correct"]) / n if n else 0.0
    hit_rate_4 = sum(1 for h in hit_vals if h) / len(hit_vals) if hit_vals else 0.0
    hit_rate_any = sum(1 for h in hit_any_vals if h) / len(hit_any_vals) if hit_any_vals else 0.0

    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    cost_per_1000 = (total_cost / n) * 1000.0 if n else 0.0

    return {
        "system": system_name,
        "questions": n,
        "answerable": len(hit_vals),
        "accuracy": accuracy,
        "hit_rate_4": hit_rate_4,
        "hit_rate_any": hit_rate_any,
        "p50_latency_s": p50,
        "p95_latency_s": p95,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_reasoning_tokens": total_reason,
        "cost_per_1000_usd": cost_per_1000,
        "total_cost_usd": total_cost,
        "fallback_count": sum(1 for r in sys_rows if r["fallback"]),
        "error_count": sum(1 for r in sys_rows if r["error"]),
    }


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    """Print an aligned comparison summary table to stdout."""
    print("\n=== Evaluation Summary (Model: gemini-3.5-flash-lite, top_k=4) ===")
    print(
        f"Pricing used: Input=${INPUT_PRICE_PER_1M_USD:.2f}/1M, "
        f"CacheRead=${CACHE_READ_PRICE_PER_1M_USD:.2f}/1M, "
        f"Output(incl. thinking)=${OUTPUT_PRICE_PER_1M_USD:.2f}/1M (Judge excluded)"
    )
    columns = [
        ("System", lambda s: s["system"]),
        ("N", lambda s: str(s["questions"])),
        ("Judged Acc", lambda s: f"{s['accuracy'] * 100:.1f}%"),
        ("Hit@4 (ans)", lambda s: f"{s['hit_rate_4'] * 100:.1f}% ({s['answerable']})"),
        ("p50 (s)", lambda s: f"{s['p50_latency_s']:.2f}"),
        ("p95 (s)", lambda s: f"{s['p95_latency_s']:.2f}"),
        ("In Tok", lambda s: f"{s['total_input_tokens']:,}"),
        ("Out Tok", lambda s: f"{s['total_output_tokens']:,}"),
        ("Cost/1k Q", lambda s: f"${s['cost_per_1000_usd']:.4f}"),
        ("Fallbacks", lambda s: str(s["fallback_count"])),
        ("Errors", lambda s: str(s["error_count"])),
    ]
    rows_str = [[fn(s) for _, fn in columns] for s in summaries]
    widths = [
        max(len(name), *(len(row[idx]) for row in rows_str))
        for idx, (name, _) in enumerate(columns)
    ]
    header = " | ".join(name.ljust(widths[i]) for i, (name, _) in enumerate(columns))
    sep = "-+-".join("-" * widths[i] for i in range(len(columns)))
    print(header)
    print(sep)
    for row in rows_str:
        print(" | ".join(val.ljust(widths[i]) for i, val in enumerate(row)))
    print()


CSV_COLUMNS = [
    "question_id",
    "system",
    "question",
    "expected_answer",
    "expected_source",
    "expected_page",
    "answer",
    "judged_correct",
    "judge_reason",
    "retrieval_hit_at_4",
    "retrieval_hit_any",
    "retrieval_calls",
    "retrieved_pages",
    "latency_s",
    "llm_calls",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "coordinator_input_tokens",
    "coordinator_output_tokens",
    "subagent_input_tokens",
    "subagent_output_tokens",
    "validator_input_tokens",
    "validator_output_tokens",
    "cost_usd",
    "fallback",
    "error",
    "error_detail",
]


def build_result_row(
    question_id: int,
    system: str,
    item: dict[str, Any],
    answer: str,
    verdict: JudgeVerdict,
    latency_s: float,
    telemetry: RunTelemetry,
    fallback: bool,
    error: bool,
    error_detail: str,
) -> dict[str, Any]:
    """Assemble one CSV-ready result record."""
    hit_at_4, hit_any = compute_retrieval_hits(
        telemetry.retrieval_calls, item["source"], item["page"]
    )
    cost_usd = calculate_cost_usd(
        telemetry.total.input_tokens,
        telemetry.total.output_tokens,
        telemetry.total.cache_read_tokens,
    )
    coord = telemetry.by_role.get("coordinator", TokenBucket())
    sub = telemetry.by_role.get("subagent", TokenBucket())
    val = telemetry.by_role.get("validator", TokenBucket())
    retrieved_pages = [
        f"{src}:p{pg if pg is not None else '?'}"
        for call in telemetry.retrieval_calls
        for src, pg, _ in call
    ]
    return {
        "question_id": question_id,
        "system": system,
        "question": item["question"],
        "expected_answer": item["expected_answer"],
        "expected_source": item["source"],
        "expected_page": item["page"],
        "answer": answer,
        "judged_correct": verdict.correct,
        "judge_reason": verdict.reason,
        "retrieval_hit_at_4": hit_at_4,
        "retrieval_hit_any": hit_any,
        "retrieval_calls": len(telemetry.retrieval_calls),
        "retrieved_pages": "; ".join(retrieved_pages),
        "latency_s": round(latency_s, 4),
        "llm_calls": telemetry.total.calls,
        "input_tokens": telemetry.total.input_tokens,
        "output_tokens": telemetry.total.output_tokens,
        "reasoning_tokens": telemetry.total.reasoning_tokens,
        "cache_read_tokens": telemetry.total.cache_read_tokens,
        "coordinator_input_tokens": coord.input_tokens,
        "coordinator_output_tokens": coord.output_tokens,
        "subagent_input_tokens": sub.input_tokens,
        "subagent_output_tokens": sub.output_tokens,
        "validator_input_tokens": val.input_tokens,
        "validator_output_tokens": val.output_tokens,
        "cost_usd": round(cost_usd, 8),
        "fallback": fallback,
        "error": error,
        "error_detail": error_detail,
    }


def write_results_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write per-question evaluation records to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            serialized = {
                key: ("" if row[key] is None else row[key])
                for key in CSV_COLUMNS
            }
            writer.writerow(serialized)


def select_eval_items(
    items: list[dict[str, Any]],
    limit: int | None,
    indices_arg: str | None,
) -> list[tuple[int, dict[str, Any]]]:
    """Select 1-based numbered items by explicit 0-based indices or leading limit."""
    if indices_arg:
        selected_idx = [int(part.strip()) for part in indices_arg.split(",") if part.strip()]
        return [(idx + 1, items[idx]) for idx in selected_idx]
    if limit is not None:
        return [(idx + 1, item) for idx, item in enumerate(items[:limit])]
    return [(idx + 1, item) for idx, item in enumerate(items)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Plain RAG vs DocuMind Agent.")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions.")
    parser.add_argument(
        "--indices",
        type=str,
        default=None,
        help="Comma-separated 0-based question indices to run (e.g. 0,1,15,16,25).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to pause between calls (excluded from latency) to respect RPM limits.",
    )
    parser.add_argument(
        "--verbose-diagnostics",
        action="store_true",
        help="Show application grounding diagnostics during evaluation.",
    )
    return parser.parse_args()


def main_eval() -> int:
    args = parse_args()
    # Keep Streamlit cache decorator silent when executed outside `streamlit run`.
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    if not args.verbose_diagnostics:
        os.environ["DOCUMIND_GROUNDING_DIAGNOSTICS"] = "0"
        main.GROUNDING_DIAGNOSTICS = False

    with args.eval_set.open("r", encoding="utf-8") as f:
        eval_items = json.load(f)

    selected = select_eval_items(eval_items, args.limit, args.indices)
    if not selected:
        print("No evaluation questions selected.", file=sys.stderr)
        return 1

    print(f"Loading and indexing {PDF_PATH.name}...", flush=True)
    documents = load_pdf_documents(PDF_PATH)
    chunks = main.chunk_documents(documents)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL_NAME)
    qdrant_client = main.get_qdrant_client(str(main.PROJECT_DATA_DIR))
    vector_store, reused = main.open_or_build_qdrant_index(
        qdrant_client,
        embeddings,
        chunks,
        main.document_set_id(documents),
    )
    print(
        f"Vector index ready ({len(chunks)} chunks; reused_existing={reused}).",
        flush=True,
    )

    plain_model = init_chat_model(model=MODEL_ID)
    judge_model = init_chat_model(model=MODEL_ID)
    agent_graph, _ = main.build_agent(documents)

    rows: list[dict[str, Any]] = []
    total_selected = len(selected)
    for pos, (question_id, item) in enumerate(selected, start=1):
        print(
            f"[{pos}/{total_selected}] Q{question_id}: {item['question']}",
            flush=True,
        )

        # 1. Plain RAG
        p_ans, p_lat, p_tel, p_err, p_err_detail = run_plain_rag(
            item["question"], vector_store, plain_model
        )
        p_verdict = judge_answer(judge_model, item, p_ans, p_err)
        rows.append(
            build_result_row(
                question_id,
                "plain_rag",
                item,
                p_ans,
                p_verdict,
                p_lat,
                p_tel,
                False,
                p_err,
                p_err_detail,
            )
        )
        print(
            f"  plain_rag  | acc={p_verdict.correct} | hit@4={rows[-1]['retrieval_hit_at_4']} "
            f"| lat={p_lat:.2f}s | tok={p_tel.total.input_tokens}+{p_tel.total.output_tokens} "
            f"| err={p_err}",
            flush=True,
        )

        if args.delay > 0:
            time.sleep(args.delay)

        # 2. Agentic RAG
        a_ans, a_lat, a_tel, a_fb, a_err, a_err_detail = run_agentic_rag(
            item["question"], agent_graph
        )
        a_verdict = judge_answer(judge_model, item, a_ans, a_err)
        rows.append(
            build_result_row(
                question_id,
                "agentic_rag",
                item,
                a_ans,
                a_verdict,
                a_lat,
                a_tel,
                a_fb,
                a_err,
                a_err_detail,
            )
        )
        print(
            f"  agentic_rag| acc={a_verdict.correct} | hit@4={rows[-1]['retrieval_hit_at_4']} "
            f"| lat={a_lat:.2f}s | calls={a_tel.total.calls} "
            f"| tok={a_tel.total.input_tokens}+{a_tel.total.output_tokens} "
            f"| fb={a_fb} | err={a_err}",
            flush=True,
        )

        # Flush incremental progress after each question.
        write_results_csv(rows, args.output)

        if args.delay > 0 and pos < total_selected:
            time.sleep(args.delay)

    summaries = [
        summarize_system(rows, "plain_rag"),
        summarize_system(rows, "agentic_rag"),
    ]
    print_summary_table(summaries)
    print(f"Saved {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_eval())
