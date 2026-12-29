"""Harder multi-hop evaluation: two PDFs, cross-page/cross-doc evidence, follow-ups.

Verifies the active DOCUMIND_PIPELINE (default "fast" in main.py, not Deep Agent)
and records reliable multi-evidence retrieval metrics plus fact-checked judging.

Stop the FastAPI server before running:
    uv run python evaluate_hard.py --delay 4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any, Literal

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import evaluate as ev
import grounding
import main
import retrieval

ROOT = Path(__file__).resolve().parent

HARD_JUDGE_PROMPT = """You are a careful, impartial grader for a multi-hop document QA benchmark.
Compare the candidate answer semantically against the reference answer. Do NOT require exact wording or exact citations.

Rules:
1. If the reference answer is "Not covered in the documents":
   - Mark correct=True ONLY if the candidate clearly states that the documents do not cover, mention, or verify the answer (including safe-fallback refusals).
   - Mark correct=False if the candidate answers from outside knowledge or invents facts.
   - Leave fact_checks empty.
2. Otherwise (answerable question):
   - First break the reference answer into its distinct required facts/numbers and populate fact_checks.
   - Check each fact semantically against the entire candidate answer, allowing equivalent wording while requiring the same claim and value.
   - Do NOT mark a fact present just because similar keywords appear; the actual claim and value/meaning must be accurately stated.
   - A candidate answer is correct=True ONLY if EVERY required fact in fact_checks has present_and_accurate=True and nothing in the candidate contradicts the reference answer.
   - A partially complete answer is correct=False.
3. Also evaluate:
   - relevant: True if the candidate directly addresses the user's question.
   - confidence: "high", "medium", or "low" in your verdict.
4. Provide a concise one-sentence reason naming any missing or contradicted fact."""


class FactCheck(BaseModel):
    """Per-fact semantic check for multi-part reference answers."""

    fact: str = Field(description="One distinct required fact or number from the reference answer.")
    present_and_accurate: bool = Field(
        description="True only if the candidate accurately states this fact without contradicting it."
    )
    note: str = Field(default="", description="Brief note on what the candidate stated.")


class HardJudgeVerdict(BaseModel):
    """Structured multi-fact evaluation judgment."""

    fact_checks: list[FactCheck] = Field(
        default_factory=list,
        description="One entry per required fact in the reference answer (empty if unanswerable).",
    )
    correct: bool = Field(
        description="True iff all required facts are accurately present (or valid refusal) and nothing contradicts the reference."
    )
    relevant: bool = Field(
        default=True,
        description="True if the answer directly addresses the question.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="high",
        description="Judge confidence in the overall verdict.",
    )
    reason: str = Field(description="One-sentence justification naming any missing/wrong fact.")


EXTRA_CSV_COLUMNS = [
    "pipeline_mode",
    "category",
    "evidence_recall",
    "evidence_precision",
    "hit_rate_any",
    "all_evidence_found",
    "relevant",
    "judge_confidence",
    "needs_manual_review",
    "fact_checks_json",
]

HARD_CSV_COLUMNS = [*ev.CSV_COLUMNS, *EXTRA_CSV_COLUMNS]


def active_pipeline_label() -> str:
    """Return the actual pipeline selected by main.py's DOCUMIND_PIPELINE env var."""
    mode = os.environ.get("DOCUMIND_PIPELINE", "fast").casefold()
    return "deep_agent" if mode == "deep" else "fast_rag"


def compute_evidence_metrics(
    retrieval_calls: list[list[tuple[str, int | None, str | None]]],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute multi-source/multi-page retrieval metrics across ALL retrieval calls.

    Metric definitions:
    - required_count: number of unique (normalized_source, page) pairs in `evidence`.
    - evidence_recall: matched required pairs / required_count (None if unanswerable).
    - evidence_precision: matched required pairs / unique retrieved pairs (None if unanswerable).
    - hit_rate_any: True if >=1 required pair was retrieved across any call.
    - all_evidence_found: True if ALL required pairs were retrieved (matches legacy hard Hit@4).
    """
    if not evidence:
        return {
            "required_count": 0,
            "retrieved_unique_count": 0,
            "matched_count": 0,
            "evidence_recall": None,
            "evidence_precision": None,
            "hit_rate_any": None,
            "all_evidence_found": None,
        }

    required = {
        (grounding._normalize_source(str(e["source"])), e.get("page"))
        for e in evidence
    }
    retrieved = {
        (grounding._normalize_source(str(source)), page)
        for call in retrieval_calls
        for source, page, _ in call
    }
    matched = required & retrieved
    recall = len(matched) / len(required) if required else None
    precision = (len(matched) / len(retrieved)) if retrieved else 0.0
    return {
        "required_count": len(required),
        "retrieved_unique_count": len(retrieved),
        "matched_count": len(matched),
        "evidence_recall": round(recall, 4) if recall is not None else None,
        "evidence_precision": round(precision, 4),
        "hit_rate_any": len(matched) > 0,
        "all_evidence_found": len(matched) == len(required),
    }


def evidence_found(telemetry, evidence) -> bool | None:
    """Backward-compatible wrapper: True iff every evidence page was retrieved."""
    return compute_evidence_metrics(telemetry.retrieval_calls, evidence)["all_evidence_found"]


def derive_manual_review(verdict: HardJudgeVerdict, is_unanswerable: bool) -> bool:
    """Flag uncertain or internally inconsistent judge verdicts for manual review."""
    if verdict.confidence != "high":
        return True
    if not is_unanswerable and verdict.fact_checks:
        checklist_all_pass = all(fc.present_and_accurate for fc in verdict.fact_checks)
        if checklist_all_pass != verdict.correct:
            return True
    if verdict.correct and not verdict.relevant:
        return True
    return False


def is_daily_quota_429(error: object) -> bool:
    text = str(error).casefold()
    return "429" in text and any(cue in text for cue in ("quota", "resource_exhausted", "resource exhausted"))


def judge_hard_answer(
    judge_model: Any,
    item: dict[str, Any],
    candidate_answer: str,
    had_error: bool,
) -> tuple[HardJudgeVerdict, bool]:
    """Run fact-checked judge outside latency/cost tracking; return (verdict, needs_review)."""
    is_unanswerable = (
        str(item.get("expected_answer", "")).strip().casefold()
        == "not covered in the documents"
    )
    if had_error and (
        candidate_answer.startswith("ERROR:")
        or candidate_answer.startswith(ev.AGENT_ERROR_PREFIX)
        or candidate_answer == ev.AGENT_EMPTY_RESPONSE
    ):
        return (
            HardJudgeVerdict(
                fact_checks=[],
                correct=False,
                relevant=False,
                confidence="high",
                reason="System error prevented producing a valid answer.",
            ),
            False,
        )

    evidence_summary = (
        "; ".join(f"{e['source']} p.{e['page']}" for e in item.get("evidence", []))
        or "None (unanswerable)"
    )
    prompt = (
        f"Question: {item['question']}\n"
        f"Category: {item.get('category', 'unknown')}\n"
        f"Reference answer: {item['expected_answer']}\n"
        f"Expected evidence locations: {evidence_summary}\n\n"
        f"Candidate answer:\n{candidate_answer}"
    )
    structured_judge = judge_model.with_structured_output(HardJudgeVerdict)
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            verdict = structured_judge.invoke(
                [SystemMessage(content=HARD_JUDGE_PROMPT), HumanMessage(content=prompt)]
            )
            return verdict, derive_manual_review(verdict, is_unanswerable)
        except Exception as exc:
            if is_daily_quota_429(exc):
                raise
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))

    return (
        HardJudgeVerdict(
            fact_checks=[],
            correct=False,
            relevant=False,
            confidence="low",
            reason=f"Judge failed after retries: {type(last_exc).__name__}: {last_exc}",
        ),
        True,
    )


def summarize_hard_system(rows: list[dict[str, Any]], system_name: str) -> dict[str, Any]:
    """Aggregate accuracy, multi-evidence recall/precision, latency, and cost."""
    base = ev.summarize_system(rows, system_name)
    sys_rows = [r for r in rows if r["system"] == system_name]

    recalls = [float(r["evidence_recall"]) for r in sys_rows if r["evidence_recall"] is not None]
    precisions = [
        float(r["evidence_precision"]) for r in sys_rows if r["evidence_precision"] is not None
    ]
    all_found = [
        bool(r["all_evidence_found"]) for r in sys_rows if r["all_evidence_found"] is not None
    ]
    hit_any = [bool(r["hit_rate_any"]) for r in sys_rows if r["hit_rate_any"] is not None]
    rel = [bool(r["relevant"]) for r in sys_rows if r["relevant"] is not None]
    review_count = sum(1 for r in sys_rows if r["needs_manual_review"])

    base.update(
        {
            "pipeline_mode": sys_rows[0]["pipeline_mode"] if sys_rows else system_name,
            "evidence_recall": float(np.mean(recalls)) if recalls else 0.0,
            "evidence_precision": float(np.mean(precisions)) if precisions else 0.0,
            "hit_rate_any": float(np.mean(hit_any)) if hit_any else 0.0,
            "all_evidence_found": float(np.mean(all_found)) if all_found else 0.0,
            "answer_relevancy": float(np.mean(rel)) if rel else 0.0,
            "manual_review_count": review_count,
        }
    )
    return base


def write_hard_results_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write extended per-question multi-hop evaluation records to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HARD_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            serialized = {
                key: ("" if row.get(key) is None else row.get(key))
                for key in HARD_CSV_COLUMNS
            }
            writer.writerow(serialized)


def print_hard_summary(summaries: list[dict[str, Any]], plain_top_k: int) -> None:
    """Print detailed summary table with explicit metric definitions."""
    print(f"\n=== Hard Multi-Hop Evaluation Summary (Model: {ev.MODEL_NAME}) ===")
    print(
        f"Pricing: Input=${ev.INPUT_PRICE_PER_1M_USD:.2f}/1M, "
        f"CacheRead=${ev.CACHE_READ_PRICE_PER_1M_USD:.2f}/1M, "
        f"Output(incl. thinking)=${ev.OUTPUT_PRICE_PER_1M_USD:.2f}/1M (Judge excluded)"
    )
    print(
        "Metric definitions: AllEv = all required (source, page) pairs found across all calls "
        "(matches legacy Hit@4 column in eval_results_hard_*.csv); "
        "EvRec = mean fraction of required pairs retrieved; "
        "EvPrec = mean fraction of unique retrieved pairs matching required evidence."
    )
    columns = [
        ("System", lambda s: f"{s['system']} ({s['pipeline_mode']})"),
        ("N", lambda s: str(s["questions"])),
        ("Acc", lambda s: f"{s['accuracy'] * 100:.1f}%"),
        ("AllEv", lambda s: f"{s['all_evidence_found'] * 100:.1f}%"),
        ("EvRec", lambda s: f"{s['evidence_recall'] * 100:.1f}%"),
        ("EvPrec", lambda s: f"{s['evidence_precision'] * 100:.1f}%"),
        ("HitAny", lambda s: f"{s['hit_rate_any'] * 100:.1f}%"),
        ("Rel", lambda s: f"{s['answer_relevancy'] * 100:.1f}%"),
        ("p50(s)", lambda s: f"{s['p50_latency_s']:.2f}"),
        ("p95(s)", lambda s: f"{s['p95_latency_s']:.2f}"),
        ("InTok", lambda s: f"{s['total_input_tokens']:,}"),
        ("OutTok", lambda s: f"{s['total_output_tokens']:,}"),
        ("$/1kQ", lambda s: f"${s['cost_per_1000_usd']:.4f}"),
        ("Rev", lambda s: str(s["manual_review_count"])),
        ("Err", lambda s: str(s["error_count"])),
    ]
    rows_str = [[fn(s) for _, fn in columns] for s in summaries]
    widths = [
        max(len(name), *(len(row[idx]) for row in rows_str))
        for idx, (name, _) in enumerate(columns)
    ]
    print(" | ".join(name.ljust(widths[i]) for i, (name, _) in enumerate(columns)))
    print("-+-".join("-" * widths[i] for i in range(len(columns))))
    for row in rows_str:
        print(" | ".join(val.ljust(widths[i]) for i, val in enumerate(row)))
    print(f"\nNote: Plain RAG uses top_k={plain_top_k}.\n")


def run() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Plain RAG vs active DocuMind pipeline.")
    parser.add_argument("--delay", type=float, default=4.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--eval-set", type=Path, default=ROOT / "eval_set_hard.json")
    parser.add_argument("--plain-top-k", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "eval_results_hard.csv")
    args = parser.parse_args()

    pipeline_mode = active_pipeline_label()
    print(
        f"Active DOCUMIND_PIPELINE={os.environ.get('DOCUMIND_PIPELINE', 'fast')!r} "
        f"-> running '{pipeline_mode}' for system='agentic_rag'.",
        flush=True,
    )

    main.GROUNDING_DIAGNOSTICS = False
    ev.os.environ["DOCUMIND_GROUNDING_DIAGNOSTICS"] = "0"
    retrieval.DEFAULT_RETRIEVAL_CONFIG = retrieval.RetrievalConfig(top_k=args.plain_top_k)

    items = json.loads(args.eval_set.read_text(encoding="utf-8"))[: args.limit]
    documents = []
    for name in ("climate_change.pdf", "global_warming.pdf"):
        documents += ev.load_pdf_documents(ROOT / "pdfs" / name)
    print("Indexing/loading both PDFs...", flush=True)
    graph, chunk_count = main.build_agent(documents)
    store, _ = main.open_or_build_qdrant_index(
        main.get_qdrant_client(str(main.PROJECT_DATA_DIR)),
        ev.GoogleGenerativeAIEmbeddings(model=ev.EMBEDDING_MODEL_NAME),
        main.chunk_documents(documents),
        main.document_set_id(documents),
    )
    model = ev.init_chat_model(model=ev.MODEL_ID)
    print(f"{chunk_count} chunks, {len(items)} questions", flush=True)

    rows, found, recalls, correct, reviews = [], {}, {}, {}, {}
    incomplete = False
    for number, item in enumerate(items, 1):
        judge_item = dict(item, source=None, page=None)
        for system in ("plain_rag", "agentic_rag"):
            if system == "plain_rag":  # basic chatbot searches with last message only
                answer, seconds, tel, error, detail = ev.run_plain_rag(item["question"], store, model)
                fallback = False
                sys_pipeline = "plain_rag"
            else:
                thread = {"configurable": {"thread_id": str(uuid.uuid4())}}
                for earlier in item.get("history", []):  # not timed or costed
                    try:
                        graph.invoke(
                            {"messages": [HumanMessage(content=earlier, id=str(uuid.uuid4()))]},
                            config=thread,
                        )
                    except Exception as exc:
                        if not is_daily_quota_429(exc):
                            raise
                        incomplete = True
                        print(f"Daily quota 429 during history for question {number}; run is incomplete. Stopping without scoring this or remaining rows.", flush=True)
                        break
                    time.sleep(args.delay)
                if incomplete:
                    break
                real_invoke = graph.invoke
                graph.invoke = lambda state, config: real_invoke(state, config=thread)
                try:
                    answer, seconds, tel, fallback, error, detail = ev.run_agentic_rag(
                        item["question"], graph
                    )
                finally:
                    graph.invoke = real_invoke
                sys_pipeline = pipeline_mode

            error_text = f"{error} {detail}"
            if is_daily_quota_429(error_text):
                incomplete = True
                print(f"Daily quota 429 at question {number}; run is incomplete. Stopping without scoring this or remaining rows.", flush=True)
                break

            try:
                hard_verdict, needs_review = judge_hard_answer(model, item, answer, error)
            except Exception as exc:
                if not is_daily_quota_429(exc):
                    raise
                incomplete = True
                print(f"Daily quota 429 while judging question {number}; run is incomplete. Stopping without scoring this or remaining rows.", flush=True)
                break
            compat_verdict = ev.JudgeVerdict(
                correct=hard_verdict.correct,
                reason=hard_verdict.reason,
            )
            row = ev.build_result_row(
                number, system, judge_item, answer, compat_verdict,
                seconds, tel, fallback, error, detail,
            )
            ev_metrics = compute_evidence_metrics(tel.retrieval_calls, item["evidence"])
            row["retrieval_hit_at_4"] = ev_metrics["all_evidence_found"]
            row["retrieval_hit_any"] = ev_metrics["hit_rate_any"]
            row["expected_source"] = "; ".join(
                f"{e['source']} p{e['page']}" for e in item["evidence"]
            )
            row.update(
                {
                    "pipeline_mode": sys_pipeline,
                    "category": item["category"],
                    "evidence_recall": ev_metrics["evidence_recall"],
                    "evidence_precision": ev_metrics["evidence_precision"],
                    "hit_rate_any": ev_metrics["hit_rate_any"],
                    "all_evidence_found": ev_metrics["all_evidence_found"],
                    "relevant": hard_verdict.relevant,
                    "judge_confidence": hard_verdict.confidence,
                    "needs_manual_review": needs_review,
                    "fact_checks_json": json.dumps(
                        [fc.model_dump() for fc in hard_verdict.fact_checks],
                        ensure_ascii=False,
                    ),
                }
            )
            rows.append(row)
            write_hard_results_csv(rows, args.output)

            key = (system, item["category"])
            correct.setdefault(key, []).append(hard_verdict.correct)
            reviews.setdefault(key, []).append(needs_review)
            if ev_metrics["all_evidence_found"] is not None:
                found.setdefault(key, []).append(ev_metrics["all_evidence_found"])
                recalls.setdefault(key, []).append(ev_metrics["evidence_recall"])

            print(
                f"{number}/{len(items)} {item['category']:12} {system:11} "
                f"acc={hard_verdict.correct} all_ev={ev_metrics['all_evidence_found']} "
                f"rec={ev_metrics['evidence_recall']} rev={needs_review} "
                f"{seconds:.1f}s err={error}",
                flush=True,
            )
            time.sleep(args.delay)
        if incomplete:
            break

    print_hard_summary(
        [summarize_hard_system(rows, s) for s in ("plain_rag", "agentic_rag")],
        args.plain_top_k,
    )
    print("category      system       correct  all_ev   ev_recall  review")
    for category in dict.fromkeys(i["category"] for i in items):
        for system in ("plain_rag", "agentic_rag"):
            c = correct.get((system, category), [])
            f = found.get((system, category))
            rec = recalls.get((system, category))
            rv = reviews.get((system, category), [])
            all_ev_str = f"{sum(f)}/{len(f)}" if f else "-"
            rec_str = f"{np.mean(rec) * 100:.0f}%" if rec else "-"
            print(
                f"{category:13} {system:12} {sum(c)}/{len(c):<6} "
                f"{all_ev_str:<8} {rec_str:<10} {sum(rv)}"
            )
    if incomplete:
        print("Evaluation results contain completed rows only; the run is incomplete.", flush=True)


if __name__ == "__main__":
    run()
