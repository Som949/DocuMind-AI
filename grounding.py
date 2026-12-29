"""Lightweight answer grounding and deterministic citation checks."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def _grounding_diagnostic(event: str, **fields) -> None:
    """Print safe, structured grounding diagnostics to the application terminal."""
    if os.environ.get("DOCUMIND_GROUNDING_DIAGNOSTICS", "1").casefold() not in {
        "0", "false", "off", "no"
    }:
        print(
            "[DocuMind grounding] "
            + json.dumps({"event": event, **fields}, sort_keys=True, default=str),
            flush=True,
        )


class AnswerValidation(BaseModel):
    """Result of one grounded-answer review and, if needed, correction."""

    grounded: bool = Field(description="All document claims follow from the evidence.")
    citations_relevant: bool = Field(description="Citations support the nearby claims.")
    complete: bool = Field(description="The answer addresses the user's question.")
    contradictions_handled: bool = Field(
        description="Conflicting evidence is described instead of silently ignored."
    )
    issues: list[str] = Field(default_factory=list)
    corrected_answer: str = Field(
        description="Return the original answer if valid; otherwise one corrected answer."
    )


def references_from_messages(messages: list[Any]) -> set[tuple[str, int | None]]:
    """Collect source/page pairs from search_documentation tool results."""
    references: set[tuple[str, int | None]] = set()
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        content = message.content if isinstance(message.content, str) else ""
        for match in re.finditer(r"^Reference JSON:\s*(\{.*\})$", content, re.MULTILINE):
            try:
                record = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            source = record.get("source")
            if isinstance(source, str) and source:
                page = record.get("page")
                references.add((source, page if isinstance(page, int) else None))
    return references


def citation_issues(
    answer: str,
    references: set[tuple[str, int | None]],
) -> list[str]:
    """Check cited filenames and optional PDF pages against retrieved evidence."""
    citation_pattern = re.compile(
        r"\[([^\[\],\n]+?\.(?:pdf|txt|md))(?:,\s*p\.\s*(\d+(?:\s*,\s*\d+)*))?\]",
        re.IGNORECASE,
    )
    citations = citation_pattern.findall(answer)
    issues: list[str] = []
    normalized_references = {
        (_normalize_source(source), page) for source, page in references
    }
    sources_with_pages = {
        source for source, page in normalized_references if page is not None
    }
    for source, page_text in citations:
        source = _normalize_source(source)
        pages = [int(value.strip()) for value in page_text.split(",")] if page_text else [None]
        for page in pages:
            if (source, page) not in normalized_references:
                if page is None and source in sources_with_pages:
                    issues.append(f"Citation for {source} omits an available page number.")
                else:
                    page_label = f", p. {page}" if page is not None else ""
                    issues.append(f"Citation [{source}{page_label}] was not retrieved.")
    if references and not citations:
        issues.append("The answer has no source citation despite retrieved document evidence.")
    return issues


def _normalize_source(source: str) -> str:
    """Normalize path and case so citations match preserved filenames reliably."""
    normalized = unicodedata.normalize("NFC", source.strip().replace("\\", "/"))
    return normalized.rsplit("/", 1)[-1].casefold()


def validate_answer_once(
    question: str,
    answer: str,
    evidence: str,
    references: set[tuple[str, int | None]],
    validation_model=None,
) -> str:
    """Review an answer once and allow at most one corrected response."""
    if not references:
        # No current-turn retrieval evidence means no draft can safely be shown.
        logger.debug("Grounding rejected answer: no current-turn references.")
        _grounding_diagnostic(
            "validator_not_called",
            reason="no_current_turn_references",
            analyst_evidence_chars=len(evidence),
            reference_count=0,
            returned="safe_fallback",
        )
        return _safe_answer(answer)

    source_checks = citation_issues(answer, references)
    if validation_model is None:
        logger.debug("Grounding validation skipped: no semantic validator; citation issues=%d.", len(source_checks))
        outcome = "safe_fallback" if source_checks else "original_answer"
        _grounding_diagnostic(
            "validator_not_called",
            reason="validation_model_missing",
            analyst_evidence_chars=len(evidence),
            reference_count=len(references),
            citation_issue_count=len(source_checks),
            returned=outcome,
        )
        return _safe_answer(answer) if source_checks else answer

    system_prompt = """You are a careful document-answer validator.
Check that each factual claim is supported by the supplied analyst evidence, each citation exists in the retrieved reference list and supports its nearby claim, the answer addresses the question, and conflicts are handled.
Never add outside facts or invent filenames, pages, chunks, or citations. When evidence is insufficient, say so clearly.
Return grounded/relevance/completeness/conflict checks and a corrected answer. If the answer passes, return it unchanged. This is the only correction attempt."""
    user_content = f"""Question:
{question}

Retrieved filename/page references:
{sorted(references, key=lambda item: (item[0], item[1] is None, item[1] or 0))}

Deterministic citation check:
{source_checks or "No citation-format problems found."}

Analyst evidence:
{evidence or "No analyst evidence was returned."}

Draft answer:
{answer}"""
    validator_started = time.perf_counter()
    try:
        review = validation_model.with_structured_output(AnswerValidation).invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
        )
    except Exception as exc:
        validator_duration_ms = (time.perf_counter() - validator_started) * 1000
        logger.error(
            "Structured grounding validation failed with %s; failing closed.",
            type(exc).__name__,
        )
        _grounding_diagnostic(
            "validator_exception",
            exception_type=type(exc).__name__,
            duration_ms=round(validator_duration_ms, 2),
            analyst_evidence_chars=len(evidence),
            reference_count=len(references),
            returned="safe_fallback",
        )
        return _safe_answer(answer)
    validator_duration_ms = (time.perf_counter() - validator_started) * 1000

    corrected_answer = review.corrected_answer.strip()
    checks_passed = (
        review.grounded
        and review.citations_relevant
        and review.complete
        and review.contradictions_handled
        and not source_checks
    )
    logger.debug(
        "Grounding result: grounded=%s citations_relevant=%s complete=%s contradictions_handled=%s; issue_categories=%s.",
        review.grounded,
        review.citations_relevant,
        review.complete,
        review.contradictions_handled,
        ["citation" if "citation" in issue.casefold() else "semantic" for issue in [*review.issues, *source_checks]],
    )
    _grounding_diagnostic(
        "validator_result",
        called=True,
        returned_successfully=True,
        duration_ms=round(validator_duration_ms, 2),
        grounded=review.grounded,
        citations_relevant=review.citations_relevant,
        complete=review.complete,
        contradictions_handled=review.contradictions_handled,
        issue_categories=[
            "citation" if "citation" in issue.casefold() else "semantic"
            for issue in [*review.issues, *source_checks]
        ],
        deterministic_original_citation_issue_count=len(source_checks),
    )
    if checks_passed:
        _grounding_diagnostic("validator_decision", returned="original_answer")
        return answer

    # The validator's corrected_answer is the single permitted correction.
    if not corrected_answer or corrected_answer == answer:
        _grounding_diagnostic(
            "validator_decision",
            returned="safe_fallback",
            correction_present=bool(corrected_answer),
            correction_changed=(corrected_answer != answer),
        )
        return _safe_answer(answer)
    corrected_source_checks = citation_issues(corrected_answer, references)
    if corrected_source_checks:
        logger.debug("Grounding rejected corrected answer: %d deterministic citation issues.", len(corrected_source_checks))
        _grounding_diagnostic(
            "validator_decision",
            returned="safe_fallback",
            corrected_citation_issue_count=len(corrected_source_checks),
            corrected_issue_categories=["citation" for _ in corrected_source_checks],
        )
        return _safe_answer(corrected_answer)
    # The corrected answer's citations have been checked deterministically.
    # Its semantic grounding is not independently re-reviewed with another LLM call.
    logger.debug("Grounding accepted the single corrected answer after deterministic citation checks.")
    _grounding_diagnostic(
        "validator_decision",
        returned="corrected_answer",
        corrected_citation_issue_count=0,
    )
    return corrected_answer


def _safe_answer(answer: str) -> str:
    """Fail closed when validation cannot establish a supported response."""
    return (
        "I couldn't verify a sufficiently grounded answer from the retrieved documents. "
        "The available evidence may not answer this question, so I won't guess."
    )
