"""Lightweight answer grounding and deterministic citation checks."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field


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
        r"\[([^\[\]\n]+?\.(?:pdf|txt|md))(?:,\s*p\.\s*(\d+))?\]",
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
        page = int(page_text) if page_text else None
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
        return _safe_answer(answer)

    source_checks = citation_issues(answer, references)
    if validation_model is None:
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
    try:
        review = validation_model.with_structured_output(AnswerValidation).invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
        )
    except Exception:
        return _safe_answer(answer)

    corrected_answer = review.corrected_answer.strip()
    checks_passed = (
        review.grounded
        and review.citations_relevant
        and review.complete
        and review.contradictions_handled
        and not source_checks
    )
    if checks_passed:
        return answer

    # The validator's corrected_answer is the single permitted correction.
    if not corrected_answer or corrected_answer == answer:
        return _safe_answer(answer)
    corrected_source_checks = citation_issues(corrected_answer, references)
    if corrected_source_checks:
        return _safe_answer(corrected_answer)
    # The corrected answer's citations have been checked deterministically.
    # Its semantic grounding is not independently re-reviewed with another LLM call.
    return corrected_answer


def _safe_answer(answer: str) -> str:
    """Fail closed when validation cannot establish a supported response."""
    return (
        "I couldn't verify a sufficiently grounded answer from the retrieved documents. "
        "The available evidence may not answer this question, so I won't guess."
    )
