from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))

from grounding import (
    AnswerValidation,
    citation_issues,
    references_from_messages,
    validate_answer_once,
)
from langchain_core.messages import ToolMessage


class FakeValidator:
    def __init__(self, result: AnswerValidation):
        self.result = result
        self.calls = 0

    def with_structured_output(self, schema):
        assert schema is AnswerValidation
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.result


def valid_review(answer: str) -> AnswerValidation:
    return AnswerValidation(
        grounded=True,
        citations_relevant=True,
        complete=True,
        contradictions_handled=True,
        corrected_answer=answer,
    )


def test_references_are_read_from_search_tool_metadata():
    message = ToolMessage(
        content=(
            'Saved one chunk.\nReference JSON: '
            '{"source":"climate.pdf","page":4,"chunk_id":"chunk-a"}'
        ),
        tool_call_id="search-1",
        name="search_documentation",
    )
    assert references_from_messages([message]) == {("climate.pdf", 4)}


def test_references_are_extracted_for_pdf_txt_and_markdown_sources():
    messages = [
        ToolMessage(
            content="Reference JSON: " + json.dumps({"source": source, "page": page}),
            tool_call_id=f"search-{index}",
            name="search_documentation",
        )
        for index, (source, page) in enumerate(
            [("Deadlock.pdf", 2), ("notes.txt", None), ("guide.md", None)]
        )
    ]
    assert references_from_messages(messages) == {
        ("Deadlock.pdf", 2), ("notes.txt", None), ("guide.md", None)
    }


def test_grounded_answer_with_valid_relevant_citation_passes_unchanged():
    answer = "Ocean levels are rising. [climate.pdf, p. 4]"
    validator = FakeValidator(valid_review(answer))
    result = validate_answer_once(
        "What is changing?",
        answer,
        "The chunk says ocean levels are rising.",
        {("climate.pdf", 4)},
        validator,
    )
    assert result == answer
    assert validator.calls == 1


def test_unsupported_claim_is_replaced_by_one_grounded_correction():
    validator = FakeValidator(
        AnswerValidation(
            grounded=False,
            citations_relevant=False,
            complete=True,
            contradictions_handled=True,
            issues=["The draft adds an unsupported forecast."],
            corrected_answer="The document reports rising ocean levels. [climate.pdf, p. 4]",
        )
    )
    result = validate_answer_once(
        "What does the document report?",
        "The document predicts a 10-meter rise. [climate.pdf, p. 4]",
        "The document reports rising ocean levels.",
        {("climate.pdf", 4)},
        validator,
    )
    assert result == "The document reports rising ocean levels. [climate.pdf, p. 4]"
    assert validator.calls == 1


def test_invalid_citation_is_detected_and_page_number_is_not_invented():
    answer = "The notes describe the process. [notes.txt, p. 2]"
    references = {("notes.txt", None)}
    assert citation_issues(answer, references)

    validator = FakeValidator(
        AnswerValidation(
            grounded=True,
            citations_relevant=True,
            complete=True,
            contradictions_handled=True,
            issues=["TXT source has no page number."],
            corrected_answer="The notes describe the process. [notes.txt]",
        )
    )
    result = validate_answer_once(
        "What do the notes say?", answer, "Process details are present.", references, validator
    )
    assert result == "The notes describe the process. [notes.txt]"
    assert validator.calls == 1


def test_insufficient_evidence_is_an_acceptable_explicit_limitation():
    answer = "The documents do not contain enough information to answer this question."
    validator = FakeValidator(valid_review(answer))
    result = validate_answer_once("Unknown question", answer, "", set(), validator)
    assert "retrieved documents" in result
    assert "won't guess" in result
    assert validator.calls == 0


def test_filename_comparison_is_case_insensitive_and_normalizes_paths():
    answer = "The report says this. [CLIMATE.PDF, p. 4]"
    assert citation_issues(answer, {("climate.pdf", 4)}) == []
    assert citation_issues(answer, {("/tmp/Climate.pdf", 4)}) == []


def test_page_must_match_retrieved_pdf_page_exactly():
    assert citation_issues("Claim [climate.pdf, p. 5]", {("climate.pdf", 4)})
    assert citation_issues("Claim [climate.pdf]", {("climate.pdf", 4)})
    assert citation_issues("Claim [climate.pdf, p. 4]", {("climate.pdf", None)})


def test_grouped_page_citation_is_checked_page_by_page():
    assert citation_issues(
        "Claim [climate.pdf, p. 4, 6]", {("climate.pdf", 4), ("climate.pdf", 6)}
    ) == []
    assert citation_issues(
        "Claim [climate.pdf, p. 4, 6]", {("climate.pdf", 4)}
    )


def test_text_sources_allow_filename_citation_without_fabricated_page():
    assert citation_issues("Claim [notes.txt]", {("notes.txt", None)}) == []
    assert citation_issues("Claim [notes.txt, p. 2]", {("notes.txt", None)})


def test_duplicate_references_do_not_change_citation_validation():
    refs = {("Report.PDF", 2), ("report.pdf", 2)}
    assert citation_issues("Claim [report.pdf, p. 2]", refs) == []


def test_failed_validation_does_not_return_unsupported_limitation_plus_claim():
    unsafe_draft = "Insufficient evidence. The answer is definitely 42."
    validator = FakeValidator(
        AnswerValidation(
            grounded=False,
            citations_relevant=False,
            complete=False,
            contradictions_handled=True,
            corrected_answer="",
        )
    )
    result = validate_answer_once(
        "What is the answer?", unsafe_draft, "Evidence is absent.", {("notes.txt", None)}, validator
    )
    assert "42" not in result
    assert "won't guess" in result


def test_conflicting_evidence_must_be_reported_with_both_sources():
    corrected = (
        "The reports give different estimates: one reports 2 degrees "
        "[first.pdf, p. 3], while the other reports 3 degrees [second.pdf, p. 8]."
    )
    validator = FakeValidator(
        AnswerValidation(
            grounded=False,
            citations_relevant=False,
            complete=True,
            contradictions_handled=False,
            issues=["The draft omitted a conflicting estimate."],
            corrected_answer=corrected,
        )
    )
    result = validate_answer_once(
        "What estimates do the reports provide?",
        "The reports agree on 2 degrees [first.pdf, p. 3].",
        "first.pdf says 2 degrees; second.pdf says 3 degrees.",
        {("first.pdf", 3), ("second.pdf", 8)},
        validator,
    )
    assert result == corrected
    assert validator.calls == 1


def test_invalid_second_citation_fails_closed_after_one_correction():
    validator = FakeValidator(
        AnswerValidation(
            grounded=True,
            citations_relevant=True,
            complete=True,
            contradictions_handled=True,
            issues=["Citation not present."],
            corrected_answer="Unsupported text. [missing.pdf, p. 99]",
        )
    )
    result = validate_answer_once(
        "Question?",
        "Original unsupported text. [missing.pdf, p. 100]",
        "Only climate.pdf p. 4 was retrieved.",
        {("climate.pdf", 4)},
        validator,
    )
    assert "won't guess" in result
    assert validator.calls == 1
