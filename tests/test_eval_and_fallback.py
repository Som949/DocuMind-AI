from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

import evaluate_hard as eh
import fast_rag as fr


class _StubStore:
    """In-memory vector store that respects source filtering for fallback tests."""

    def __init__(self, by_source: dict[str, list[Document]]):
        self.by_source = by_source
        self.calls: list[tuple[str, str | None]] = []

    def similarity_search_with_score(self, query, k, filter=None):
        source = None
        if filter is not None and getattr(filter, "must", None):
            source = filter.must[0].match.value
        self.calls.append((query, source))
        if source is None:
            docs = [d for items in self.by_source.values() for d in items]
        else:
            docs = self.by_source.get(source, [])
        return [(d, 0.9) for d in docs[:k]]


class _StubModel:
    def __init__(self, plan: fr.Plan, reply: str = "ok [global_warming.pdf, p. 4]."):
        self.plan = plan
        self.reply = reply

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: self.plan)

    def invoke(self, messages):
        return AIMessage(content=self.reply)


# --- Priority 1: Evaluation reliability metrics ---

def test_compute_evidence_metrics_multi_source_and_partial():
    calls = [
        [("global_warming.pdf", 1, "c1"), ("climate_change.pdf", 99, "c2")],
        [("climate_change.pdf", 10, "c3"), ("global_warming.pdf", 1, "c1")],
    ]
    evidence = [
        {"source": "global_warming.pdf", "page": 1},
        {"source": "climate_change.pdf", "page": 10},
    ]
    metrics = eh.compute_evidence_metrics(calls, evidence)
    assert metrics["required_count"] == 2
    assert metrics["matched_count"] == 2
    assert metrics["retrieved_unique_count"] == 3
    assert metrics["evidence_recall"] == 1.0
    assert metrics["evidence_precision"] == round(2 / 3, 4)
    assert metrics["hit_rate_any"] is True
    assert metrics["all_evidence_found"] is True

    # Missing second evidence page -> partial recall, all_evidence_found=False
    partial = eh.compute_evidence_metrics([calls[0]], evidence)
    assert partial["evidence_recall"] == 0.5
    assert partial["hit_rate_any"] is True
    assert partial["all_evidence_found"] is False


def test_compute_evidence_metrics_unanswerable_returns_none():
    metrics = eh.compute_evidence_metrics([[("a.pdf", 1, "c1")]], [])
    assert metrics["evidence_recall"] is None
    assert metrics["evidence_precision"] is None
    assert metrics["hit_rate_any"] is None
    assert metrics["all_evidence_found"] is None


def test_derive_manual_review_catches_checklist_inconsistency_and_low_confidence():
    # Mirrors the Q9 false negative: both facts checked True, overall verdict False
    inconsistent = eh.HardJudgeVerdict(
        fact_checks=[
            eh.FactCheck(fact="60 days", present_and_accurate=True),
            eh.FactCheck(fact="50x carbon", present_and_accurate=True),
        ],
        correct=False,
        relevant=True,
        confidence="high",
        reason="Missed 50x",
    )
    assert eh.derive_manual_review(inconsistent, is_unanswerable=False) is True

    low_conf = eh.HardJudgeVerdict(
        fact_checks=[eh.FactCheck(fact="60 days", present_and_accurate=True)],
        correct=True,
        relevant=True,
        confidence="medium",
        reason="Borderline wording",
    )
    assert eh.derive_manual_review(low_conf, is_unanswerable=False) is True

    clean = eh.HardJudgeVerdict(
        fact_checks=[eh.FactCheck(fact="60 days", present_and_accurate=True)],
        correct=True,
        relevant=True,
        confidence="high",
        reason="All facts accurately stated.",
    )
    assert eh.derive_manual_review(clean, is_unanswerable=False) is False


def test_active_pipeline_label_reflects_env_var(monkeypatch):
    monkeypatch.delenv("DOCUMIND_PIPELINE", raising=False)
    assert eh.active_pipeline_label() == "fast_rag"
    monkeypatch.setenv("DOCUMIND_PIPELINE", "deep")
    assert eh.active_pipeline_label() == "deep_agent"
    monkeypatch.setenv("DOCUMIND_PIPELINE", "fast")
    assert eh.active_pipeline_label() == "fast_rag"


# --- Priority 2: Adaptive planning routes ---


def test_plan_deduplicates_and_respects_max_searches():
    docs = {
        "global_warming.pdf": "Review article abstract",
        "climate_change.pdf": "IPCC report summary",
    }
    plan = fr.Plan(
        searches=[
            fr.Search(query="permafrost coverage Northern Hemisphere", document="climate_change.pdf"),
            fr.Search(query="permafrost coverage northern hemisphere", document=""),
            fr.Search(query="Arctic ice smallest year", document=""),
        ]
    )
    searches, diag = fr._plan(
        _StubModel(plan), docs, [HumanMessage(content="Permafrost and Arctic ice?")], max_searches=2
    )
    assert len(searches) == 2
    assert searches[0].document == "climate_change.pdf"
    assert diag[0]["document"] == "climate_change.pdf"


# --- Priority 3: Global retrieval fallback ---

def test_retrieve_runs_filtered_and_unfiltered_and_interleaves():
    docs = {
        "global_warming.pdf": "Review article abstract",
        "climate_change.pdf": "IPCC report summary",
    }
    store = _StubStore(
        {
            "climate_change.pdf": [
                Document(page_content="Unrelated emissions pathway table.", metadata={"source": "climate_change.pdf", "page": 24})
            ],
            "global_warming.pdf": [
                Document(page_content="Permafrost covers 24% of Northern Hemisphere exposed land.", metadata={"source": "global_warming.pdf", "page": 4})
            ],
        }
    )
    diagnostics: list[dict] = []
    merged = fr._retrieve(
        store,
        docs,
        [fr.Search(query="permafrost covers Northern Hemisphere", document="climate_change.pdf")],
        diagnostics=diagnostics,
    )
    assert any(d.metadata["source"] == "global_warming.pdf" and d.metadata["page"] == 4 for d in merged)
    assert len(diagnostics) == 2
    assert diagnostics[0]["source"] == "climate_change.pdf"
    assert diagnostics[1]["source"] == "*"
    assert diagnostics[1]["source"] == "*"


def test_retrieve_always_runs_unfiltered_search_for_document_filter():
    docs = {
        "global_warming.pdf": "Review article abstract",
        "climate_change.pdf": "IPCC report summary",
    }
    store = _StubStore(
        {
            "climate_change.pdf": [],
            "global_warming.pdf": [
                Document(page_content="Arctic ice smallest ever in 2012.", metadata={"source": "global_warming.pdf", "page": 8})
            ],
        }
    )
    diagnostics: list[dict] = []
    merged = fr._retrieve(
        store,
        docs,
        [fr.Search(query="Arctic ice smallest 2012", document="climate_change.pdf")],
        diagnostics=diagnostics,
    )
    assert len(merged) == 1
    assert merged[0].metadata["source"] == "global_warming.pdf"
    assert diagnostics[-1]["source"] == "*"


def test_retrieve_runs_both_searches_even_when_filtered_result_is_relevant():
    docs = {
        "global_warming.pdf": "Review article abstract",
        "climate_change.pdf": "IPCC report summary",
    }
    store = _StubStore(
        {
            "global_warming.pdf": [
                Document(page_content="Permafrost covers 24% of the Northern Hemisphere exposed land.", metadata={"source": "global_warming.pdf", "page": 4})
            ]
        }
    )
    diagnostics: list[dict] = []
    merged = fr._retrieve(
        store,
        docs,
        [fr.Search(query="permafrost Northern Hemisphere", document="global_warming.pdf")],
        diagnostics=diagnostics,
    )
    assert len(merged) == 1
    assert len(diagnostics) == 2
    assert store.calls == [
        ("permafrost Northern Hemisphere", "global_warming.pdf"),
        ("permafrost Northern Hemisphere", None),
    ]


def test_route_skips_planner_for_simple_question_and_records_route(monkeypatch):
    store = _StubStore({"a.pdf": [Document(page_content="answer", metadata={"source": "a.pdf", "page": 2})]})
    calls = []
    monkeypatch.setattr(fr.retrieval, "retrieve_documents", lambda view, query, config: calls.append(config.top_k) or store.by_source["a.pdf"])
    model = _StubModel(fr.Plan(searches=[]), "answer [a.pdf, p. 2].")
    diagnostics = {}
    answer, _ = fr.answer_question(model, store, [HumanMessage(content="What is it?")], {"a.pdf": ""}, diagnostics_out=diagnostics)
    assert answer.startswith("answer")
    assert diagnostics["route"] == "single_hybrid"
    assert calls == [6]


def test_route_uses_planner_for_comparison_and_history():
    assert fr._requires_plan("Compare the two approaches.")
    assert fr._requires_plan("What changed, and why did it matter?")
    assert not fr._requires_plan("What is the value?")


def test_citation_page_lists_are_checked_individually():
    refs = {("report.pdf", 10), ("report.pdf", 13)}
    assert fr.citation_issues("Claim [report.pdf, p. 10, 13]", refs) == []
    assert fr.citation_issues("Claim [report.pdf, p. 10, 13]", {("report.pdf", 10)})
    assert fr._citation_sources("Claim [report.pdf, p. 10, 13]") == [
        ("report.pdf", 10), ("report.pdf", 13)
    ]


def test_daily_quota_429_is_distinguished():
    assert eh.is_daily_quota_429("429 RESOURCE_EXHAUSTED daily quota exceeded")
    assert not eh.is_daily_quota_429("429 transient rate limit")
