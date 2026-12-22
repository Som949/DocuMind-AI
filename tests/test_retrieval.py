from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))

from langchain_core.documents import Document

from retrieval import RetrievalConfig, retrieve_documents


class FakeVectorStore:
    def __init__(self, results):
        self.results = results
        self.requested_k = None

    def similarity_search_with_score(self, query, k):
        self.requested_k = k
        return self.results[:k]


def test_top_k_is_passed_to_vector_store_and_defaults_to_four():
    store = FakeVectorStore([])
    retrieve_documents(store, "query")
    assert store.requested_k == 4

    retrieve_documents(store, "query", RetrievalConfig(top_k=2))
    assert store.requested_k == 2


def test_cosine_relevance_threshold_keeps_higher_scores_only():
    store = FakeVectorStore(
        [
            (Document(page_content="high", metadata={"source": "a.pdf"}), 0.82),
            (Document(page_content="low", metadata={"source": "b.pdf"}), 0.21),
        ]
    )
    results = retrieve_documents(store, "query", RetrievalConfig(top_k=4, min_score=0.5))
    assert [doc.page_content for doc in results] == ["high"]


def test_empty_results_and_all_below_threshold_are_empty():
    assert retrieve_documents(FakeVectorStore([]), "query") == []
    store = FakeVectorStore(
        [(Document(page_content="unrelated", metadata={"source": "a.txt"}), 0.1)]
    )
    assert retrieve_documents(store, "query", RetrievalConfig(min_score=0.3)) == []


def test_exact_duplicate_on_same_page_removed_but_distinct_pages_preserved():
    repeated_same_page = Document(
        page_content="The river is monitored every year.",
        metadata={"source": "report.pdf", "page": 2, "chunk_id": "same-page-copy"},
    )
    same_text_different_page = Document(
        page_content="The river is monitored every year.",
        metadata={"source": "report.pdf", "page": 3, "chunk_id": "page-three"},
    )
    same_text_different_source = Document(
        page_content="The river is monitored every year.",
        metadata={"source": "other.pdf", "page": 2, "chunk_id": "other-source"},
    )
    case_distinct_source = Document(
        page_content="The river is monitored every year.",
        metadata={"source": "REPORT.pdf", "page": 2, "chunk_id": "case-distinct"},
    )
    store = FakeVectorStore(
        [(doc, 0.8) for doc in
         (
             repeated_same_page,
             repeated_same_page,
             same_text_different_page,
             same_text_different_source,
             case_distinct_source,
         )]
    )

    results = retrieve_documents(store, "river", RetrievalConfig(top_k=5))
    assert [doc.metadata["chunk_id"] for doc in results] == [
        "same-page-copy", "page-three", "other-source", "case-distinct"
    ]


def test_original_chunk_metadata_is_preserved():
    document = Document(
        page_content="Page evidence.",
        metadata={
            "source": "report.pdf",
            "page": 7,
            "chunk_id": "chunk-abc",
            "chunk_index": 2,
            "start_index": 150,
            "custom": "keep-me",
        },
    )
    result = retrieve_documents(FakeVectorStore([(document, 0.9)]), "evidence")[0]
    assert result.metadata == document.metadata
