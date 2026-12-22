"""Small, deterministic helpers for Qdrant document retrieval."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalConfig:
    """Settings shared by the active and example retrieval tools.

    Qdrant cosine scores increase with similarity. The threshold stays disabled
    by default because useful cutoffs depend on the embedding model and corpus.
    """

    top_k: int = 4
    min_score: float | None = None

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.min_score is not None and not -1 <= self.min_score <= 1:
            raise ValueError("Cosine min_score must be between -1 and 1")


DEFAULT_RETRIEVAL_CONFIG = RetrievalConfig()


def _dedupe_key(document: Document) -> tuple[str, str, Any]:
    """Collapse exact repeats only when source and page are also identical."""
    return (
        document.page_content,
        str(document.metadata.get("source", "")),
        document.metadata.get("page"),
    )


def retrieve_documents(
    vector_store: Any,
    query: str,
    config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
) -> list[Document]:
    """Retrieve, optionally threshold, and safely deduplicate Qdrant results."""
    scored = vector_store.similarity_search_with_score(query, k=config.top_k)
    if config.min_score is None:
        relevant = scored
    else:
        # Active collections are created with Qdrant cosine distance, whose
        # returned similarity scores are better when higher.
        relevant = [(doc, score) for doc, score in scored if score >= config.min_score]

    seen: set[tuple[str, str, Any]] = set()
    documents: list[Document] = []
    for document, _score in relevant:
        key = _dedupe_key(document)
        if key in seen:
            continue
        seen.add(key)
        documents.append(document)

    source_pages = sorted(
        {(str(doc.metadata.get("source", "unknown")), doc.metadata.get("page")) for doc in documents}
    )
    logger.debug(
        "Retrieval: %d candidates, %d retained after score filtering/deduplication; sources/pages=%s; threshold=%s; no_evidence=%s.",
        len(scored),
        len(documents),
        source_pages,
        config.min_score,
        not documents,
    )
    if os.environ.get("DOCUMIND_GROUNDING_DIAGNOSTICS", "1").casefold() not in {
        "0", "false", "off", "no"
    }:
        print(
            "[DocuMind grounding] "
            + json.dumps(
                {
                    "event": "retrieval_candidates",
                    "candidate_count": len(scored),
                    "retained_count": len(documents),
                    "min_score": config.min_score,
                    "candidates": [
                        {
                            "source": doc.metadata.get("source", "unknown"),
                            "page": doc.metadata.get("page"),
                            "chunk_id": doc.metadata.get("chunk_id"),
                            "score": score,
                        }
                        for doc, score in scored
                    ],
                },
                sort_keys=True,
                default=str,
            ),
            flush=True,
        )
    return documents
