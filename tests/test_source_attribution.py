from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain.messages import AIMessage, HumanMessage
from pypdf import PdfReader
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).parents[1]))
import main


class UploadedFile:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class MockEmbeddings(Embeddings):
    def __init__(self):
        self.document_calls: list[list[str]] = []

    @staticmethod
    def vector(text: str) -> list[float]:
        lowered = text.lower()
        return [
            float("ocean" in lowered or "water" in lowered),
            float("coal" in lowered or "fossil" in lowered),
            1.0,
        ]

    def embed_documents(
        self, texts: list[str], *, batch_size: int = 100, **kwargs
    ) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self.vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vector(text)


def test_pdf_upload_preserves_actual_page_numbers_and_filename():
    pdf_path = Path(__file__).parents[1] / "pdfs" / "climate_change.pdf"
    pdf_bytes = pdf_path.read_bytes()
    reader = PdfReader(BytesIO(pdf_bytes))
    expected_pages = [
        page_number
        for page_number, page in enumerate(reader.pages, start=1)
        if (page.extract_text() or "").strip()
    ]

    documents = main.uploaded_file_to_documents(
        UploadedFile("Climate Source.pdf", pdf_bytes)
    )

    assert [document.metadata["page"] for document in documents] == expected_pages
    assert all(document.metadata["source"] == "Climate Source.pdf" for document in documents)


def test_chunks_inherit_source_page_and_get_stable_chunk_metadata():
    source_document = Document(
        page_content=("Page-specific climate text. " * 120),
        metadata={"source": "climate.pdf", "page": 7, "department": "research"},
    )

    chunks = main.chunk_documents([source_document])

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "climate.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 7 for chunk in chunks)
    assert all(chunk.metadata["department"] == "research" for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(
        range(1, len(chunks) + 1)
    )
    assert all(chunk.metadata["chunk_id"] for chunk in chunks)
    assert all("start_index" in chunk.metadata for chunk in chunks)


def test_txt_and_markdown_keep_filename_without_page_numbers():
    for filename, contents in (("notes.txt", b"plain text"), ("guide.md", b"# Guide")):
        documents = main.uploaded_file_to_documents(UploadedFile(filename, contents))
        chunks = main.chunk_documents(documents)
        assert len(documents) == 1
        assert all(chunk.metadata["source"] == filename for chunk in chunks)
        assert all("page" not in chunk.metadata for chunk in chunks)
        assert all(chunk.metadata["chunk_id"] for chunk in chunks)


def test_qdrant_persists_and_returns_original_chunk_metadata(tmp_path: Path):
    database_path = tmp_path / "qdrant"
    manifest_path = tmp_path / "index_manifest.json"
    chunks = main.chunk_documents(
        [
            Document(
                page_content="Ocean water levels are rising.",
                metadata={"source": "climate.pdf", "page": 3},
            )
        ]
    )
    client = QdrantClient(path=str(database_path))
    embeddings = MockEmbeddings()

    store, reused = main.open_or_build_qdrant_index(
        client,
        embeddings,
        chunks,
        "same-uploaded-set",
        manifest_path=manifest_path,
    )
    retrieved = store.similarity_search("ocean", k=1)[0]

    assert not reused
    assert retrieved.page_content == chunks[0].page_content
    for key, value in chunks[0].metadata.items():
        assert retrieved.metadata[key] == value
    client.close()


def test_complete_index_is_reused_after_reopen_without_embedding(tmp_path: Path):
    database_path = tmp_path / "qdrant"
    manifest_path = tmp_path / "index_manifest.json"
    chunks = main.chunk_documents(
        [Document(page_content="Ocean water changes.", metadata={"source": "a.pdf", "page": 1})]
    )
    initial_client = QdrantClient(path=str(database_path))
    first_embeddings = MockEmbeddings()
    main.open_or_build_qdrant_index(
        initial_client,
        first_embeddings,
        chunks,
        "reopen-test",
        manifest_path=manifest_path,
    )
    initial_client.close()

    reopened_client = QdrantClient(path=str(database_path))
    second_embeddings = MockEmbeddings()
    store, reused = main.open_or_build_qdrant_index(
        reopened_client,
        second_embeddings,
        chunks,
        "reopen-test",
        manifest_path=manifest_path,
    )

    assert reused
    assert second_embeddings.document_calls == []
    assert store.similarity_search("ocean", k=1)[0].metadata["page"] == 1
    reopened_client.close()


def test_different_document_sets_use_isolated_collections(tmp_path: Path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    manifest_path = tmp_path / "index_manifest.json"
    climate_chunks = main.chunk_documents(
        [Document(page_content="Ocean water levels are rising.", metadata={"source": "climate.pdf", "page": 1})]
    )
    recipe_chunks = main.chunk_documents(
        [Document(page_content="Bread uses flour and yeast.", metadata={"source": "recipe.txt"})]
    )
    climate_store, _ = main.open_or_build_qdrant_index(
        client, MockEmbeddings(), climate_chunks, "climate-set", manifest_path=manifest_path
    )
    recipe_store, _ = main.open_or_build_qdrant_index(
        client, MockEmbeddings(), recipe_chunks, "recipe-set", manifest_path=manifest_path
    )

    assert main.collection_name_for_dataset("climate-set") != main.collection_name_for_dataset("recipe-set")
    assert climate_store.similarity_search("bread", k=1)[0].metadata["source"] == "climate.pdf"
    assert recipe_store.similarity_search("ocean", k=1)[0].metadata["source"] == "recipe.txt"
    client.close()


def test_metadata_change_invalidates_collection_and_rebuilds(tmp_path: Path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    manifest_path = tmp_path / "index_manifest.json"
    original_chunks = main.chunk_documents(
        [Document(page_content="Ocean levels rise.", metadata={"source": "climate.pdf", "page": 2})]
    )
    changed_chunks = main.chunk_documents(
        [Document(page_content="Ocean levels rise.", metadata={"source": "climate.pdf", "page": 4})]
    )
    original_embeddings = MockEmbeddings()
    main.open_or_build_qdrant_index(
        client,
        original_embeddings,
        original_chunks,
        "metadata-update",
        manifest_path=manifest_path,
    )
    changed_embeddings = MockEmbeddings()
    changed_store, reused = main.open_or_build_qdrant_index(
        client,
        changed_embeddings,
        changed_chunks,
        "metadata-update",
        manifest_path=manifest_path,
    )

    assert not reused
    assert len(changed_embeddings.document_calls) == 1
    assert changed_store.similarity_search("ocean", k=1)[0].metadata["page"] == 4
    client.close()


def test_existing_embedding_batches_and_rate_limit_retry_are_preserved(monkeypatch):
    clock = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(main.time, "sleep", fake_sleep)
    monkeypatch.setattr(main.time, "monotonic", lambda: clock[0])
    embeddings = MockEmbeddings()
    chunks = [Document(page_content=f"chunk {index}") for index in range(21)]

    vectors = main.embed_documents_in_batches(embeddings, chunks, embedding_cache={})

    assert [len(call) for call in embeddings.document_calls] == [20, 1]
    assert sleeps == [main.EMBEDDING_REQUEST_INTERVAL_SECONDS]
    assert len(vectors) == 21

    class RetryEmbeddings(MockEmbeddings):
        def embed_documents(self, texts, *, batch_size=100, **kwargs):
            self.document_calls.append(list(texts))
            if len(self.document_calls) == 1:
                raise RuntimeError('RESOURCE_EXHAUSTED 429 retryDelay: "7s"')
            return [self.vector(text) for text in texts]

    retry_embeddings = RetryEmbeddings()
    retry_vectors = main.embed_documents_in_batches(
        retry_embeddings,
        [Document(page_content="single chunk")],
        embedding_cache={},
    )
    assert len(retry_embeddings.document_calls) == 2
    assert sleeps[-1] == 7.0
    assert len(retry_vectors) == 1


def test_existing_threaded_graph_still_keeps_conversation_context():
    class MockAgent:
        def __init__(self):
            self.received_messages = []

        def invoke(self, state):
            messages = state["messages"]
            self.received_messages.append(list(messages))
            return {"messages": [*messages, AIMessage(content="grounded answer")]}

    mock_agent = MockAgent()
    graph = main.create_agent_graph(mock_agent)
    config = {"configurable": {"thread_id": "source-attribution-test"}}
    graph.invoke({"messages": [HumanMessage(content="First question", id="q1")]}, config=config)
    graph.invoke({"messages": [HumanMessage(content="Follow-up", id="q2")]}, config=config)

    assert len(mock_agent.received_messages[1]) == 3
    assert mock_agent.received_messages[1][0].content == "First question"
