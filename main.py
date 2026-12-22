"""Streamlit interface for asking questions about uploaded documents."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import re
import threading
import time
import uuid

import streamlit as st
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain.messages import HumanMessage
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()


from prompts import (
    CHUNK_ANALYST_INSTRUCTIONS,
    RAG_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
)
from grounding import references_from_messages, validate_answer_once
from retrieval import DEFAULT_RETRIEVAL_CONFIG, RetrievalConfig, retrieve_documents


logger = logging.getLogger(__name__)
GROUNDING_DIAGNOSTICS = os.environ.get("DOCUMIND_GROUNDING_DIAGNOSTICS", "1").casefold() not in {
    "0", "false", "off", "no"
}


def grounding_diagnostic(event: str, **fields) -> None:
    """Print safe, structured pipeline diagnostics to the Streamlit terminal."""
    if GROUNDING_DIAGNOSTICS:
        print(
            "[DocuMind grounding] "
            + json.dumps({"event": event, **fields}, sort_keys=True, default=str),
            flush=True,
        )


class _AnalystTaskTimingCallback(BaseCallbackHandler):
    """Measure task-tool wall time without recording tool inputs or outputs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started: dict[str, float] = {}
        self._completed: list[tuple[float, float]] = []

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs) -> None:
        if serialized.get("name") == "task":
            with self._lock:
                self._started[str(run_id)] = time.perf_counter()

    def on_tool_end(self, output, *, run_id, **kwargs) -> None:
        self._finish(run_id)

    def on_tool_error(self, error, *, run_id, **kwargs) -> None:
        self._finish(run_id)

    def _finish(self, run_id) -> None:
        with self._lock:
            started = self._started.pop(str(run_id), None)
            if started is not None:
                self._completed.append((started, time.perf_counter()))

    def summary(self) -> dict[str, float | int | None]:
        with self._lock:
            intervals = list(self._completed)
        return {
            "measured_task_count": len(intervals),
            "task_duration_sum_ms": round(sum(end - start for start, end in intervals) * 1000, 2),
            "task_wall_span_ms": round((max(end for _, end in intervals) - min(start for start, _ in intervals)) * 1000, 2)
            if intervals else None,
        }

EMBEDDING_BATCH_SIZE = 20
EMBEDDING_REQUEST_INTERVAL_SECONDS = 5.0
EMBEDDING_MAX_RETRIES = 5
EMBEDDING_RETRY_BASE_SECONDS = 5.0
EMBEDDING_RETRY_MAX_DELAY_SECONDS = 60.0
EMBEDDING_RETRY_MAX_TOTAL_SECONDS = 300.0
PROJECT_DATA_DIR = Path(__file__).resolve().parent / "data" / "qdrant"
QDRANT_MANIFEST_PATH = PROJECT_DATA_DIR / "index_manifest.json"
QDRANT_UPSERT_BATCH_SIZE = 64
QDRANT_INDEX_LOCK = threading.RLock()
MAX_ANALYST_CONCURRENCY = 3


@st.cache_resource
def get_qdrant_client(storage_path: str) -> QdrantClient:
    """Reuse one local Qdrant client per Streamlit process and data directory."""
    Path(storage_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=storage_path)


def is_rate_limit_error(error: Exception) -> bool:
    """Return whether an embedding error represents a Gemini 429 response."""
    status_code = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    if status_code == 429:
        return True

    error_text = str(error).upper()
    return "RESOURCE_EXHAUSTED" in error_text or "429" in error_text


def retry_delay_from_error(error: Exception) -> float | None:
    """Read Google's retryDelay duration from the exception or its causes."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        values = [str(current)]
        for attribute in ("details", "body", "message", "retry_delay"):
            value = getattr(current, attribute, None)
            if value is not None:
                values.append(str(value))

        for value in values:
            match = re.search(
                r"retryDelay[\"']?\s*[:=]\s*[\"']?(\d+(?:\.\d+)?)(ms|s)\b",
                value,
                flags=re.IGNORECASE,
            )
            if match:
                delay = float(match.group(1))
                return delay / 1000 if match.group(2).lower() == "ms" else delay

        current = current.__cause__ or current.__context__
    return None


def embed_documents_in_batches(
    embeddings: GoogleGenerativeAIEmbeddings,
    chunks: list[Document],
    progress_callback=None,
    embedding_cache: dict[str, list[float]] | None = None,
) -> list[list[float]]:
    """Pace Gemini requests, cache successful vectors, and retry 429 batches."""
    if embedding_cache is None:
        embedding_cache = {}
    total_chunks = len(chunks)
    chunk_keys = [hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest() for doc in chunks]
    missing = [
        (key, document)
        for key, document in zip(chunk_keys, chunks, strict=True)
        if key not in embedding_cache
    ]
    cached_count = total_chunks - len(missing)
    total_batches = (len(missing) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE
    completed = cached_count
    last_request_at: float | None = None

    logger.info(
        "Embedding %d uncached chunks in %d Gemini API calls (up to %d chunks per call; %.1fs minimum between calls).",
        len(missing),
        total_batches,
        EMBEDDING_BATCH_SIZE,
        EMBEDDING_REQUEST_INTERVAL_SECONDS,
    )

    if cached_count:
        logger.info("Reusing %d previously embedded document chunks.", cached_count)
        if progress_callback:
            progress_callback(completed, total_chunks, f"Reusing {cached_count} saved embeddings...")

    for batch_number, start in enumerate(
        range(0, len(missing), EMBEDDING_BATCH_SIZE), start=1
    ):
        batch = missing[start : start + EMBEDDING_BATCH_SIZE]
        texts = [document.page_content for _, document in batch]
        if progress_callback:
            progress_callback(completed, total_chunks, f"Embedding batch {batch_number}/{total_batches}...")

        retry_wait_total = 0.0
        for retry_number in range(EMBEDDING_MAX_RETRIES + 1):
            try:
                if last_request_at is not None:
                    elapsed = time.monotonic() - last_request_at
                    pacing_wait = EMBEDDING_REQUEST_INTERVAL_SECONDS - elapsed
                    if pacing_wait > 0:
                        logger.info(
                            "Batch %d/%d: pacing Gemini request for %.1fs.",
                            batch_number,
                            total_batches,
                            pacing_wait,
                        )
                        time.sleep(pacing_wait)
                last_request_at = time.monotonic()
                vectors = embeddings.embed_documents(
                    texts,
                    batch_size=EMBEDDING_BATCH_SIZE,
                )
                if len(vectors) != len(batch):
                    raise ValueError(
                        f"Gemini returned {len(vectors)} embeddings for {len(batch)} chunks."
                    )
                break
            except Exception as error:
                if not is_rate_limit_error(error) or retry_number >= EMBEDDING_MAX_RETRIES:
                    logger.exception(
                        "Embedding batch %d/%d failed permanently.",
                        batch_number,
                        total_batches,
                    )
                    raise

                server_delay = retry_delay_from_error(error)
                if server_delay is not None:
                    delay = server_delay
                    delay_source = "Google retryDelay"
                else:
                    exponential_cap = min(
                        EMBEDDING_RETRY_MAX_DELAY_SECONDS,
                        EMBEDDING_RETRY_BASE_SECONDS * (2**retry_number),
                    )
                    delay = random.uniform(exponential_cap / 2, exponential_cap)
                    delay_source = "exponential backoff with jitter"

                if (
                    delay > EMBEDDING_RETRY_MAX_TOTAL_SECONDS
                    or retry_wait_total + delay > EMBEDDING_RETRY_MAX_TOTAL_SECONDS
                ):
                    raise RuntimeError(
                        f"Gemini requested a {delay:.1f}s retry delay for batch "
                        f"{batch_number}/{total_batches}, beyond the configured "
                        f"{EMBEDDING_RETRY_MAX_TOTAL_SECONDS:.0f}s retry budget."
                    ) from error

                retry_wait_total += delay
                logger.warning(
                    "Batch %d/%d received 429; retry %d/%d in %.1fs (%s).",
                    batch_number,
                    total_batches,
                    retry_number + 1,
                    EMBEDDING_MAX_RETRIES,
                    delay,
                    delay_source,
                )
                if progress_callback:
                    progress_callback(
                        completed,
                        total_chunks,
                        f"Rate limit reached; retrying batch {batch_number}/{total_batches} in {delay:g}s...",
                    )
                time.sleep(delay)

        for (key, _), vector in zip(batch, vectors, strict=True):
            embedding_cache[key] = vector
        completed += len(batch)
        logger.info(
            "Batch %d/%d embedded successfully (%d/%d chunks complete).",
            batch_number,
            total_batches,
            completed,
            total_chunks,
        )

    if progress_callback:
        progress_callback(total_chunks, total_chunks, f"Indexed {total_chunks}/{total_chunks} chunks.")
    return [embedding_cache[key] for key in chunk_keys]


def collection_name_for_dataset(dataset_id: str) -> str:
    """Return a stable, Qdrant-safe collection name for one uploaded file set."""
    digest = hashlib.sha256(dataset_id.encode("utf-8")).hexdigest()
    return f"documind_{digest}"


def document_set_id(documents: list[Document]) -> str:
    """Create a stable fallback dataset ID from document sources and content."""
    digest = hashlib.sha256()
    keyed_documents = sorted(
        (
            str(document.metadata.get("source", "")),
            json.dumps(document.metadata, sort_keys=True, separators=(",", ":")),
            document.page_content,
        )
        for document in documents
    )
    for source, metadata, content in keyed_documents:
        for value in (source, metadata, content):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def chunks_fingerprint(chunks: list[Document]) -> str:
    """Identify the exact text and source metadata represented by an index."""
    digest = hashlib.sha256()
    for document in chunks:
        metadata = json.dumps(
            document.metadata,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        for value in (metadata, document.page_content):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def load_qdrant_manifest(path: Path) -> dict:
    """Read index completion metadata, treating invalid files as empty."""
    try:
        with path.open("r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        return manifest if isinstance(manifest, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError):
        logger.warning("Qdrant index manifest is unreadable; existing collections will be checked as incomplete.")
        return {}


def save_qdrant_manifest(path: Path, manifest: dict) -> None:
    """Atomically save completed-index metadata next to the local Qdrant store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as manifest_file:
            json.dump(manifest, manifest_file, indent=2, sort_keys=True)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def open_or_build_qdrant_index(
    client: QdrantClient,
    embeddings: GoogleGenerativeAIEmbeddings,
    chunks: list[Document],
    dataset_id: str,
    progress_callback=None,
    embedding_cache: dict[str, list[float]] | None = None,
    manifest_path: Path = QDRANT_MANIFEST_PATH,
) -> tuple[QdrantVectorStore, bool]:
    """Reuse a complete persistent collection or build it with cached batched embeddings."""
    if not chunks:
        raise ValueError("No document chunks were created for indexing.")

    collection_name = collection_name_for_dataset(dataset_id)
    current_fingerprint = chunks_fingerprint(chunks)
    with QDRANT_INDEX_LOCK:
        manifest = load_qdrant_manifest(manifest_path)
        manifest_entry = manifest.get(collection_name, {})
        collection_exists = client.collection_exists(collection_name)

        if collection_exists and manifest_entry.get("status") == "complete":
            expected_count = manifest_entry.get("chunk_count")
            actual_count = client.count(collection_name, exact=True).count
            collection_vectors = client.get_collection(collection_name).config.params.vectors
            if isinstance(collection_vectors, dict):
                collection_vectors = collection_vectors.get("")
            actual_vector_size = getattr(collection_vectors, "size", None)
            if (
                expected_count == len(chunks)
                and actual_count == len(chunks)
                and manifest_entry.get("vector_size") == actual_vector_size
                and manifest_entry.get("chunks_fingerprint") == current_fingerprint
            ):
                logger.info(
                    "Reusing complete Qdrant collection %s with %d chunks; skipping Gemini embeddings.",
                    collection_name,
                    actual_count,
                )
                if progress_callback:
                    progress_callback(actual_count, actual_count, "Reused the existing document index.")
                return (
                    QdrantVectorStore(
                        client=client,
                        collection_name=collection_name,
                        embedding=embeddings,
                        validate_collection_config=False,
                    ),
                    True,
                )

        if collection_exists:
            logger.warning(
                "Removing incomplete or mismatched Qdrant collection %s before rebuilding.",
                collection_name,
            )
            client.delete_collection(collection_name)
        manifest.pop(collection_name, None)

        vectors = embed_documents_in_batches(
            embeddings,
            chunks,
            progress_callback=progress_callback,
            embedding_cache=embedding_cache,
        )
        vector_size = len(vectors[0])
        if any(len(vector) != vector_size for vector in vectors):
            raise ValueError("Gemini returned embeddings with inconsistent dimensions.")

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        for start in range(0, len(chunks), QDRANT_UPSERT_BATCH_SIZE):
            points = []
            for index in range(start, min(start + QDRANT_UPSERT_BATCH_SIZE, len(chunks))):
                document = chunks[index]
                document_key = hashlib.sha256(
                    document.page_content.encode("utf-8")
                ).hexdigest()
                source = str(document.metadata.get("source", ""))
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{collection_name}:{index}:{source}:{document_key}",
                    )
                )
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vectors[index],
                        payload={
                            "page_content": document.page_content,
                            "metadata": document.metadata,
                        },
                    )
                )
            client.upsert(collection_name=collection_name, points=points, wait=True)

        indexed_count = client.count(collection_name, exact=True).count
        if indexed_count != len(chunks):
            raise RuntimeError(
                f"Qdrant stored {indexed_count} of {len(chunks)} expected document chunks."
            )

        vector_store = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,
            validate_collection_config=False,
        )
        manifest[collection_name] = {
            "status": "complete",
            "dataset_id": dataset_id,
            "chunk_count": len(chunks),
            "vector_size": vector_size,
            "chunks_fingerprint": current_fingerprint,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        save_qdrant_manifest(manifest_path, manifest)
        logger.info(
            "Indexed %d chunks into persistent Qdrant collection %s.",
            len(chunks),
            collection_name,
        )
        return vector_store, False


def apply_dashboard_theme() -> None:
    """Apply the dark emerald dashboard styling used by the project thumbnail."""
    st.markdown(
        """
        <style>
        :root {
            --emerald: #18b66a;
            --emerald-bright: #4ade80;
            --emerald-dark: #087443;
            --surface: #111716;
            --surface-raised: #17201e;
            --border: #2a3834;
            --muted: #9aaba5;
        }

        .stApp {
            color: #f4f7f5;
            background:
                radial-gradient(circle at 85% 0%, rgba(18, 143, 83, 0.20), transparent 32rem),
                radial-gradient(circle at 10% 100%, rgba(5, 95, 54, 0.16), transparent 28rem),
                #090d0c;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101715 0%, #0b100f 100%);
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label {
            color: #c9d4d0;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
        }

        .rag-hero {
            position: relative;
            overflow: hidden;
            margin-bottom: 1.5rem;
            padding: 1.7rem 2rem;
            border: 1px solid #254237;
            border-radius: 18px;
            background: linear-gradient(115deg, rgba(21, 44, 36, .96), rgba(14, 21, 19, .96));
            box-shadow: 0 18px 50px rgba(0, 0, 0, .28);
        }

        .rag-hero::after {
            content: "";
            position: absolute;
            width: 280px;
            height: 280px;
            right: -80px;
            top: -150px;
            border-radius: 50%;
            background: rgba(24, 182, 106, .18);
            filter: blur(20px);
        }

        .rag-eyebrow {
            margin-bottom: .45rem;
            color: var(--emerald-bright);
            font-size: .76rem;
            font-weight: 800;
            letter-spacing: .16em;
            text-transform: uppercase;
        }

        .rag-title {
            margin: 0;
            color: #ffffff;
            font-size: clamp(2rem, 4vw, 3.25rem);
            font-weight: 850;
            letter-spacing: -.045em;
            line-height: 1;
        }

        .rag-title span { color: var(--emerald-bright); }

        .rag-subtitle {
            max-width: 690px;
            margin: .85rem 0 0;
            color: var(--muted);
            font-size: 1rem;
        }

        [data-testid="stFileUploaderDropzone"],
        [data-testid="stChatMessage"],
        div[data-testid="stAlert"] {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: rgba(20, 29, 27, .90);
        }

        [data-testid="stChatMessage"] {
            margin-bottom: .7rem;
            padding: .35rem .45rem;
        }

        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            border-left: 3px solid var(--emerald);
        }

        .stButton > button[kind="primary"] {
            border: 1px solid #31ce80;
            background: linear-gradient(135deg, #15975a, #087443);
            color: white;
            font-weight: 750;
            box-shadow: 0 8px 24px rgba(18, 166, 93, .22);
        }

        .stButton > button[kind="primary"]:hover {
            border-color: #65e59d;
            background: linear-gradient(135deg, #1db86c, #09864d);
        }

        .stButton > button[kind="secondary"] {
            border-color: var(--border);
            background: var(--surface-raised);
            color: #dbe5e1;
        }

        [data-testid="stChatInput"] {
            border: 1px solid #315144;
            border-radius: 14px;
            background: #121a18;
            box-shadow: 0 10px 35px rgba(0, 0, 0, .25);
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: var(--emerald);
            box-shadow: 0 0 0 2px rgba(24, 182, 106, .14);
        }

        [data-testid="stFileUploaderDropzone"] button {
            border-color: #277e55;
            background: #163326;
            color: #dff8e9;
        }

        h1, h2, h3 { letter-spacing: -.025em; }
        a { color: var(--emerald-bright) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def pdf_pages_to_documents(page_texts: list[str], filename: str) -> list[Document]:
    """Create source documents from PDF page text using real 1-based page numbers."""
    return [
        Document(
            page_content=text,
            metadata={"source": filename, "page": page_number},
        )
        for page_number, text in enumerate(page_texts, start=1)
        if text.strip()
    ]


def uploaded_file_to_documents(uploaded_file) -> list[Document]:
    """Extract page-aware PDF documents or one source-tagged text document."""
    raw_data = uploaded_file.getvalue()
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if suffix == "pdf":
        reader = PdfReader(io.BytesIO(raw_data))
        documents = pdf_pages_to_documents(
            [page.extract_text() or "" for page in reader.pages],
            uploaded_file.name,
        )
    else:
        text = raw_data.decode("utf-8", errors="replace")
        documents = [
            Document(page_content=text, metadata={"source": uploaded_file.name})
        ]

    if not any(document.page_content.strip() for document in documents):
        raise ValueError(f"No readable text was found in {uploaded_file.name}.")

    return documents


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split source documents and assign stable IDs while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    chunk_counts: dict[tuple[str, int | None], int] = {}

    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        page = chunk.metadata.get("page")
        group_key = (source, page)
        chunk_counts[group_key] = chunk_counts.get(group_key, 0) + 1
        chunk_index = chunk_counts[group_key]
        chunk.metadata["chunk_index"] = chunk_index

        chunk_identity = json.dumps(
            {
                "source": source,
                "page": page,
                "chunk_index": chunk_index,
                "start_index": chunk.metadata.get("start_index", 0),
                "content": chunk.page_content,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        chunk.metadata["chunk_id"] = hashlib.sha256(
            chunk_identity.encode("utf-8")
        ).hexdigest()[:24]
    return chunks


def file_set_id(uploaded_files) -> str:
    """Return a stable identifier for the currently uploaded file contents."""
    digest = hashlib.sha256()
    for uploaded_file in uploaded_files:
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())
    return digest.hexdigest()


def build_agent(
    documents: list[Document],
    progress_callback=None,
    embedding_cache: dict[str, list[float]] | None = None,
    dataset_id: str | None = None,
    retrieval_config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
):
    """Open or build a persistent document index, then create the agent workflow."""
    embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)
    chunks = chunk_documents(documents)
    qdrant_client = get_qdrant_client(str(PROJECT_DATA_DIR))
    vector_store, _index_reused = open_or_build_qdrant_index(
        qdrant_client,
        embeddings,
        chunks,
        dataset_id or document_set_id(documents),
        progress_callback=progress_callback,
        embedding_cache=embedding_cache,
    )

    backend = StateBackend()

    @tool(parse_docstring=True)
    def search_documentation(query: str) -> str:
        """Search uploaded documents and save matching chunks to the agent filesystem.

        Args:
            query: Natural-language search query.

        Returns:
            File paths where retrieved chunks were saved under /retrieved/.
        """
        retrieval_started = time.perf_counter()
        retrieved_docs = retrieve_documents(vector_store, query, retrieval_config)
        retrieval_duration_ms = (time.perf_counter() - retrieval_started) * 1000
        grounding_diagnostic(
            "retrieval_complete",
            duration_ms=round(retrieval_duration_ms, 2),
            retained_chunk_files=len(retrieved_docs),
            sources_pages=sorted({
                (str(doc.metadata.get("source", "unknown")), doc.metadata.get("page"))
                for doc in retrieved_docs
            }),
            chunk_ids=sorted({str(doc.metadata["chunk_id"]) for doc in retrieved_docs if doc.metadata.get("chunk_id")}),
        )
        logger.debug(
            "Search retained %d chunks for query; sources/pages=%s.",
            len(retrieved_docs),
            sorted({(str(doc.metadata.get("source", "unknown")), doc.metadata.get("page")) for doc in retrieved_docs}),
        )
        batch_id = uuid.uuid4().hex[:8]
        uploads: list[tuple[str, bytes]] = []
        saved_paths: list[str] = []
        reference_records: list[str] = []

        for index, doc in enumerate(retrieved_docs, start=1):
            path = f"/retrieved/{batch_id}/chunk_{index}.md"
            source = doc.metadata.get("source", "unknown")
            chunk_id = doc.metadata.get("chunk_id")
            chunk_index = doc.metadata.get("chunk_index")
            header_lines = [f"# Source: {source}"]
            if doc.metadata.get("page") is not None:
                header_lines.append(f"# Page: {doc.metadata['page']}")
            if chunk_index is not None:
                header_lines.append(f"# Chunk: {chunk_index}")
            if doc.metadata.get("start_index") is not None:
                header_lines.append(f"# Start index: {doc.metadata['start_index']}")
            if chunk_id:
                header_lines.append(f"# Chunk ID: {chunk_id}")
            content = "\n".join(header_lines) + f"\n\n{doc.page_content}"
            uploads.append((path, content.encode("utf-8")))
            saved_paths.append(path)
            preview = re.sub(r"\s+", " ", doc.page_content).strip()[:240]
            reference_records.append(
                "Reference JSON: "
                + json.dumps(
                    {
                        "source": source,
                        "page": doc.metadata.get("page"),
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_index,
                        "start_index": doc.metadata.get("start_index"),
                        "path": path,
                        "preview": preview,
                    },
                    ensure_ascii=False,
                )
            )

        if uploads:
            backend.upload_files(uploads)
        return (
            f"Saved {len(saved_paths)} document chunks:\n"
            + "\n".join(saved_paths)
            + "\nRetrieved source references:\n"
            + "\n".join(reference_records)
        )

    instructions = (
        RAG_WORKFLOW_INSTRUCTIONS.format(
            max_concurrent_analysts=MAX_ANALYST_CONCURRENCY
        )
        + "\n\n"
        + SUBAGENT_DELEGATION_INSTRUCTIONS.format(
            max_concurrent_analysts=MAX_ANALYST_CONCURRENCY
        )
    )
    analyst = {
        "name": "chunk-analyst",
        "description": "Analyze one retrieved document chunk for the user's question.",
        "system_prompt": CHUNK_ANALYST_INSTRUCTIONS,
    }
    model = init_chat_model(model="google_genai:gemini-3.5-flash-lite")
    deep_agent = create_deep_agent(
        model=model,
        tools=[search_documentation],
        backend=backend,
        system_prompt=instructions,
        subagents=[analyst],
    )
    graph = create_agent_graph(deep_agent, validation_model=model)
    return graph, len(chunks)


def create_agent_graph(deep_agent, validation_model=None):
    """Compile the existing Deep Agent node with in-memory thread checkpoints."""

    def agent_node(state: MessagesState) -> dict[str, list[AIMessage]]:
        """Run the Deep Agent with the full checkpointed conversation state."""
        messages = state["messages"]
        if not messages or not isinstance(messages[-1], HumanMessage):
            # A replay with the same HumanMessage ID replaces the existing turn
            # in MessagesState, leaving its saved answer after it. Skip the node.
            return {"messages": []}

        answer_id = f"answer-{messages[-1].id or uuid.uuid4()}"
        turn_started = time.perf_counter()
        try:
            input_count = len(messages)
            grounding_diagnostic(
                "agent_input",
                turn_id=messages[-1].id,
                input_message_count=input_count,
            )
            analyst_timing = _AnalystTaskTimingCallback()
            deep_agent_started = time.perf_counter()
            result = deep_agent.invoke(
                {"messages": messages},
                config={
                    "max_concurrency": MAX_ANALYST_CONCURRENCY,
                    "callbacks": [analyst_timing],
                },
            )
            deep_agent_duration_ms = (time.perf_counter() - deep_agent_started) * 1000
            result_messages = result.get("messages", [])
            new_messages = result_messages[input_count:]
            calls = [
                {"name": call.get("name"), "id": call.get("id")}
                for message in new_messages
                if isinstance(message, AIMessage)
                for call in message.tool_calls
            ]
            tool_results = [
                {
                    "name": message.name,
                    "tool_call_id": message.tool_call_id,
                    "content_chars": len(message.content) if isinstance(message.content, str) else 0,
                }
                for message in new_messages if isinstance(message, ToolMessage)
            ]
            grounding_diagnostic(
                "agent_output",
                turn_id=messages[-1].id,
                returned_message_count=len(result_messages),
                new_message_count=len(new_messages),
                tool_calls=calls,
                tool_results=tool_results,
                search_documentation_called=any(call["name"] == "search_documentation" for call in calls),
            )
            grounding_diagnostic(
                "deep_agent_complete",
                duration_ms=round(deep_agent_duration_ms, 2),
                **analyst_timing.summary(),
            )
            current_turn_tool_ids = {
                call.get("id"): call.get("name")
                for message in new_messages
                if isinstance(message, AIMessage)
                for call in message.tool_calls
                if call.get("id")
            }
            search_tool_ids = {
                call_id for call_id, name in current_turn_tool_ids.items()
                if name == "search_documentation"
            }
            search_results = [
                message for message in new_messages
                if isinstance(message, ToolMessage)
                and (message.name == "search_documentation" or message.tool_call_id in search_tool_ids)
            ]
            retrieved_file_count = 0
            for message in search_results:
                if isinstance(message.content, str):
                    match = re.search(r"Saved\s+(\d+)\s+document chunks", message.content, re.IGNORECASE)
                    if match:
                        retrieved_file_count += int(match.group(1))
            task_call_ids = {
                call.get("id")
                for message in new_messages
                if isinstance(message, AIMessage)
                for call in message.tool_calls
                if call.get("name") == "task" and call.get("id")
            }
            task_results = [
                message for message in new_messages
                if isinstance(message, ToolMessage)
                and (message.name == "task" or message.tool_call_id in task_call_ids)
            ]
            assistant_messages = [
                message
                for message in new_messages
                if isinstance(message, AIMessage) and not message.tool_calls
            ]
            logger.debug(
                "Current turn messages: %d ToolMessages, %d task calls, %d task results.",
                sum(isinstance(message, ToolMessage) for message in new_messages),
                len(task_call_ids),
                len(task_results),
            )
            grounding_diagnostic(
                "message_matching",
                turn_id=messages[-1].id,
                current_turn_tool_message_count=sum(isinstance(message, ToolMessage) for message in new_messages),
                search_result_count=len(search_results),
                retrieved_chunk_file_count=retrieved_file_count,
                current_turn_reference_count=len(references_from_messages(new_messages)),
                task_call_count=len(task_call_ids),
                matching_task_result_count=len(task_results),
                main_agent_ai_message_count=sum(
                    isinstance(message, AIMessage) for message in new_messages
                ),
                analyst_evidence_chars=sum(
                    len(message.content) if isinstance(message.content, str) else 0
                    for message in task_results
                ),
                final_assistant_answer_found=bool(assistant_messages),
                input_count_prefix_present=(
                    len(result_messages) >= input_count
                    and all(
                        getattr(result_messages[index], "id", None) == getattr(message, "id", None)
                        for index, message in enumerate(messages)
                    )
                ),
            )

            if assistant_messages:
                answer = assistant_messages[-1]
                content = answer.content
                if (isinstance(content, str) and content.strip()) or (
                    isinstance(content, list) and content
                ):
                    answer_text = answer.text
                    if validation_model is not None:
                        evidence = "\n\n".join(str(message.content) for message in task_results)
                        question = next(
                            (
                                message.text
                                for message in reversed(messages)
                                if isinstance(message, HumanMessage)
                            ),
                            "",
                        )
                        references = references_from_messages(new_messages)
                        logger.debug(
                            "Grounding input: %d references, %d chars of analyst evidence.",
                            len(references), len(evidence),
                        )
                        answer_text = validate_answer_once(
                            question=question,
                            answer=answer_text,
                            evidence=evidence,
                            references=references,
                            validation_model=validation_model,
                        )
                        grounding_diagnostic(
                            "answer_returned",
                            outcome=("safe_fallback" if answer_text.startswith("I couldn't verify a sufficiently grounded answer") else "validated_answer"),
                        )
                    return {
                        "messages": [
                            AIMessage(content=answer_text, id=answer_id)
                        ]
                    }

            return {
                "messages": [
                    AIMessage(
                        content="The agent completed the request but did not return a text response.",
                        id=answer_id,
                    )
                ]
            }
        except Exception as exc:
            grounding_diagnostic("agent_exception", exception_type=type(exc).__name__)
            return {
                "messages": [
                    AIMessage(
                        content=f"I couldn't answer that question: {exc}",
                        id=answer_id,
                    )
                ]
            }
        finally:
            grounding_diagnostic(
                "answer_generation_complete",
                duration_ms=round((time.perf_counter() - turn_started) * 1000, 2),
            )

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    workflow.add_edge(START, "agent")
    workflow.add_edge("agent", END)
    return workflow.compile(checkpointer=InMemorySaver())


def final_text(result: dict) -> str:
    """Extract the last readable model message from an agent result."""
    for message in reversed(result.get("messages", [])):
        text = getattr(message, "text", "")
        if text:
            return text
    return "The agent completed the request but did not return a text response."


def new_conversation() -> dict[str, str]:
    """Create metadata for an independent LangGraph conversation thread."""
    now = datetime.now(timezone.utc).isoformat()
    return {
        "thread_id": str(uuid.uuid4()),
        "title": "New Chat",
        "created_at": now,
        "updated_at": now,
    }


def conversation_title(question: str) -> str:
    """Make a short readable title from the first user question."""
    title = re.sub(r"\s+", " ", question).strip()
    title = re.sub(r"^(?:what is|what are|explain|describe|tell me about)\s+", "", title, flags=re.IGNORECASE)
    title = re.sub(r"[?!.,:;]+$", "", title).strip()
    words = title.split()[:7]
    title = " ".join(words).title()
    if len(title) > 42:
        title = title[:39].rsplit(" ", 1)[0] + "…"
    return title or "New Chat"


def thread_messages(graph, thread_id: str):
    """Read a conversation's messages from its LangGraph checkpoint."""
    snapshot = graph.get_state(
        {"configurable": {"thread_id": thread_id}}
    )
    if not snapshot or not snapshot.values:
        return []
    return snapshot.values.get("messages", [])


def normalize_chat_message(message) -> tuple[str, str] | None:
    """Return a Streamlit role and readable text for supported chat messages."""
    if isinstance(message, HumanMessage):
        role = "user"
        content = message.content
    elif isinstance(message, AIMessage):
        role = "assistant"
        content = message.content
    elif isinstance(message, dict):
        role = {
            "user": "user",
            "human": "user",
            "assistant": "assistant",
            "ai": "assistant",
        }.get(str(message.get("role", "")).casefold())
        content = message.get("content")
        if role is None:
            return None
    elif isinstance(message, BaseMessage):
        # Tool/system/developer messages are internal and are not chat bubbles.
        return None
    else:
        return None

    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        text = "\n".join(part for part in text_parts if part.strip()).strip()
    else:
        return None

    return (role, text) if text else None


def initialize_conversations() -> None:
    """Initialize chat metadata and retain an existing Phase 2 thread if present."""
    if "conversations" not in st.session_state:
        thread_id = st.session_state.get("thread_id") or str(uuid.uuid4())
        legacy_messages = st.session_state.get("messages", [])
        first_question = ""
        for message in legacy_messages:
            normalized = normalize_chat_message(message)
            if normalized and normalized[0] == "user":
                first_question = normalized[1]
                break
        now = datetime.now(timezone.utc).isoformat()
        st.session_state.conversations = [
            {
                "thread_id": thread_id,
                "title": conversation_title(first_question) if first_question else "New Chat",
                "created_at": now,
                "updated_at": now,
            }
        ]
        st.session_state.active_thread_id = thread_id

    conversation_ids = {
        conversation["thread_id"] for conversation in st.session_state.conversations
    }
    if st.session_state.get("active_thread_id") not in conversation_ids:
        if st.session_state.conversations:
            st.session_state.active_thread_id = st.session_state.conversations[0]["thread_id"]
        else:
            conversation = new_conversation()
            st.session_state.conversations = [conversation]
            st.session_state.active_thread_id = conversation["thread_id"]


def main() -> None:
    st.set_page_config(page_title="Document Q&A", page_icon="📚", layout="wide")
    apply_dashboard_theme()
    st.markdown(
        """
        <section class="rag-hero">
            <div class="rag-eyebrow">LangChain · Retrieval augmented generation</div>
            <h1 class="rag-title">Chat with your <span>knowledge</span></h1>
            <p class="rag-subtitle">
                Upload your documents, build a semantic index, and get grounded answers
                from an agent that searches before it speaks.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    initialize_conversations()

    with st.sidebar:
        if st.button("＋ New Chat", use_container_width=True, key="new_chat"):
            conversation = new_conversation()
            st.session_state.conversations.insert(0, conversation)
            st.session_state.active_thread_id = conversation["thread_id"]
            st.rerun()

        st.markdown("### ◈ Knowledge base")
        uploaded_files = st.file_uploader(
            "Upload one or more files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        process_clicked = st.button(
            "Process documents",
            type="primary",
            disabled=not uploaded_files,
            use_container_width=True,
        )

        if process_clicked:
            try:
                current_file_set = file_set_id(uploaded_files)
                if st.session_state.get("embedding_cache_file_set_id") != current_file_set:
                    st.session_state.embedding_cache_file_set_id = current_file_set
                    st.session_state.embedding_cache = {}
                embedding_cache = st.session_state.embedding_cache
                indexing_progress = st.progress(0, text="Preparing document chunks...")

                def update_indexing_progress(completed, total, status):
                    fraction = completed / total if total else 1.0
                    indexing_progress.progress(min(fraction, 1.0), text=status)

                with st.spinner("Reading, splitting, and indexing documents..."):
                    documents = [
                        document
                        for uploaded_file in uploaded_files
                        for document in uploaded_file_to_documents(uploaded_file)
                    ]
                    agent, chunk_count = build_agent(
                        documents,
                        progress_callback=update_indexing_progress,
                        embedding_cache=embedding_cache,
                        dataset_id=current_file_set,
                    )
                st.session_state.agent = agent
                st.session_state.file_set_id = current_file_set
                conversation = new_conversation()
                st.session_state.conversations = [conversation]
                st.session_state.active_thread_id = conversation["thread_id"]
                indexing_progress.progress(1.0, text="Document indexing complete.")
                st.success(f"Indexed {len(documents)} files into {chunk_count} chunks.")
            except Exception as exc:
                st.error(f"Could not process the documents: {exc}")

        if uploaded_files and "file_set_id" in st.session_state:
            if file_set_id(uploaded_files) != st.session_state.file_set_id:
                st.warning("The selected files changed. Process them before asking questions.")

        if st.button("Clear conversation", use_container_width=True):
            active_thread_id = st.session_state.active_thread_id
            graph = st.session_state.get("agent")
            if graph is not None and hasattr(graph.checkpointer, "delete_thread"):
                graph.checkpointer.delete_thread(active_thread_id)
            st.session_state.conversations = [
                conversation
                for conversation in st.session_state.conversations
                if conversation["thread_id"] != active_thread_id
            ]
            conversation = new_conversation()
            st.session_state.conversations.insert(0, conversation)
            st.session_state.active_thread_id = conversation["thread_id"]
            st.rerun()

        st.markdown("### Recent Chats")
        recent_conversations = sorted(
            st.session_state.conversations,
            key=lambda item: item.get("updated_at", item["created_at"]),
            reverse=True,
        )
        for conversation in recent_conversations:
            thread_id = conversation["thread_id"]
            title = conversation["title"]
            sidebar_title = title if len(title) <= 30 else title[:27] + "…"
            select_column, delete_column = st.columns([0.82, 0.18])
            with select_column:
                if st.button(
                    sidebar_title,
                    key=f"select_chat_{thread_id}",
                    type="primary" if thread_id == st.session_state.active_thread_id else "secondary",
                    use_container_width=True,
                    help=title,
                ):
                    st.session_state.active_thread_id = thread_id
                    st.rerun()
            with delete_column:
                if st.button("×", key=f"delete_chat_{thread_id}", help=f"Delete {title}"):
                    graph = st.session_state.get("agent")
                    checkpointer = getattr(graph, "checkpointer", None)
                    try:
                        if checkpointer is not None:
                            delete_thread = getattr(checkpointer, "delete_thread", None)
                            if delete_thread is None:
                                st.warning(
                                    "This checkpointer does not support deleting saved checkpoints. "
                                    "The chat will be removed from this sidebar, but its checkpoint "
                                    "may remain in memory until the app restarts."
                                )
                            else:
                                delete_thread(thread_id)
                    except Exception as exc:
                        st.error(f"Could not delete this conversation checkpoint: {exc}")
                        st.stop()

                    st.session_state.conversations = [
                        item
                        for item in st.session_state.conversations
                        if item["thread_id"] != thread_id
                    ]
                    if st.session_state.active_thread_id == thread_id:
                        remaining = st.session_state.conversations
                        if remaining:
                            next_conversation = max(
                                remaining,
                                key=lambda item: item.get("updated_at", item["created_at"]),
                            )
                        else:
                            next_conversation = new_conversation()
                            st.session_state.conversations.insert(0, next_conversation)
                        st.session_state.active_thread_id = next_conversation["thread_id"]
                    st.rerun()

    active_thread_id = st.session_state.active_thread_id
    active_messages = (
        thread_messages(st.session_state.agent, active_thread_id)
        if "agent" in st.session_state
        else []
    )
    for message in active_messages:
        normalized = normalize_chat_message(message)
        if normalized is None:
            continue
        role, content = normalized
        with st.chat_message(role):
            st.markdown(content)

    question = st.chat_input(
        "Ask a question about your documents",
        disabled="agent" not in st.session_state,
    )
    if question:
        conversation = next(
            item
            for item in st.session_state.conversations
            if item["thread_id"] == active_thread_id
        )
        pending_turn = st.session_state.get("pending_turn")
        if (
            pending_turn
            and pending_turn["thread_id"] == active_thread_id
            and pending_turn["question"] == question
        ):
            user_message_id = pending_turn["message_id"]
        else:
            user_message_id = str(uuid.uuid4())
            st.session_state.pending_turn = {
                "thread_id": active_thread_id,
                "question": question,
                "message_id": user_message_id,
            }
        if not active_messages:
            conversation["title"] = conversation_title(question)
        conversation["updated_at"] = datetime.now(timezone.utc).isoformat()
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching and analyzing your documents..."):
                result = None
                try:
                    result = st.session_state.agent.invoke(
                        {
                            "messages": [
                                HumanMessage(
                                    content=question,
                                    id=user_message_id,
                                )
                            ]
                        },
                        config={
                            "configurable": {
                                "thread_id": active_thread_id
                            }
                        },
                    )
                    answer = final_text(result)
                    if result.get("messages") and isinstance(
                        result["messages"][-1], AIMessage
                    ):
                        st.session_state.pop("pending_turn", None)
                except Exception as exc:
                    answer = f"I couldn't answer that question: {exc}"
            st.markdown(answer)

    if "agent" not in st.session_state:
        st.info("Upload and process at least one document to begin.")


if __name__ == "__main__":
    main()
