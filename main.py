"""Streamlit interface for asking questions about uploaded documents."""

from __future__ import annotations

import hashlib
import io
import logging
import random
import re
import time
import uuid

import streamlit as st
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_core.messages import AIMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()


from prompts import (
    CHUNK_ANALYST_INSTRUCTIONS,
    RAG_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
)


logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 20
EMBEDDING_REQUEST_INTERVAL_SECONDS = 5.0
EMBEDDING_MAX_RETRIES = 5
EMBEDDING_RETRY_BASE_SECONDS = 5.0
EMBEDDING_RETRY_MAX_DELAY_SECONDS = 60.0
EMBEDDING_RETRY_MAX_TOTAL_SECONDS = 300.0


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


def add_documents_in_batches(
    vector_store: InMemoryVectorStore,
    embeddings: GoogleGenerativeAIEmbeddings,
    chunks: list[Document],
    progress_callback=None,
    embedding_cache: dict[str, list[float]] | None = None,
) -> None:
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

    # Populate this attempt's new vector store from the persistent per-file cache.
    # A failed build can then be retried without re-embedding successful batches.
    for document, key in zip(chunks, chunk_keys, strict=True):
        vector = embedding_cache[key]
        document_id = document.id or str(uuid.uuid4())
        vector_store.store[document_id] = {
            "id": document_id,
            "vector": vector,
            "text": document.page_content,
            "metadata": document.metadata,
        }

    if progress_callback:
        progress_callback(total_chunks, total_chunks, f"Indexed {total_chunks}/{total_chunks} chunks.")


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


def uploaded_file_to_document(uploaded_file) -> Document:
    """Extract text from a supported Streamlit UploadedFile."""
    raw_data = uploaded_file.getvalue()
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if suffix == "pdf":
        reader = PdfReader(io.BytesIO(raw_data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = raw_data.decode("utf-8", errors="replace")

    if not text.strip():
        raise ValueError(f"No readable text was found in {uploaded_file.name}.")

    return Document(page_content=text, metadata={"source": uploaded_file.name})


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
):
    """Build the session-local vector index, Deep Agent, and graph workflow."""
    embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)
    vector_store = InMemoryVectorStore(embeddings)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    add_documents_in_batches(
        vector_store,
        embeddings,
        chunks,
        progress_callback,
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
        retrieved_docs = vector_store.similarity_search(query, k=min(4, len(chunks)))
        batch_id = uuid.uuid4().hex[:8]
        uploads: list[tuple[str, bytes]] = []
        saved_paths: list[str] = []

        for index, doc in enumerate(retrieved_docs, start=1):
            path = f"/retrieved/{batch_id}/chunk_{index}.md"
            content = (
                f"# Source: {doc.metadata.get('source', 'unknown')}\n\n"
                f"{doc.page_content}"
            )
            uploads.append((path, content.encode("utf-8")))
            saved_paths.append(path)

        backend.upload_files(uploads)
        return f"Saved {len(saved_paths)} document chunks:\n" + "\n".join(saved_paths)

    instructions = (
        RAG_WORKFLOW_INSTRUCTIONS
        + "\n\n"
        + SUBAGENT_DELEGATION_INSTRUCTIONS.format(max_concurrent_analysts=3)
    )
    analyst = {
        "name": "chunk-analyst",
        "description": "Analyze one retrieved document chunk for the user's question.",
        "system_prompt": CHUNK_ANALYST_INSTRUCTIONS,
    }
    deep_agent = create_deep_agent(
        model=init_chat_model(
    model="google_genai:gemini-3.5-flash-lite"
),
        tools=[search_documentation],
        backend=backend,
        system_prompt=instructions,
        subagents=[analyst],
    )
    graph = create_agent_graph(deep_agent)
    return graph, len(chunks)


def create_agent_graph(deep_agent):
    """Compile the existing Deep Agent node with in-memory thread checkpoints."""

    def agent_node(state: MessagesState) -> dict[str, list[AIMessage]]:
        """Run the Deep Agent with the full checkpointed conversation state."""
        messages = state["messages"]
        if not messages or not isinstance(messages[-1], HumanMessage):
            # A replay with the same HumanMessage ID replaces the existing turn
            # in MessagesState, leaving its saved answer after it. Skip the node.
            return {"messages": []}

        answer_id = f"answer-{messages[-1].id or uuid.uuid4()}"
        try:
            result = deep_agent.invoke({"messages": messages})
            input_count = len(messages)
            new_messages = result.get("messages", [])[input_count:]
            assistant_messages = [
                message
                for message in new_messages
                if isinstance(message, AIMessage) and not message.tool_calls
            ]

            if assistant_messages:
                answer = assistant_messages[-1]
                content = answer.content
                if (isinstance(content, str) and content.strip()) or (
                    isinstance(content, list) and content
                ):
                    return {"messages": [answer.model_copy(update={"id": answer_id})]}

            return {
                "messages": [
                    AIMessage(
                        content="The agent completed the request but did not return a text response.",
                        id=answer_id,
                    )
                ]
            }
        except Exception as exc:
            return {
                "messages": [
                    AIMessage(
                        content=f"I couldn't answer that question: {exc}",
                        id=answer_id,
                    )
                ]
            }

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

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    with st.sidebar:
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
                    documents = [uploaded_file_to_document(item) for item in uploaded_files]
                    agent, chunk_count = build_agent(
                        documents,
                        progress_callback=update_indexing_progress,
                        embedding_cache=embedding_cache,
                    )
                st.session_state.agent = agent
                st.session_state.file_set_id = current_file_set
                st.session_state.messages = []
                st.session_state.thread_id = str(uuid.uuid4())
                indexing_progress.progress(1.0, text="Document indexing complete.")
                st.success(f"Indexed {len(documents)} files into {chunk_count} chunks.")
            except Exception as exc:
                st.error(f"Could not process the documents: {exc}")

        if uploaded_files and "file_set_id" in st.session_state:
            if file_set_id(uploaded_files) != st.session_state.file_set_id:
                st.warning("The selected files changed. Process them before asking questions.")

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask a question about your documents",
        disabled="agent" not in st.session_state,
    )
    if question:
        if (
            st.session_state.messages
            and st.session_state.messages[-1]["role"] == "user"
            and st.session_state.messages[-1]["content"] == question
        ):
            user_message = st.session_state.messages[-1]
        else:
            user_message = {
                "role": "user",
                "content": question,
                "id": str(uuid.uuid4()),
            }
            st.session_state.messages.append(user_message)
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
                                    id=user_message["id"],
                                )
                            ]
                        },
                        config={
                            "configurable": {
                                "thread_id": st.session_state.thread_id
                            }
                        },
                    )
                    answer = final_text(result)
                except Exception as exc:
                    answer = f"I couldn't answer that question: {exc}"
            st.markdown(answer)

        answer_message = result.get("messages", [])[-1] if result else None
        answer_id = getattr(answer_message, "id", None) or f"answer-{user_message['id']}"
        if not any(message.get("id") == answer_id for message in st.session_state.messages):
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "id": answer_id}
            )

    if "agent" not in st.session_state:
        st.info("Upload and process at least one document to begin.")


if __name__ == "__main__":
    main()
