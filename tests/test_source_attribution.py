from __future__ import annotations

from io import BytesIO
from itertools import chain
from pathlib import Path
import sys
from threading import Lock
from time import sleep

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from deepagents import create_deep_agent
from pypdf import PdfReader
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).parents[1]))
from grounding import AnswerValidation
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

        def invoke(self, state, config=None):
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


def test_graph_passes_unnamed_deepagents_task_result_as_analyst_evidence(capsys):
    answer = "Deadlock is a state where processes wait indefinitely. [Deadlock.pdf, p. 2]"

    class MockValidator:
        def __init__(self):
            self.messages = None

        def with_structured_output(self, schema):
            assert schema is AnswerValidation
            return self

        def invoke(self, messages):
            self.messages = messages
            return AnswerValidation(
                grounded=True,
                citations_relevant=True,
                complete=True,
                contradictions_handled=True,
                corrected_answer=answer,
            )

    class MockAgent:
        def invoke(self, state, config=None):
            return {"messages": [
                *state["messages"],
                AIMessage(content="", tool_calls=[{
                    "name": "task", "args": {"description": "explain deadlock"},
                    "id": "task-call-1", "type": "tool_call",
                }]),
                ToolMessage(
                    "Deadlock is when processes wait forever.",
                    tool_call_id="task-call-1",
                ),
                ToolMessage(
                    'Reference JSON: {"source":"Deadlock.pdf","page":2}',
                    tool_call_id="search-call-1",
                    name="search_documentation",
                ),
                AIMessage(content=answer),
            ]}

    validator = MockValidator()
    graph = main.create_agent_graph(MockAgent(), validation_model=validator)
    result = graph.invoke(
        {"messages": [
            HumanMessage(content="Old question", id="old-q"),
            ToolMessage(
                'Reference JSON: {"source":"old.pdf","page":9}',
                tool_call_id="old-search",
                name="search_documentation",
            ),
            AIMessage(content="Old answer [old.pdf, p. 9]"),
            HumanMessage(content="Explain Deadlock", id="deadlock-q"),
        ]},
        config={"configurable": {"thread_id": "deadlock-grounding-test"}},
    )

    assert result["messages"][-1].content == answer
    assert "Deadlock is when processes wait forever." in validator.messages[-1].content
    assert "Deadlock.pdf" in validator.messages[-1].content
    assert "old.pdf" not in validator.messages[-1].content
    output = capsys.readouterr().out
    assert '"event": "deep_agent_complete"' in output
    assert '"event": "answer_generation_complete"' in output
    assert '"event": "validator_result"' in output
    assert '"duration_ms":' in output


def test_chat_message_normalizer_supports_langchain_and_dictionary_messages():
    assert main.normalize_chat_message(HumanMessage(content="Question")) == (
        "user", "Question"
    )
    assert main.normalize_chat_message(AIMessage(content="Answer")) == (
        "assistant", "Answer"
    )
    assert main.normalize_chat_message({"role": "user", "content": "Legacy question"}) == (
        "user", "Legacy question"
    )
    assert main.normalize_chat_message(
        {"role": "assistant", "content": "Legacy answer"}
    ) == ("assistant", "Legacy answer")


def test_chat_message_normalizer_skips_empty_unsupported_and_internal_messages():
    from langchain_core.messages import SystemMessage, ToolMessage

    assert main.normalize_chat_message(HumanMessage(content="  ")) is None
    assert main.normalize_chat_message({"role": "user", "content": ""}) is None
    assert main.normalize_chat_message({"role": "system", "content": "internal"}) is None
    assert main.normalize_chat_message(SystemMessage(content="internal")) is None
    assert main.normalize_chat_message(
        ToolMessage(content="internal", tool_call_id="tool-1")
    ) is None
    assert main.normalize_chat_message(object()) is None


def test_chat_message_normalizer_extracts_text_blocks_in_original_order():
    message = AIMessage(
        content=[
            {"type": "text", "text": "First part"},
            {"type": "image", "data": "ignored"},
            {"type": "text", "text": "Second part"},
        ]
    )
    assert main.normalize_chat_message(message) == (
        "assistant", "First part\nSecond part"
    )


def test_new_conversations_and_switching_keep_thread_histories_isolated():
    first = main.new_conversation()
    second = main.new_conversation()
    assert first["thread_id"] != second["thread_id"]

    class MockAgent:
        def invoke(self, state, config=None):
            return {
                "messages": [
                    *state["messages"],
                    AIMessage(content=f"answer for {state['messages'][-1].content}"),
                ]
            }

    graph = main.create_agent_graph(MockAgent())
    graph.invoke(
        {"messages": [HumanMessage(content="Question A", id="a1")]},
        config={"configurable": {"thread_id": first["thread_id"]}},
    )
    graph.invoke(
        {"messages": [HumanMessage(content="Question B", id="b1")]},
        config={"configurable": {"thread_id": second["thread_id"]}},
    )

    first_messages = main.thread_messages(graph, first["thread_id"])
    second_messages = main.thread_messages(graph, second["thread_id"])
    assert [main.normalize_chat_message(item) for item in first_messages] == [
        ("user", "Question A"), ("assistant", "answer for Question A")
    ]
    assert [main.normalize_chat_message(item) for item in second_messages] == [
        ("user", "Question B"), ("assistant", "answer for Question B")
    ]


def test_previous_turn_references_are_not_used_to_validate_current_answer():
    from grounding import AnswerValidation

    class Validator:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return AnswerValidation(
                grounded=True,
                citations_relevant=True,
                complete=True,
                contradictions_handled=True,
                corrected_answer="Current answer [old.pdf, p. 1]",
            )

    class MockAgent:
        def invoke(self, state, config=None):
            messages = list(state["messages"])
            if len(messages) == 1:
                return {
                    "messages": [
                        *messages,
                        ToolMessage(
                            content='Reference JSON: {"source":"old.pdf","page":1}',
                            tool_call_id="search-old",
                            name="search_documentation",
                        ),
                        AIMessage(content="Old answer [old.pdf, p. 1]"),
                    ]
                }
            return {"messages": [*messages, AIMessage(content="Current answer [old.pdf, p. 1]")]}

    graph = main.create_agent_graph(MockAgent(), validation_model=Validator())
    config = {"configurable": {"thread_id": "current-turn-references"}}
    graph.invoke({"messages": [HumanMessage(content="First", id="turn-1")]}, config=config)
    result = graph.invoke(
        {"messages": [HumanMessage(content="Second", id="turn-2")]}, config=config
    )
    assistant = [message for message in result["messages"] if isinstance(message, AIMessage)][-1]
    assert "old.pdf" not in assistant.content
    assert "won't guess" in assistant.content


def test_deepagents_task_calls_run_in_parallel_with_a_three_call_limit():
    lock = Lock()
    activity = {"running": 0, "max_running": 0, "completed": []}

    def analyze(state):
        with lock:
            activity["running"] += 1
            activity["max_running"] = max(
                activity["max_running"], activity["running"]
            )
        sleep(0.03)
        with lock:
            activity["running"] -= 1
            activity["completed"].append(state["messages"][0].content)
        return {"messages": [*state["messages"], AIMessage(content="source evidence")]}

    task_calls = [
        {
            "name": "task",
            "args": {
                "description": f"Question: climate? Analyze /retrieved/chunk_{index}.md",
                "subagent_type": "chunk-analyst",
            },
            "id": f"task-{index}",
            "type": "tool_call",
        }
        for index in range(4)
    ]

    class ToolCallingFakeModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    fake_model = ToolCallingFakeModel(
        messages=iter(
            chain(
                [AIMessage(content="", tool_calls=task_calls)],
                [
                    AIMessage(content="Synthesized answer with source evidence.")
                    for _ in range(8)
                ],
            )
        )
    )
    deep_agent = create_deep_agent(
        model=fake_model,
        tools=[],
        subagents=[
            {
                "name": "chunk-analyst",
                "description": "Analyze one retrieved chunk.",
                "runnable": RunnableLambda(analyze),
            }
        ],
        system_prompt="Use the chunk-analyst task tool.",
    )

    analyst_timing = main._AnalystTaskTimingCallback()
    result = deep_agent.invoke(
        {"messages": [HumanMessage(content="What evidence is in the chunks?")]},
        config={
            "max_concurrency": main.MAX_ANALYST_CONCURRENCY,
            "callbacks": [analyst_timing],
        },
    )

    task_results = [message for message in result["messages"] if getattr(message, "name", None) == "task"]
    assert len(task_results) == 4
    assert len(activity["completed"]) == 4
    assert activity["max_running"] == main.MAX_ANALYST_CONCURRENCY
    assert result["messages"][-1].content.startswith("Synthesized answer")
    assert analyst_timing.summary()["measured_task_count"] == 4
    assert analyst_timing.summary()["task_duration_sum_ms"] > 0


def test_single_and_empty_task_batches_only_run_requested_analysts():
    def run_with_task_count(task_count: int) -> int:
        completed = []

        def analyze(state):
            completed.append(state["messages"][0].content)
            return {"messages": [*state["messages"], AIMessage(content="evidence")]}

        class ToolCallingFakeModel(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        tool_calls = [
            {
                "name": "task",
                "args": {
                    "description": f"Analyze /retrieved/chunk_{index}.md",
                    "subagent_type": "chunk-analyst",
                },
                "id": f"single-task-{index}",
                "type": "tool_call",
            }
            for index in range(task_count)
        ]
        model_messages = []
        if tool_calls:
            model_messages.append(AIMessage(content="", tool_calls=tool_calls))
        model_messages = chain(
            model_messages,
            [AIMessage(content="Finished.") for _ in range(8)],
        )
        deep_agent = create_deep_agent(
            model=ToolCallingFakeModel(messages=iter(model_messages)),
            tools=[],
            subagents=[
                {
                    "name": "chunk-analyst",
                    "description": "Analyze one retrieved chunk.",
                    "runnable": RunnableLambda(analyze),
                }
            ],
            system_prompt="Use task calls only when relevant chunks were selected.",
        )
        deep_agent.invoke(
            {"messages": [HumanMessage(content="Question")]},
            config={"max_concurrency": main.MAX_ANALYST_CONCURRENCY},
        )
        return len(completed)

    assert run_with_task_count(1) == 1
    assert run_with_task_count(0) == 0


def test_agent_instructions_cover_single_empty_parallel_and_citation_behavior():
    formatted = main.RAG_WORKFLOW_INSTRUCTIONS.format(
        max_concurrent_analysts=main.MAX_ANALYST_CONCURRENCY
    )
    assert "If no relevant chunks remain, do not delegate." in formatted
    assert "If one chunk is relevant, launch one" in formatted
    assert "same assistant tool-call message" in formatted
    assert "exact original filename" in main.CHUNK_ANALYST_INSTRUCTIONS
    assert "chunk ID" in main.CHUNK_ANALYST_INSTRUCTIONS
    assert "supports, partially supports, or does not support" in main.CHUNK_ANALYST_INSTRUCTIONS
    assert "combine complementary evidence" in formatted
    assert "explain conflicting evidence" in formatted
    assert "filename, p. N" in formatted
