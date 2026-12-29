from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from fast_rag import NOT_FOUND, KeywordIndex, Plan, Search, create_fast_graph

DOCS = [Document(page_content="Seas rose 8 inches.", metadata={"source": "a.pdf", "page": 2}),
        Document(page_content="Warming was 1.1 degrees.", metadata={"source": "b.pdf", "page": 5})]
NAMES = {"a.pdf": "A review", "b.pdf": "A report"}


class Store:
    def __init__(self):
        self.queries = []

    def similarity_search_with_score(self, query, k, filter=None):
        assert type(query) is str  # Gemini embeddings drop str subclasses
        self.queries.append(query)
        return [(DOCS[0], 0.9)]


class Model:
    def __init__(self, plan, *replies):
        self.plan, self.replies, self.prompts = plan, list(replies), []

    def with_structured_output(self, schema):
        def run(_):
            if self.plan is None:
                raise ValueError("bad plan")
            return self.plan
        return RunnableLambda(run)

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        return AIMessage(content=self.replies.pop(0))


def ask(model, store):
    graph = create_fast_graph(store, model, NAMES)
    result = graph.invoke({"messages": [HumanMessage(content="q", id="1")]},
                          config={"configurable": {"thread_id": "t"}})
    return result["messages"][-1]


def test_one_answer_call_and_returns_sources():
    model = Model(Plan(searches=[Search(query="seas")]), "Seas rose 8 inches [a.pdf, p. 2].")
    message = ask(model, Store())
    assert len(model.prompts) == 1
    assert message.additional_kwargs["sources"] == [("a.pdf", 2)]


def test_failed_plan_falls_back_to_the_question():
    store = Store()
    assert ask(Model(None, NOT_FOUND), store).text == NOT_FOUND
    assert store.queries == ["q"]


def test_each_planned_search_can_be_limited_to_one_document():
    client = QdrantClient(":memory:")
    client.create_collection("c", vectors_config=models.VectorParams(size=16, distance=models.Distance.COSINE))
    store = QdrantVectorStore(client=client, collection_name="c", embedding=DeterministicFakeEmbedding(size=16))
    store.add_documents(DOCS)
    plan = Plan(searches=[Search(query="seas", document="a.pdf"), Search(query="warming", document="b.pdf")])
    model = Model(plan, "8 inches [a.pdf, p. 2]. 1.1 degrees [b.pdf, p. 5].")
    message = ask(model, store)
    assert "Seas rose" in model.prompts[0] and "Warming was" in model.prompts[0]
    assert message.additional_kwargs["sources"] == [("a.pdf", 2), ("b.pdf", 5)]


def test_bad_citation_is_regenerated_then_fails_closed():
    model = Model(Plan(searches=[Search(query="x")]), "x [z.pdf, p. 9].", "x [z.pdf, p. 9].")
    assert ask(model, Store()).text.startswith("I couldn't verify")
    assert len(model.prompts) == 2


def test_keyword_search_adds_a_chunk_that_vector_search_missed():
    model = Model(Plan(searches=[Search(query="warming degrees")]), "1.1 degrees [b.pdf, p. 5].")
    graph = create_fast_graph(Store(), model, NAMES, DOCS)  # Store only ever returns a.pdf
    graph.invoke({"messages": [HumanMessage(content="Compare warming with another result", id="1")]},
                 config={"configurable": {"thread_id": "t"}})
    assert "Warming was" in model.prompts[0]
    assert KeywordIndex(DOCS).search("warming", 5, source="a.pdf") == []
