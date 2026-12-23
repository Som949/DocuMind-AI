from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import pytest
import fastapi.routing
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, HumanMessage

sys.path.insert(0, str(Path(__file__).parents[1]))
import api


class FakeCheckpointer:
    def __init__(self):
        self.deleted = []

    def delete_thread(self, thread_id):
        self.deleted.append(thread_id)


class FakeGraph:
    def __init__(self):
        self.checkpointer = FakeCheckpointer()
        self.threads = {}
        self.questions = []

    def get_state(self, config):
        return type("Snapshot", (), {"values": {"messages": self.threads.get(config["configurable"]["thread_id"], [])}})()

    def invoke(self, state, config):
        thread_id = config["configurable"]["thread_id"]
        messages = self.threads.setdefault(thread_id, [])
        messages.extend(state["messages"])
        self.questions.append(state["messages"][-1].text)
        messages.append(AIMessage(content="Grounded response [guide.pdf, p. 2]"))
        return {"messages": messages}


def setup_function():
    api._graph = None
    api._chats.clear()


async def run_inline(func, *args, **kwargs):
    return func(*args, **kwargs)


def use_inline_route_execution(monkeypatch):
    # This sandbox cannot start worker threads; keep sync FastAPI handlers inline.
    monkeypatch.setattr(fastapi.routing, "run_in_threadpool", run_inline)


@pytest.mark.anyio
async def test_health_and_chat_lifecycle_and_continuity(monkeypatch):
    use_inline_route_execution(monkeypatch)
    graph = FakeGraph()
    monkeypatch.setattr(api, "build_agent", lambda documents, dataset_id: (graph, 3))
    async with AsyncClient(transport=ASGITransport(app=api.app), base_url="http://test") as client:
        assert (await client.get("/health")).json() == {"status": "ok"}
        no_index = await client.post("/chat", json={"question": "Q", "thread_id": "missing"})
        assert no_index.status_code == 404
        processed = await client.post("/documents/process", files={"files": ("notes.txt", b"Document text", "text/plain")})
        assert processed.status_code == 200
        assert processed.json()["chunk_count"] == 3
        thread_id = processed.json()["thread_id"]
        second = (await client.post("/chats/new")).json()
        assert second["thread_id"] != thread_id
        assert len((await client.get("/chats")).json()) == 2

        first_answer = await client.post("/chat", json={"question": "What is it?", "thread_id": thread_id})
        follow_up = await client.post("/chat", json={"question": "Explain more", "thread_id": thread_id})
        assert first_answer.json()["answer"].startswith("Grounded response")
        assert follow_up.status_code == 200
        assert graph.questions == ["What is it?", "Explain more"]
        history = (await client.get(f"/chats/{thread_id}")).json()["messages"]
        assert [item["role"] for item in history] == ["user", "assistant", "user", "assistant"]

        deleted = await client.delete(f"/chats/{thread_id}")
        assert deleted.status_code == 200
        assert graph.checkpointer.deleted == [thread_id]
        assert (await client.get(f"/chats/{thread_id}")).status_code == 404


@pytest.mark.anyio
async def test_document_upload_validation_and_error_responses(monkeypatch):
    use_inline_route_execution(monkeypatch)
    async with AsyncClient(transport=ASGITransport(app=api.app), base_url="http://test") as client:
        empty = await client.post("/documents/process", files={"files": ("empty.md", b"", "text/markdown")})
        assert empty.status_code == 422
        unsupported = await client.post("/documents/process", files={"files": ("file.csv", b"data", "text/csv")})
        assert unsupported.status_code == 415
        invalid_chat = await client.post("/chat", json={"question": " ", "thread_id": "missing"})
        assert invalid_chat.status_code == 422
        not_ready = await client.post("/chat", json={"question": "Q", "thread_id": "missing"})
        assert not_ready.status_code == 404

        monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 3)
        oversized = await client.post("/documents/process", files={"files": ("large.txt", b"four", "text/plain")})
        assert oversized.status_code == 413
