"""FastAPI HTTP boundary for the existing DocuMind pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import hashlib
import threading
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.documents import Document
from pypdf import PdfReader

from main import build_agent, conversation_title, final_text
from grounding import references_from_messages

app = FastAPI(title="DocuMind AI API", version="1.0.0")
_lock = threading.RLock()
_graph = None
_chats: dict[str, dict] = {}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=20_000)
    thread_id: str


class ThreadResponse(BaseModel):
    thread_id: str
    title: str
    created_at: str
    updated_at: str


def _new_chat() -> dict:
    now = datetime.now(timezone.utc).isoformat()
    return {"thread_id": str(uuid.uuid4()), "title": "New Chat", "created_at": now, "updated_at": now}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents/process")
async def process_documents(files: list[UploadFile] = File(...)):
    global _graph
    if not files:
        raise HTTPException(400, "Upload at least one document.")
    documents: list[Document] = []
    dataset_parts: list[tuple[str, bytes]] = []
    try:
        for upload in files:
            data = await upload.read()
            name = upload.filename or "upload"
            if not data:
                raise HTTPException(422, f"{name} is empty.")
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{name} exceeds the 25 MiB upload limit.")
            suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
            if suffix not in {"pdf", "txt", "md"}:
                raise HTTPException(415, f"Unsupported document type: {name}")
            dataset_parts.append((name, data))
            if suffix == "pdf":
                pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
                documents.extend(Document(page_content=text, metadata={"source": name, "page": page_no})
                                 for page_no, text in enumerate(pages, 1) if text.strip())
            else:
                text = data.decode("utf-8", errors="replace")
                if text.strip():
                    documents.append(Document(page_content=text, metadata={"source": name}))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Could not read uploaded documents: {exc}") from exc
    if not documents:
        raise HTTPException(422, "No readable text was found in the uploaded documents.")
    digest = hashlib.sha256()
    for name, data in dataset_parts:
        digest.update(name.encode("utf-8")); digest.update(data)
    try:
        graph, chunk_count = build_agent(documents, dataset_id=digest.hexdigest())
    except Exception as exc:
        raise HTTPException(500, f"Document indexing failed: {exc}") from exc
    with _lock:
        _graph = graph
        _chats.clear()
        chat = _new_chat()
        _chats[chat["thread_id"]] = chat
    return {"status": "processed", "file_count": len(files), "document_count": len(documents),
            "chunk_count": chunk_count, "thread_id": chat["thread_id"]}


@app.post("/chats/new", response_model=ThreadResponse)
def create_chat():
    with _lock:
        chat = _new_chat()
        _chats[chat["thread_id"]] = chat
        return chat


@app.get("/chats", response_model=list[ThreadResponse])
def list_chats():
    with _lock:
        return sorted(_chats.values(), key=lambda c: c["updated_at"], reverse=True)


@app.get("/chats/{thread_id}")
def get_chat(thread_id: str):
    with _lock:
        chat = _chats.get(thread_id)
        graph = _graph
    if chat is None:
        raise HTTPException(404, "Conversation not found.")
    messages = graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", []) if graph else []
    history = []
    for message in messages:
        if isinstance(message, HumanMessage):
            history.append({"role": "user", "content": message.text})
        elif isinstance(message, AIMessage) and not message.tool_calls:
            history.append({"role": "assistant", "content": message.text})
    return {"conversation": chat, "messages": history}


@app.delete("/chats/{thread_id}")
def delete_chat(thread_id: str):
    with _lock:
        if thread_id not in _chats:
            raise HTTPException(404, "Conversation not found.")
        if _graph is not None:
            _graph.checkpointer.delete_thread(thread_id)
        del _chats[thread_id]
    return {"status": "deleted", "thread_id": thread_id}


@app.post("/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(422, "Question must not be blank.")
    with _lock:
        graph = _graph
        item = _chats.get(request.thread_id)
        if item is None:
            raise HTTPException(404, "Conversation not found.")
        if graph is None:
            raise HTTPException(409, "Process documents before starting a chat.")
        previous = graph.get_state({"configurable": {"thread_id": request.thread_id}}).values.get("messages", [])
        result = graph.invoke({"messages": [HumanMessage(content=question, id=str(uuid.uuid4()))]},
                              config={"configurable": {"thread_id": request.thread_id}})
        answer = final_text(result)
        item["updated_at"] = datetime.now(timezone.utc).isoformat()
        if not previous:
            item["title"] = conversation_title(question)
    new_messages = result.get("messages", [])[len(previous):]
    references = set(references_from_messages(new_messages))
    for message in new_messages:  # the fast pipeline attaches sources to its answer
        if isinstance(message, AIMessage):
            references.update(tuple(ref) for ref in message.additional_kwargs.get("sources", []))
    sources = [{"source": source, "page": page} for source, page in sorted(
        references, key=lambda ref: (ref[0], ref[1] or 0)
    )]
    return {"thread_id": request.thread_id, "answer": answer, "sources": sources}
