# DocuMind AI — Agentic Document Intelligence System

> An Agentic RAG application that transforms document collections into an intelligent knowledge assistant using LangChain, LangGraph, Deep Agents, FastAPI, Google Gemini, and Qdrant.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C)
![DeepAgents](https://img.shields.io/badge/DeepAgents-Multi--Agent-blueviolet)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-red)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9)

---

## Overview

**DocuMind AI** is an Agentic Retrieval-Augmented Generation (RAG) application that enables users to upload documents and interact with their content through an intelligent AI assistant.

Unlike a basic document Q&A chatbot, DocuMind AI uses an agent-based workflow to retrieve relevant document passages, delegate detailed analysis to specialized subagents, and synthesize grounded answers with source attribution.

The application combines semantic retrieval, multi-agent orchestration, conversation management, persistent vector storage, and answer validation to provide a more reliable document intelligence experience.

### Demo

![DocuMind AI Demo](screenshots/photo.png)

*Upload documents, ask questions, and receive AI-generated answers grounded in your document collection.*

---

## Key Features

- **Multi-format Document Upload:** Upload multiple PDF, TXT, and Markdown documents.
- **Document Processing:** Extract text and split documents into smaller overlapping chunks.
- **Gemini Embeddings:** Generate semantic vector representations using Google's Gemini embedding model.
- **Persistent Vector Storage:** Store document embeddings in local Qdrant collections.
- **Dataset Isolation:** Maintain separate vector collections for different document datasets.
- **Intelligent Retrieval:** Retrieve relevant passages using semantic similarity search.
- **Configurable Retrieval:** Control the number of retrieved chunks and optionally apply relevance filtering.
- **Duplicate Handling:** Remove exact duplicate retrieval results while preserving distinct document evidence.
- **Agentic Workflow:** Use an AI coordinator to decide when and how to retrieve information.
- **Parallel Subagent Analysis:** Delegate document analysis tasks to specialized chunk-analyst subagents, with a configured concurrency limit of three.
- **Grounded Answers:** Generate responses based on retrieved document evidence.
- **Source Attribution:** Preserve document filenames, page numbers, and chunk references for citations.
- **Answer Validation:** Review generated answers for grounding, citation relevance, completeness, and contradictions.
- **FastAPI Backend:** Expose document processing, chat, and conversation management through REST API endpoints.
- **Conversation Management:** Create, switch, clear, and delete chats through the application.

---

## Architecture

DocuMind AI uses a separate frontend and backend architecture. Streamlit handles the user interface, while FastAPI exposes the backend functionality and connects requests to the LangGraph and Deep Agents workflow.

### Architecture Flow

```text
                 USER
                  |
                  v
          STREAMLIT FRONTEND
             (main.py)
                  |
                  | HTTP Requests
                  v
           FASTAPI BACKEND
              (api.py)
                  |
                  v
          LANGGRAPH WORKFLOW
                  |
                  v
             MAIN AI AGENT
                  |
          +-------+--------+
          |                |
          v                v
   DOCUMENT RETRIEVAL   SUBAGENT
      (Qdrant)          DELEGATION
          |                |
          v                v
   Retrieved Chunks   Chunk Analysts
          |           (Parallel Analysis)
          |                |
          +-------+--------+
                  |
                  v
           EVIDENCE SYNTHESIS
                  |
                  v
           ANSWER VALIDATION
                  |
                  v
           GROUNDED ANSWER
                  |
                  v
          STREAMLIT FRONTEND
```

### Document Ingestion Flow

```text
       PDF / TXT / Markdown
                 |
                 v
          FastAPI Upload
                 |
                 v
          Document Loading
                 |
                 v
           Text Extraction
                 |
                 v
        Recursive Text Splitting
                 |
                 v
          Gemini Embeddings
                 |
                 v
        Persistent Qdrant Store
```

### How It Works

1. **Document Upload:** Users upload PDF, TXT, or Markdown files through the Streamlit interface.
2. **API Request:** Streamlit sends the uploaded documents to the FastAPI backend.
3. **Text Extraction:** The application extracts text while preserving page-level metadata where available.
4. **Text Chunking:** `RecursiveCharacterTextSplitter` divides documents into smaller chunks with overlapping context.
5. **Embedding Generation:** Google Gemini converts document chunks into vector representations.
6. **Persistent Indexing:** Document vectors and metadata are stored in dataset-specific Qdrant collections.
7. **Semantic Retrieval:** The main agent invokes the `search_documentation` tool to find relevant document chunks.
8. **Subagent Delegation:** The coordinating agent delegates relevant chunk-analysis tasks to specialized subagents.
9. **Evidence Synthesis:** The main agent combines analysis results and prepares a response with source references.
10. **Answer Validation:** A validation step reviews grounding and citations and can return a corrected answer when necessary.
11. **Response:** FastAPI returns the final answer to Streamlit, where it is displayed in the chat interface.

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python | Application development |
| Frontend | Streamlit | Document upload and chat interface |
| Backend API | FastAPI | REST API and backend request handling |
| HTTP Client | Requests | Streamlit-to-FastAPI communication |
| LLM Framework | LangChain | Models, prompts, document processing, and tools |
| Workflow Orchestration | LangGraph | Stateful agent workflow and conversation checkpoints |
| Agent Framework | Deep Agents | Agent orchestration and subagent delegation |
| LLM Provider | Google Gemini | Answer generation and validation |
| Embedding Model | gemini-embedding-001 | Semantic document embeddings |
| Vector Database | Qdrant | Persistent vector storage and retrieval |
| PDF Processing | pypdf | PDF text extraction |
| Text Splitting | RecursiveCharacterTextSplitter | Document chunking |
| Configuration | python-dotenv | Environment variable management |
| Package Manager | uv | Dependency and environment management |

---

## Project Structure

```text
DocuMind-AI/
|
+-- main.py                  # Streamlit frontend and LangGraph workflow
+-- api.py                   # FastAPI backend and REST endpoints
+-- agent.py                 # Standalone fixed-corpus agent example
+-- filereader.py            # Document loading and text extraction
+-- indexing.py              # Sample corpus chunking and indexing
+-- retrieval.py             # Retrieval configuration and filtering
+-- tools.py                 # Retrieval tool and agent backend
+-- prompts.py               # Coordinator and subagent instructions
+-- grounding.py              # Answer and citation validation
|
+-- tests/
|   +-- test_api.py
|   +-- test_grounding.py
|   +-- test_retrieval.py
|   +-- test_source_attribution.py
|
+-- pdfs/                    # Sample documents
+-- screenshots/             # Application screenshots
+-- data/
|   +-- qdrant/              # Local persistent vector storage (generated)
|
+-- pyproject.toml
+-- uv.lock
+-- .python-version
+-- .gitignore
+-- README.md
```

---

## Getting Started

### Prerequisites

- Python version supported by the project's `.python-version` configuration.
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key.

### 1. Clone the Repository

```bash
git clone https://github.com/Som949/DocuMind-AI.git

cd DocuMind-AI
```

### 2. Install Dependencies

```bash
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

Make sure your API key is not committed to GitHub.

### 4. Start the FastAPI Backend

Open the first terminal:

```bash
uv run uvicorn api:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

You can check the backend health endpoint at:

```text
http://127.0.0.1:8000/health
```

### 5. Start the Streamlit Frontend

Open a second terminal:

```bash
uv run streamlit run main.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

**Note:** Both the FastAPI backend and Streamlit frontend must be running to use the application.

### 6. Use DocuMind AI

1. Upload one or more PDF, TXT, or Markdown documents.
2. Click **Process documents** to extract, chunk, embed, and index the documents.
3. Ask questions about their contents.
4. The agent retrieves relevant passages and delegates detailed analysis.
5. Review the generated answer and its source references.

---

## FastAPI Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check backend health |
| POST | `/documents/process` | Upload and process documents |
| POST | `/chats/new` | Create a new conversation |
| GET | `/chats` | List conversations |
| GET | `/chats/{thread_id}` | Retrieve conversation history |
| DELETE | `/chats/{thread_id}` | Delete a conversation |
| POST | `/chat` | Send a question and receive an answer |

Interactive API documentation is available through FastAPI's Swagger UI:

```text
http://127.0.0.1:8000/docs
```

---

## Important Implementation Details

### 1. Persistent Qdrant Storage

DocuMind AI uses Qdrant for persistent vector storage instead of an in-memory-only vector index.

- Each document dataset has its own collection.
- Complete indexes can be reused across application restarts.
- Collection fingerprints help identify changes in document content and metadata.
- Incomplete or mismatched indexes can be rebuilt when required.

### 2. Agentic Retrieval and Subagent Delegation

The main agent coordinates the document-analysis workflow.

It can:
- Invoke document retrieval tools.
- Select relevant retrieved chunks.
- Delegate independent analysis tasks to specialized chunk-analyst subagents.
- Combine the resulting evidence into a final response.

The configured maximum concurrency for analyst tasks is three.

### 3. Source Attribution and Grounding

Document metadata is preserved throughout the retrieval and analysis workflow.

Where available, source references include:

- Original filename.
- PDF page number.
- Chunk ID.
- Chunk index.

A dedicated validation module checks whether generated citations match the retrieved evidence and whether the response is sufficiently grounded.

### 4. Retrieval Quality

Retrieval behavior is configurable through a shared retrieval configuration.

It supports:
- Configurable top-k retrieval.
- Optional minimum cosine similarity score.
- Exact duplicate result removal.
- Preservation of distinct evidence from different pages and documents.

The relevance threshold is disabled by default because an appropriate cutoff depends on the document collection and embedding distribution.

### 5. Conversation Management

LangGraph manages conversation state through thread-based checkpoints.

Users can create and switch between conversations, clear their current conversation, and delete chats through the Streamlit interface and FastAPI backend.

**Current limitation:** Conversation checkpoints and chat metadata are maintained in memory within the running backend process. They do not persist across backend restarts. Qdrant document indexes, however, are persistent.

---

## Testing

The project includes automated tests for:

- FastAPI endpoints and chat lifecycle.
- Retrieval behavior and filtering.
- Citation and answer validation.
- Source attribution.
- Agent orchestration and conversation handling.

Run the complete test suite:

```bash
uv run pytest -q
```

### Latest Verification

- **38 tests passed.**
- API tests: 2 passed.
- Python compilation checks passed.
- Git whitespace checks passed.
- Tests used mocks and local components; no live Gemini API calls were required.

---

## License

See the repository's license file for applicable licensing terms.
