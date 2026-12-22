# DocuMind AI — Agentic Document Intelligence System

> An Agentic RAG application that transforms document collections into an intelligent knowledge assistant using LangChain, LangGraph, Deep Agents, Google Gemini, and Qdrant.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C)
![DeepAgents](https://img.shields.io/badge/DeepAgents-Multi--Agent-blueviolet)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-red)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9)

---

## Overview

**DocuMind AI** is an Agentic Retrieval-Augmented Generation (RAG) application that enables users to upload documents and interact with their content through an intelligent AI assistant.

Unlike a basic document Q&A chatbot, DocuMind AI uses an agent-based workflow to retrieve relevant document passages, delegate detailed analysis to specialized subagents, and synthesize grounded answers with source attribution.

The application combines semantic retrieval, multi-agent orchestration, conversation management, and answer validation to provide a more reliable document intelligence experience.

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
- **Conversation Management:** Create, switch, clear, and delete chats within the application session.

---

## Architecture

DocuMind AI follows an agentic document retrieval and analysis workflow.

### Architecture Flow

```text
             PDF / TXT / Markdown Files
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
                       |
                       v
                  User Question
                       |
                       v
                LangGraph Workflow
                       |
                       v
                 Main AI Agent
                       |
                       v
              search_documentation
                       |
                       v
               Semantic Retrieval
                       |
                       v
              Retrieved Document Chunks
                       |
                       v
               Deep Agents Backend
                       |
                       v
             Chunk-Analyst Subagents
                 (Parallel Analysis)
                       |
                       v
                Evidence Synthesis
                       |
                       v
               Answer Validation
                       |
                       v
                 Grounded Answer
                       |
                       v
                  Streamlit UI
```

### How It Works

1. **Document Ingestion:** Users upload PDF, TXT, or Markdown files through the Streamlit interface.
2. **Text Extraction:** The application extracts text while preserving page-level metadata where available.
3. **Text Chunking:** `RecursiveCharacterTextSplitter` divides documents into smaller chunks with overlapping context.
4. **Embedding Generation:** Google Gemini converts document chunks into vector representations.
5. **Persistent Indexing:** Document vectors and metadata are stored in dataset-specific Qdrant collections.
6. **Semantic Retrieval:** The main agent invokes the `search_documentation` tool to find relevant document chunks.
7. **Subagent Delegation:** The coordinating agent delegates relevant chunk-analysis tasks to specialized subagents.
8. **Evidence Synthesis:** The main agent combines the analysis results and prepares a response with source references.
9. **Answer Validation:** A validation step reviews grounding and citations and can return a corrected answer when necessary.
10. **Response:** The final grounded response is displayed in the Streamlit chat interface.

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python | Application development |
| Frontend | Streamlit | Document upload and chat interface |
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
+-- main.py                  # Streamlit application and LangGraph workflow
+-- agent.py                 # Standalone fixed-corpus agent example
+-- filereader.py            # Document loading and text extraction
+-- indexing.py              # Sample corpus chunking and indexing
+-- retrieval.py             # Retrieval configuration and filtering
+-- tools.py                 # Retrieval tool and agent backend
+-- prompts.py               # Coordinator and subagent instructions
+-- grounding.py             # Answer and citation validation
|
+-- tests/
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

### 4. Run the Application

```bash
uv run streamlit run main.py
```

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

### 5. Use DocuMind AI

1. Upload one or more PDF, TXT, or Markdown documents.
2. Process the uploaded documents.
3. Ask questions about their contents.
4. The agent retrieves relevant passages and delegates detailed analysis.
5. Review the generated answer and its source references.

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

Users can create and switch between conversations, clear their current conversation, and delete chats.

**Current limitation:** Conversation checkpoints and chat metadata are maintained in memory. They do not persist across application restarts. Qdrant document indexes, however, are persistent.

---

## Testing

The project includes automated tests for retrieval, citation validation, source attribution, and agent orchestration.

Run the test suite:

```bash
uv run pytest -q
```

Latest verification:

- 30 tests passed.
- Python compilation checks passed.
- Git whitespace checks passed.
- Tests used mocks and local Qdrant; no live Gemini API calls were required.

---

## Current Limitations

- Conversation history is not persisted across application restarts.
- The optional retrieval score threshold requires corpus-specific configuration.
- Semantic verification of a corrected answer is not independently repeated through a second validation call.
- The standalone `agent.py` example uses a separate legacy in-memory indexing workflow.

---

## Future Improvements

- FastAPI backend integration.
- Persistent conversation history.
- Improved retrieval strategies and evaluation.
- Application deployment.
- Additional document formats and advanced document-processing capabilities.

---

## License

See the repository's license file for applicable licensing terms.
