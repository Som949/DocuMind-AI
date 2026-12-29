# DocuMind AI — Adaptive RAG for Multi-Document Q&A

> An intelligent document assistant that answers questions across multiple documents with source citations. DocuMind AI uses adaptive query planning, hybrid retrieval, and citation validation to generate accurate, evidence-grounded answers.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-red)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9)

---

## Overview

**DocuMind AI** is an Adaptive Retrieval-Augmented Generation (RAG) application that transforms document collections into an intelligent knowledge assistant.

Users can upload multiple PDF, TXT, and Markdown documents and ask questions that require information from individual documents or across multiple documents.

Unlike a basic RAG chatbot that performs the same retrieval operation for every question, DocuMind AI adapts its retrieval strategy based on question complexity.

It combines:

- **Adaptive Query Planning:** Breaks complex questions into standalone searches while allowing simple questions to skip unnecessary planning.
- **Hybrid Retrieval:** Combines semantic vector search with BM25 keyword search.
- **Multi-Document Search:** Retrieves and combines evidence across different documents.
- **Conversation Awareness:** Uses chat history to understand follow-up questions.
- **Citation Validation:** Checks whether cited documents and pages were actually retrieved.
- **Persistent Storage:** Stores document embeddings in local Qdrant collections.

### Demo

![DocuMind AI Demo](screenshots/photo.png)

*Upload documents, ask questions, and receive answers grounded in your document collection.*

---

## Key Features

- **Multi-format Document Upload:** Upload multiple PDF, TXT, and Markdown documents.
- **Document Processing:** Extract text and split documents into smaller overlapping chunks.
- **Gemini Embeddings:** Generate semantic vector representations using Google's Gemini embedding model.
- **Persistent Vector Storage:** Store document embeddings in local Qdrant collections.
- **Dataset Isolation:** Maintain separate vector collections for different document datasets.
- **Adaptive Query Routing:** Route simple questions directly to retrieval and complex questions through query planning.
- **Query Decomposition:** Convert multi-part questions into up to three standalone searches.
- **Hybrid Retrieval:** Combine Qdrant vector search and BM25 keyword search using Reciprocal Rank Fusion.
- **Multi-Document Retrieval:** Retrieve evidence from different documents and interleave results to improve coverage.
- **Conversation-Aware Follow-ups:** Resolve references in follow-up questions using chat history.
- **Grounded Answers:** Generate responses using retrieved document evidence.
- **Source Attribution:** Preserve document filenames, page numbers, and chunk references.
- **Citation Validation:** Verify citations against retrieved evidence, with one regeneration attempt and a safe fallback.
- **FastAPI Backend:** Expose document processing, chat, and conversation management through REST API endpoints.
- **Conversation Management:** Create, switch, clear, and delete conversations.

---

## Results

DocuMind AI was evaluated on a **30-question benchmark** across two PDFs: a climate review article and the IPCC AR6 Summary for Policymakers.

It was compared against a plain vector RAG baseline using top-8 chunks and one LLM call. Both systems used the same model, chunks, and embeddings.

### Overall Benchmark Results

| Metric | Plain RAG | DocuMind AI |
|---|---:|---:|
| Judged Accuracy | 25/30 (83.3%) | **30/30 (100%)** |
| All Evidence Pages Retrieved | 88.5% | **100%** |
| Evidence Recall | 94.2% | **100%** |
| Evidence Precision | **32.4%** | 26.7% |
| Median Latency (p50) | **2.27 s** | 4.61 s |
| p95 Latency | **6.50 s** | 10.78 s |
| Cost per 1,000 Questions | **$0.84** | $0.99 |

### Performance by Question Category

| Category | Plain RAG | DocuMind AI |
|---|---:|---:|
| Simple Single-Fact | 8/8 | 8/8 |
| Cross-Document | 4/8 | **8/8** |
| Cross-Page | 5/6 | **6/6** |
| Follow-up | 4/4 | 4/4 |
| Unanswerable | 4/4 | 4/4 |

### Key Takeaways

- Both systems performed equally well on simple questions.
- DocuMind AI improved cross-document accuracy from **4/8 to 8/8**.
- Cross-page accuracy improved from **5/6 to 6/6**.
- Overall judged accuracy improved from **83.3% to 100%**.
- All required evidence pages were retrieved in the DocuMind AI benchmark.

The improvement comes with a trade-off: DocuMind AI has approximately twice the median latency and around 18% higher cost per question. Its evidence precision is also lower than the baseline, meaning it retrieves some additional chunks that are not part of the required evidence.

**Raw per-question results:** `eval_results_final.csv`  
**Benchmark questions and expected evidence:** `eval_set_final.json`

### Benchmark Limitations

- The benchmark contains only 30 questions across two documents and represents one run.
- The LLM judge uses the same Gemini model that generates the answers.
- Questions were generated with assistance from an AI coding assistant, and some facts appear in multiple questions.
- The baseline uses vector search only. The measured improvement reflects query planning, hybrid retrieval, and adaptive routing together; no individual ablation was performed on this benchmark.
- Some follow-up questions can be understood without their conversation history.
- Cost excludes the judge and earlier turns of follow-up conversations.

These results are encouraging, but they should not be treated as statistical proof of general performance.

---

## How the Results Improved

The following experiments used **different question sets**. Compare results within each table rather than directly across tables.

### Step 1: Replacing the Multi-Agent Design

The initial implementation used a coordinator agent with chunk-analyst subagents. Although functional, this approach introduced significant latency and token consumption.

An early five-question experiment compared the original design with a simpler single-call pipeline.

| System | Correct | p50 Latency | Input Tokens (5 Questions) | Cost per 1,000 |
|---|---:|---:|---:|---:|
| Plain RAG | 3/5 | 2.83 s | 5,449 | $0.56 |
| Multi-Agent (Before) | 4/5 | 42.81 s | 400,344 | $18.25 |
| Single-Call Pipeline (After) | 4/5 | 2.67 s | 10,652 | $0.90 |

The single-call pipeline achieved the same accuracy as the multi-agent version on this small test, while becoming approximately **16x faster and 95% cheaper**.

On a larger 30-question, single-document set, the single-call pipeline scored 29/30 compared with 26/30 for plain RAG (28/30 after manual review).

### Step 2: Improving Cross-Document Retrieval

An 18-question hard benchmark exposed a major weakness: the system initially answered only 1 out of 6 cross-document questions correctly.

This experiment guided the next retrieval improvements.

| Version | Correct | Cross-Document | p50 Latency | Cost per 1,000 |
|---|---:|---:|---:|---:|
| Plain RAG (Reference) | 12/18 | 1/6 | ~2 s | ~$0.92 |
| Single-Call Pipeline | 13/18 | 1/6 | 3.5 s | $0.93 |
| + Query Decomposition | 14/18 | 3/6 | 3.8 s | $1.23 |
| + Hybrid BM25 Search | 15/18 (16 after manual review) | 5/6 | 3.6 s | $1.14 |

Between runs, one question was reworded to remove ambiguity, and one earlier failure was caused by a network error.

Adaptive routing was introduced after these experiments and was evaluated separately in the final 30-question benchmark.

---

## What Was Improved

| Problem | Improvement |
|---|---|
| Multi-agent execution took around 43 seconds per question | Replaced the default multi-agent flow with a single LangGraph pipeline |
| A single search could not cover complex questions | Added query planning with up to three standalone searches |
| Follow-up questions lacked context | Planner resolves references using conversation history |
| One document could dominate retrieval results | A document-specific search also runs across all documents, and results are interleaved |
| Exact terms and numerical information were missed | Added hybrid vector and BM25 retrieval |
| Planning every question introduced unnecessary latency | Added adaptive routing so simple questions skip the planner |
| LLM-based validation increased cost | Added code-based citation checks, one regeneration attempt, and a safe fallback |
| `/chat` returned an empty source list | Sources are now attached to the generated answer |

---

## Architecture

DocuMind AI uses a separate frontend and backend architecture. Streamlit handles the user interface, while FastAPI exposes the backend functionality and connects requests to the LangGraph pipeline.

### Adaptive RAG Workflow

```text
                 USER QUESTION
                 (+ Chat History)
                        |
                        v
                  STREAMLIT UI
                    main.py
                        |
                        v
                  FASTAPI BACKEND
                     api.py
                        |
                        v
                 LANGGRAPH PIPELINE
                    fast_rag.py
                        |
                        v
                  QUERY ROUTER
                 (Rule-Based Logic)
                        |
               +--------+--------+
               |                 |
               v                 v
           SIMPLE            COMPLEX /
           QUESTION          FOLLOW-UP
               |                 |
               |                 v
               |            QUERY PLANNER
               |             (1 LLM Call)
               |                 |
               |            1-3 Searches
               |                 |
               +--------+--------+
                        |
                        v
                 HYBRID RETRIEVAL
                        |
              +---------+---------+
              |                   |
              v                   v
          QDRANT VECTOR         BM25
             SEARCH           KEYWORD SEARCH
              |                   |
              +---------+---------+
                        |
                        v
                RECIPROCAL RANK
                    FUSION
                        |
                        v
                ANSWER GENERATION
                   (1 LLM Call)
                        |
                        v
                 CITATION CHECK
                  (In Code)
                        |
              +---------+---------+
              |                   |
              v                   v
          VALID ANSWER       REGENERATE ONCE
              |                   |
              |              +----+----+
              |              |         |
              |              v         v
              |          VALID     SAFE FALLBACK
              |              |         |
              +--------------+---------+
                             |
                             v
                       CITED ANSWER
                             |
                             v
                       STREAMLIT UI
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

1. **Document Upload:** Users upload PDF, TXT, or Markdown documents through the Streamlit interface.
2. **API Request:** Streamlit sends uploaded documents to the FastAPI backend.
3. **Text Extraction:** The application extracts document content while preserving page-level metadata where available.
4. **Text Chunking:** `RecursiveCharacterTextSplitter` divides documents into smaller chunks with overlapping context.
5. **Embedding Generation:** Google Gemini converts document chunks into vector representations.
6. **Persistent Indexing:** Document vectors and metadata are stored in dataset-specific Qdrant collections.
7. **Question Routing:** A rule-based router determines whether the question requires simple retrieval or more complex query planning.
8. **Query Planning:** Complex questions are decomposed into up to three standalone searches. Follow-up references are resolved using conversation history.
9. **Hybrid Retrieval:** Qdrant vector search and BM25 keyword search retrieve relevant passages. Reciprocal Rank Fusion combines the results.
10. **Answer Generation:** Gemini generates an answer using the retrieved document evidence.
11. **Citation Validation:** The grounding module checks citations against retrieved document and page references. If necessary, it attempts one regeneration before using a safe fallback.
12. **Response:** FastAPI returns the final answer and its sources to Streamlit.

**Legacy pipeline:** The original multi-agent implementation remains available through `DOCUMIND_PIPELINE=deep`. It uses Deep Agents and specialized chunk-analyst subagents, but it is not the default pipeline and was not included in the final benchmark.

**Important:** Citation validation confirms that the cited file and page were retrieved. It does not independently prove that the cited passage semantically supports every claim.

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python | Application development |
| Frontend | Streamlit | Document upload and chat interface |
| Backend API | FastAPI | REST API and request handling |
| HTTP Client | Requests | Streamlit-to-FastAPI communication |
| LLM Framework | LangChain | Models, prompts, document processing, and tools |
| Workflow Orchestration | LangGraph | Stateful workflow and conversation checkpoints |
| LLM Provider | Google Gemini | Query planning and answer generation |
| Embedding Model | `gemini-embedding-001` | Semantic document embeddings |
| Vector Database | Qdrant | Persistent vector storage and retrieval |
| Keyword Search | BM25 | Exact-term and keyword-based retrieval |
| Retrieval Fusion | Reciprocal Rank Fusion | Combining vector and keyword search results |
| PDF Processing | pypdf | PDF text extraction |
| Text Splitting | RecursiveCharacterTextSplitter | Document chunking |
| Configuration | python-dotenv | Environment variable management |
| Package Manager | uv | Dependency and environment management |

---

## Project Structure

```text
DocuMind-AI/
|
+-- main.py                  # Streamlit UI, indexing and pipeline selection
+-- api.py                   # FastAPI backend and REST endpoints
+-- fast_rag.py              # Adaptive RAG pipeline (default)
+-- retrieval.py             # Retrieval configuration and filtering
+-- grounding.py             # Answer and citation validation
+-- prompts.py               # Prompts for the legacy multi-agent pipeline
+-- agent.py                 # Older standalone example (not used by the app)
+-- tools.py                 # Older standalone example (not used by the app)
+-- indexing.py              # Older standalone example (not used by the app)
+-- filereader.py            # Older standalone example (not used by the app)
|
+-- tests/
|   +-- test_api.py
|   +-- test_fast_rag.py
|   +-- test_grounding.py
|   +-- test_retrieval.py
|   +-- test_source_attribution.py
|   +-- test_eval_and_fallback.py
|
+-- eval_set*.json            # Benchmark question sets
+-- eval_results*.csv         # Recorded evaluation results
+-- evaluate.py               # Single-document evaluation
+-- evaluate_hard.py          # Multi-document evaluation
|
+-- pdfs/                     # Sample documents
+-- screenshots/              # Application screenshots
+-- data/
|   +-- qdrant/               # Local persistent vector storage (generated)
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

Health check:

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
4. The adaptive pipeline determines the retrieval strategy.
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

DocuMind AI uses Qdrant for persistent vector storage.

- Each document dataset has its own collection.
- Existing indexes can be reused across application restarts.
- Collection fingerprints help identify changes in document content and metadata.
- Incomplete or mismatched indexes can be rebuilt when required.

### 2. Adaptive Retrieval and Query Planning

The default pipeline uses a rule-based router to determine the retrieval strategy.

- Simple questions can go directly to retrieval without an additional planning call.
- Complex questions can be decomposed into up to three standalone searches.
- Follow-up references are resolved using conversation history.
- Document-specific searches help retrieve evidence across multiple documents.

### 3. Hybrid Search

The retrieval pipeline combines two complementary approaches:

- **Vector Search:** Finds semantically similar document passages using Qdrant.
- **BM25 Search:** Finds relevant passages using keyword matching.

Reciprocal Rank Fusion combines the two result lists into a unified ranking.

This helps the system handle both conceptual questions and questions involving exact terms, names, or numerical information.

### 4. Source Attribution and Grounding

Document metadata is preserved throughout the retrieval and answer-generation workflow.

Source references include:

- Original filename.
- PDF page number, where available.

The dedicated grounding module checks whether citations correspond to retrieved evidence and whether the response meets the configured validation conditions.

When validation fails, the pipeline can attempt one regeneration before returning a safe fallback.

### 5. Retrieval Configuration

Retrieval behavior is configurable through shared retrieval settings.

It supports:

- Configurable top-k retrieval.
- Optional minimum cosine similarity score.
- Exact duplicate result removal.
- Preservation of distinct evidence from different pages and documents.

The relevance threshold is disabled by default because an appropriate cutoff depends on the document collection and embedding distribution.

### 6. Conversation Management

LangGraph manages conversation state through thread-based checkpoints.

Users can:

- Create new conversations.
- Switch between recent conversations.
- View conversation history.
- Clear the current conversation.
- Delete conversations.

**Current limitation:** Conversation checkpoints and chat metadata are maintained in memory within the running backend process. They do not persist across backend restarts. Qdrant document indexes, however, are persistent.

---

## Benchmark Evaluation

Run the multi-document benchmark using:

```bash
uv run python evaluate_hard.py \
  --eval-set eval_set_final.json \
  --delay 4 \
  --output my_results.csv
```

Stop the backend before running the benchmark because the local Qdrant store allows one process at a time.

The benchmark makes real Gemini API calls. A full run can consume a significant portion of the available free-tier API quota.

The evaluation compares the default adaptive pipeline against a plain vector RAG baseline using the same documents, chunks, embeddings, and model.

---

## Testing

The project includes automated tests for:

- FastAPI endpoints and chat lifecycle.
- Adaptive RAG routing and retrieval behavior.
- Hybrid retrieval and fallback handling.
- Citation and answer validation.
- Source attribution.
- Conversation handling.

Run the complete test suite:

```bash
uv run pytest -q
```

### Latest Verification

- **56 tests passed** at the last recorded run.
- Tests use mocks and local components, so no live Gemini API calls are required.
- The benchmark evaluation is separate from the automated test suite.