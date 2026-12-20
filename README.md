# DocuMind AI – Agentic Document Intelligence System

> An Agentic RAG application that allows users to upload documents and ask context-aware questions through an intelligent document assistant powered by LangChain, Deep Agents, and Google Gemini.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)](https://www.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9)](https://docs.astral.sh/uv/)

---

## What Is This?

**DocuMind AI** is an Agentic Retrieval-Augmented Generation (RAG) application designed to make document understanding easier and more intelligent.

Instead of relying entirely on a language model's pre-trained knowledge, the application builds a semantic index from uploaded documents, retrieves relevant information, and uses an AI agent to analyze the retrieved content before generating an answer.

Unlike a traditional RAG chatbot, this application uses an agent-based workflow where the main agent can invoke retrieval tools and delegate document analysis tasks to specialized subagents.

The application supports two workflows:

- **Interactive Document Assistant (`main.py`)** — Upload PDF, TXT, or Markdown files and interact with your documents through a Streamlit interface.
- **Fixed-Corpus Agent (`agent.py`)** — Run the agentic retrieval workflow using the predefined sample documents inside the `pdfs/` directory.

---

<!-- ## Demo

![Document Q&A Streamlit application](<screenshots/Screenshot 2026-07-18 204134.png>)

The application provides a document upload interface, semantic document processing, and an interactive chat experience for asking questions about uploaded documents. -->

---

## Features

- Upload multiple PDF, TXT, and Markdown documents.
- Extract text from uploaded documents.
- Split documents into smaller overlapping chunks.
- Generate vector embeddings using Google Gemini.
- Store document embeddings using LangChain's InMemoryVectorStore.
- Perform semantic similarity search to retrieve relevant document chunks.
- Use an AI agent to decide when to retrieve documentation.
- Delegate retrieved document analysis to specialized chunk-analyst subagents.
- Use a coordinating agent to synthesize information from retrieved passages.
- Generate context-aware answers using Google Gemini.
- Maintain conversation history during the active Streamlit session.
- Process multiple documents through a single interface.
- Clear conversation history when required.

---

## How It Works

1. **Document Ingestion** — Users upload PDF, TXT, or Markdown files through the Streamlit interface.
2. **Text Extraction** — The application extracts text from uploaded documents.
3. **Text Chunking** — `RecursiveCharacterTextSplitter` divides documents into smaller chunks of 1,000 characters with 200 characters of overlap.
4. **Embedding Generation** — Google Gemini embeddings convert document chunks into vector representations.
5. **Vector Indexing** — The generated embeddings are stored in LangChain's `InMemoryVectorStore`.
6. **Agentic Retrieval** — The main agent invokes the `search_documentation` tool to retrieve the four most relevant document chunks.
7. **Subagent Delegation** — Retrieved chunks are saved in the agent's virtual filesystem and analyzed by specialized chunk-analyst subagents.
8. **Answer Synthesis** — The coordinating agent combines the analyzed information and generates a grounded response.

### Architecture Flow

```text
        Uploaded PDF / TXT / Markdown Files
                       |
                       v
               Document Loading
                       |
                       v
                 Text Extraction
                       |
                       v
             Recursive Text Splitting
                (1000 / 200)
                       |
                       v
              Gemini Embeddings
                       |
                       v
              InMemoryVectorStore
                       |
                       v
                 AI Main Agent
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
           Parallel Chunk-Analyst Agents
                       |
                       v
              Main Agent Synthesis
                       |
                       v
                Grounded Answer
                       |
                       v
                Streamlit UI
```

---

## Project Structure

```text
DocuMind-AI/
|
+-- main.py              # Main Streamlit application
+-- agent.py             # Fixed-corpus agent workflow
+-- filereader.py        # Document reading and text extraction
+-- indexing.py          # Document chunking and vector indexing
+-- tools.py             # Retrieval tool and agent backend
+-- prompts.py           # Main agent and subagent instructions
+-- pdfs/                # Sample PDF documents
+-- screenshots/         # Application screenshots
+-- pyproject.toml       # Project dependencies
+-- uv.lock              # Dependency lockfile
+-- .python-version      # Python version configuration
+-- .env                 # API credentials (not committed)
+-- README.md
```

### Module Responsibilities

| File | Responsibility |
|---|---|
| `main.py` | Streamlit UI, document processing, agent initialization, and chat management |
| `agent.py` | Configures the main agent and chunk-analyst subagent for sample documents |
| `filereader.py` | Extracts text from PDF files |
| `indexing.py` | Splits documents, generates embeddings, and creates the vector index |
| `tools.py` | Implements semantic retrieval and stores retrieved chunks in the agent backend |
| `prompts.py` | Defines agent instructions, retrieval workflow, and subagent responsibilities |

---

## Getting Started

### Prerequisites

| Requirement | Purpose |
|---|---|
| Python 3.12+ | Application runtime |
| uv | Dependency management |
| Google Gemini API Key | LLM and embedding access |

### 1. Clone the Repository

```bash
git clone https://github.com/Mohamad-Hachem/RAG_LangChain.git

cd RAG_LangChain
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

Use the environment variable names expected by your configured Gemini model and embedding integrations.

### 4. Run the Application

```bash
uv run streamlit run main.py
```

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

### 5. Use the Application

1. Upload one or more PDF, TXT, or Markdown files.
2. Click **Process documents** to extract, chunk, embed, and index the content.
3. Enter your question in the chat interface.
4. The agent retrieves relevant information and analyzes the document chunks.
5. View the generated answer based on your uploaded documents.

---

## Run the Fixed-Corpus Agent

The repository also contains a separate modular workflow that uses sample documents from the `pdfs/` directory.

Run it using:

```bash
uv run python agent.py
```

The application loads the predefined PDF documents, creates their vector index, and executes the example question configured in `agent.py`.

To experiment with different documents:

1. Add your PDF files to the `pdfs/` directory.
2. Update the `DOC_PATHS` variable in `indexing.py`.
3. Modify the `example_query` in `agent.py`.
4. Run the script again.

---

## Key Concepts

### 1. Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with language generation. Instead of relying only on the model's existing knowledge, the application retrieves relevant document passages and provides them as context for generating answers.

### 2. Semantic Search

Semantic search retrieves information based on meaning rather than exact keyword matching. Document chunks and user queries are converted into embeddings to identify relevant passages.

### 3. Agentic RAG

In traditional RAG, retrieval generally follows a predefined pipeline. In Agentic RAG, an AI agent can use retrieval tools as part of its decision-making workflow.

The main agent can decide when to search for information and use the retrieved content to formulate an answer.

### 4. Subagent Delegation

Deep Agents allows the main agent to delegate individual document-analysis tasks to specialized subagents.

The chunk-analyst subagents focus on analyzing retrieved document passages, while the main agent coordinates the workflow and synthesizes the final response.

### 5. Virtual Filesystem

Retrieved document chunks are stored in the Deep Agents virtual filesystem. This allows subagents to access individual chunks through file paths rather than passing all retrieved content directly between agents.

### 6. Document Chunking

Large documents are divided into smaller chunks using `RecursiveCharacterTextSplitter`.

A chunk size of 1,000 characters and an overlap of 200 characters help preserve contextual continuity between neighboring chunks.

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Programming Language | Python 3.12+ | Application development |
| Frontend | Streamlit | Interactive document upload and chat interface |
| RAG Framework | LangChain | Document processing, embeddings, vector search, and tools |
| Agent Framework | Deep Agents | Agent orchestration and subagent delegation |
| LLM Provider | Google Gemini | Context-aware answer generation |
| Embedding Model | Gemini Embeddings | Document and query vector representations |
| Vector Store | InMemoryVectorStore | Semantic document indexing and retrieval |
| PDF Processing | pypdf | PDF text extraction |
| Text Splitting | RecursiveCharacterTextSplitter | Document chunking |
| Configuration | python-dotenv | Environment variable management |
| Package Manager | uv | Dependency and virtual environment management |

---

## Design Decisions

| Design Choice | Reason |
|---|---|
| In-memory vector store | Keeps the application lightweight without requiring an external vector database |
| Semantic retrieval | Finds relevant passages based on contextual meaning |
| Agent-based retrieval | Allows the main agent to invoke retrieval tools when needed |
| Subagent delegation | Separates document analysis from final answer synthesis |
| Virtual filesystem | Provides structured access to retrieved document chunks |
| Streamlit interface | Makes the application easy to interact with without requiring a separate frontend |

---

## License

This project is based on an open-source implementation. Refer to the original repository for its licensing terms.