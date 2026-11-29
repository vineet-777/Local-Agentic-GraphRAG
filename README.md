# Local Agentic GraphRAG

A local GraphRAG multi-agent system. Upload PDF or DOCX files and get dual-path **Vector RAG + Knowledge Graph** answers — **100% local**, powered by LM Studio and LangGraph.

## How It Works

```text
Upload PDF/DOCX -> Extract Text -> Chunk -> Embed (ChromaDB) + Build Graph (graph.json)
                                                  |
                  Query -> [LangGraph Router] -> Vector DB or Knowledge Graph
                                              -> LLM (LM Studio) -> Answer + Reasoning Trace
```

## Architecture

| Component | Technology | Default Model |
|---|---|---|
| Router Agent | LM Studio | `google/gemma-4-e4b` |
| Synthesiser | LM Studio | `google/gemma-4-e4b` |
| Embeddings | LM Studio | `text-embedding-nomic-embed-text-v1.5` |
| Vector Store | ChromaDB | — |
| Knowledge Graph | JSON (`graph.json`) | — |
| Orchestration | LangGraph | — |
| Backend API | FastAPI | — |
| Frontend | Streamlit | — |

## Prerequisites

1. **Python 3.11+**
2. **LM Studio** installed and running on `http://localhost:1234`
3. Load these models in LM Studio:
   - `google/gemma-4-e4b` — Router + Synthesiser (Q4_K_M GGUF recommended)
   - `text-embedding-nomic-embed-text-v1.5` — Embeddings

> **Hardware note:** Defaults are tuned for 4 GB VRAM GPUs (e.g., AMD Radeon RX 6500M). `CONTEXT_LENGTH` defaults to `4096` for VRAM safety and all model/endpoint settings can be overridden via environment variables (see [`.env.example`](.env.example)).

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional: copy and customize environment overrides
cp .env.example .env

# 4. Terminal 1: Start the FastAPI backend
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000

# 5. Terminal 2: Start the Streamlit UI
streamlit run ui/app.py
```

On Windows, you can also launch both terminals with `scripts\start_graphrag.bat`.

Then:
1. Open `http://localhost:8501` in your browser
2. Create an account or sign in on the welcome screen
3. Upload PDF/DOCX documents from the sidebar and monitor live ingestion progress
4. Ask questions in **Query Studio** (with SSE streaming and reasoning trace) or inspect entities and triples in **Knowledge Graph Explorer**

## Project Structure

```text
├── .github/workflows/ci.yml   # Automated lint and offline unit/contract tests
├── .streamlit/config.toml     # Streamlit dark engineering studio theme
├── api/
│   ├── auth.py                # SQLite + Argon2 authentication and bearer sessions
│   ├── chats.py               # Per-user persistent conversation & trace storage
│   └── server.py              # FastAPI endpoints (auth, upload, SSE query, conversations)
├── benchmarks/                # Isolated evaluation suite, datasets, and summary tables
├── core/
│   ├── config.py              # Centralized settings, prompts, and health checks
│   ├── engine.py              # LangGraph routing, retrieval, streaming, and suggestions
│   ├── graph_builder.py       # LLM triple extraction and graph.json merging
│   ├── ingest.py              # PDF/DOCX extraction, chunking, and ChromaDB embedding
│   └── retrievers.py          # VectorRetriever + GraphRetriever
├── docs/
│   ├── architecture.md        # Detailed system design & implementation notes
│   └── vtu-project-report.md  # Academic project report
├── scripts/
│   └── start_graphrag.bat     # Windows two-terminal launcher
├── ui/
│   └── app.py                 # Streamlit frontend (Query Studio + Graph Explorer)
├── .env.example               # Documented environment variable overrides
├── pyproject.toml             # Project metadata, ruff, and pytest settings
├── requirements.txt           # Runtime Python dependencies
├── requirements-dev.txt       # Development & CI tooling (ruff, pytest, httpx)
└── README.md
```

## API Endpoints

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/auth/signup` | `POST` | No | Create an account and return a bearer token |
| `/api/auth/signin` | `POST` | No | Authenticate and return a bearer token |
| `/api/auth/me` | `GET` | Bearer | Return the signed-in user |
| `/api/auth/logout` | `POST` | Bearer | Revoke the current session |
| `/api/conversations` | `GET` | Bearer | List the signed-in user's conversations |
| `/api/conversations/{id}` | `GET` | Bearer | Load an owned conversation with message traces |
| `/api/conversations/{id}` | `PATCH` | Bearer | Rename an owned conversation |
| `/api/conversations/{id}` | `DELETE` | Bearer | Delete an owned conversation |
| `/api/upload` | `POST` | Bearer | Upload PDF/DOCX files for background ingestion |
| `/api/upload-status` | `GET` | Bearer | Poll background processing progress |
| `/api/query` | `POST` | Bearer | Ask a question (JSON or `text/event-stream` SSE) |
| `/api/suggested-inquiries` | `POST` | Bearer | Generate context-aware follow-up questions |
| `/api/health` | `GET` | No | LM Studio connectivity + database readiness |

Signup and sign-in return an opaque bearer token that expires after seven days. Passwords are stored as Argon2 hashes and account/session/chat data is persisted locally in `db/auth.sqlite3`.

> Accounts authenticate access to the local GraphRAG API. The indexed knowledge base (`db/chromadb/` and `db/graph.json`) is shared across accounts on a local installation.

## Development, Testing & Benchmarks

```bash
# Install dev tooling
pip install -r requirements-dev.txt

# Lint check
ruff check .

# Run offline API contract & benchmark unit tests
python -m unittest discover -s benchmarks -p "test_*.py" -v
```

See [`benchmarks/results/evaluation_summary.md`](benchmarks/results/evaluation_summary.md) and [`benchmarks/results/table_7_3_measurements.md`](benchmarks/results/table_7_3_measurements.md) for benchmark methodology and recorded evaluation metrics.
