# DocAgent — RAG + Agent System with Document AI

> **Attribution:** This project is a direct import/fork of the original open-source [Sharvary-HH/DocAgent](https://github.com/Sharvary-HH/DocAgent) repository. It preserves the original architecture, implementation, and MIT License.

An end-to-end retrieval-augmented generation (RAG) pipeline plus a tool-using
LangGraph agent over your own documents. Upload PDFs, scanned images, or text
files; DocAgent validates, chunks, and embeds them into Qdrant, retrieves and
reranks relevant context, and answers with citations — either via a grounded QA
endpoint (`/query`) or via a ReAct agent (`/agent/chat`) with calculator, web
search, and scoped OCR tools.

## Architecture

```
                 ┌─────────────┐        ┌──────────────┐
 PDF/image/text →│  Ingestion  │→ chunks→│   Qdrant     │
                 │ (validated, │        │ (vector DB)  │
                 │  Tesseract) │        └──────┬───────┘
                 └─────────────┘               │ similarity search
                                                ▼
                                        ┌───────────────┐
                                        │ Cross-encoder │
                                        │   reranker    │
                                        └──────┬────────┘
                                               ▼
        FastAPI  ── /query ─────────►  Grounded QA (Ollama, JSON + Pydantic,
                                        citations)
                 ── /agent/chat ────►  LangGraph ReAct agent (doc_id scoped)
                                        tools: retrieve_documents, calculator,
                                        web_search (Tavily), ocr_scan
                                        └─ also exposed via MCP (mcp_server.py)
                                        └─ every run logged to runs/*.jsonl

        Streamlit UI ── talks to FastAPI, shows answers + citations + tool calls
```

## Tech Stack

- **Backend**: Python 3.11, FastAPI, Pydantic v2, Starlette threadpool offloading
- **Agent & RAG**: LangChain, LangGraph, Ollama (LLM + embeddings), Qdrant, `sentence-transformers` cross-encoder reranker
- **Document AI & OCR**: `pypdf`, Pillow, `pdf2image` (Poppler), `pytesseract` (Tesseract)
- **MCP & UI**: `mcp` (`FastMCP` / `MCPServer`), Streamlit, `httpx`
- **Dev & CI**: Pytest, Ruff, Black, Mypy, GitHub Actions, Docker Compose

## Quickstart (Docker Compose)

```bash
cp .env.example .env          # optional: customize models, limits, or Tavily key
docker compose up -d --build
./scripts/pull_ollama_models.sh   # pulls the LLM + embedding model into Ollama
```

Open:
- Streamlit UI: http://localhost:8501
- API docs: http://localhost:8000/docs

Both `Dockerfile` and `Dockerfile.streamlit` run as a non-root `appuser` and include `HEALTHCHECK` probes. Persistent volumes store Qdrant data (`qdrant_storage`), Ollama models (`ollama_data`), uploaded documents (`./data/uploads`), and run traces (`./runs`).

> **Native Ollama tip:** On macOS/Windows, running Ollama natively (`ollama serve`) is typically faster than containerized Ollama. Set `OLLAMA_BASE_URL=http://host.docker.internal:11434` in `.env` and omit the `ollama` service when starting Compose.

## Local Development

### OCR Prerequisites

`tesseract` and `poppler` must be on `PATH` for OCR:
- **macOS**: `brew install tesseract poppler`
- **Debian/Ubuntu**: `sudo apt-get install tesseract-ocr poppler-utils`
- **Windows**: Install Tesseract OCR and Poppler for Windows and add both `bin/` directories to `PATH`.

### Setup & Run

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

docker compose up -d qdrant ollama   # or run both natively
./scripts/pull_ollama_models.sh

uvicorn app.main:app --reload
# in another terminal:
streamlit run streamlit_app/app.py
```

## Environment Variables

See `.env.example` for defaults:
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `OLLAMA_LLM_MODEL` (default `llama3.1`)
- `OLLAMA_EMBED_MODEL` (default `nomic-embed-text`)
- `QDRANT_URL` (default `http://localhost:6333`)
- `QDRANT_COLLECTION` (default `docagent_chunks`)
- `RERANKER_MODEL` (default `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- `TOP_K_RETRIEVE` (default `20`), `TOP_K_RERANK` (default `5`)
- `TAVILY_API_KEY` (optional; `web_search` reports unavailable if unset)
- `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` (optional LangSmith tracing)
- `UPLOAD_DIR` (default `./data/uploads`), `RUNS_DIR` (default `./runs`)
- `MAX_UPLOAD_SIZE_BYTES` (default `26214400` / 25 MiB)
- `MAX_PDF_PAGES` (default `200`)
- `MAX_IMAGE_PIXELS` (default `40000000` / 40 MP)
- `OCR_DPI` (default `200`)

## API Endpoints

- `POST /ingest` — Multipart file upload (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.bmp`, `.txt`, `.md`). Streams uploads with size limits, validates content headers/images/UTF-8, sanitizes filenames, cleans up on failure, and returns `IngestResponse` (`doc_id`, `filename`, `num_pages`, `num_chunks`, `ocr_pages`).
- `POST /query` — `{"question": "...", "doc_id": "optional"}` → Grounded Pydantic-validated `AnswerResponse` (`answer`, `citations`, `grounded`).
- `POST /agent/chat` — `{"message": "...", "doc_id": "optional"}` → LangGraph ReAct agent response (`AgentChatResponse`) with `answer`, `citations` (explicitly cited retrieved chunks), `retrieved_citations` (all retrieved chunks), `tool_calls`, and `run_id`. When `doc_id` is provided, retrieval is scoped to that document.
- `GET /health` — Non-blocking check reporting `{"status": "ok", "qdrant": bool, "ollama": bool}`.

## MCP Integration

The four agent tools are exposed over stdio via MCP:

```bash
python -m app.mcp_server
```

Tools:
- `retrieve_documents_tool(query, doc_id=None)`
- `calculator_tool(expression)` — AST-evaluated arithmetic with length, depth, node-count, and exponentiation limits
- `web_search_tool(query)`
- `ocr_scan_tool(doc_id=None, file_path=None, page_number=1)` — Restricted strictly to files inside `UPLOAD_DIR` (symlinks escaping `UPLOAD_DIR` and path traversal are rejected). Prefer `doc_id`.

## Run Tracing

Every `/query` and `/agent/chat` call appends a structured JSON line (retrieved chunks, tool calls, latencies, final answer) to `runs/<date>.jsonl`.

## Testing & Quality Checks

```bash
# Unit and application tests (no live Qdrant or Ollama required)
pytest -v -m "not integration"

# Live-service integration tests (requires running Qdrant + Ollama)
pytest -v -m integration

# Linting, formatting, and type checking
ruff check app tests streamlit_app
black --check app tests streamlit_app
mypy app
```

## Known Limitations

- **Citations are provenance pointers, not factual verification**: Extracted citations confirm that a `chunk_id` was retrieved during the run, not that the retrieved text entails every claim in the generated answer.
- **Reranking model**: Uses a local Hugging Face cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), which may download weights on first run if not cached.
- **Live E2E tests**: `tests/test_api_ingest_query.py` requires live Qdrant and Ollama instances and is deselected in offline unit runs.

## License

MIT
