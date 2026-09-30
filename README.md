# DocAgent

<p align="center">
  <strong>Agentic Document Intelligence with RAG, LangGraph & MCP</strong>
</p>

<p align="center">
  <a href="https://github.com/hardikkaurani/DocAgent">GitHub</a>
  ·
  <a href="https://github.com/hardikkaurani/DocAgent/issues">Issues</a>
  ·
  <a href="https://github.com/hardikkaurani">Hardik Kaurani</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-005571?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-Agentic%20RAG-1C3C3C?style=flat-square" />
  <img src="https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C?style=flat-square" />
  <img src="https://img.shields.io/badge/MCP-FastMCP-000000?style=flat-square" />
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white" />
</p>

---

## Overview

**DocAgent** is an agentic document intelligence platform built by **Hardik Kaurani** for combining **Retrieval-Augmented Generation (RAG)**, **tool-using agents**, and **Model Context Protocol (MCP)** into a single document workflow.

The system allows users to ingest documents, retrieve relevant evidence, rerank results, generate grounded answers, and delegate tasks to a LangGraph agent that can use document retrieval, web search, calculation, and OCR tools.

The platform is designed around a **local-first AI stack**, with FastAPI for the backend, Qdrant for vector retrieval, Ollama for local inference, LangGraph for agent orchestration, and Streamlit for the user interface.

---

# Why DocAgent?

Traditional document chat systems generally follow:

```text
Question
   ↓
Vector Search
   ↓
LLM
   ↓
Answer
```

DocAgent extends this into an agentic workflow:

```text
Question
   ↓
LangGraph Agent
   ↓
 ┌───────────────┬───────────────┬───────────────┬─────────────┐
 │               │               │               │             │
Retrieval     Calculator      Web Search         OCR
 │               │               │               │
 └───────────────┴───────────────┴───────────────┴─────────────┘
                         ↓
                 Grounded Response
```

This allows the system to select the appropriate tool instead of relying exclusively on retrieved context.

---

# Architecture

## 1. System Architecture

```mermaid
flowchart TB
    USER[User]

    USER --> UI[Streamlit UI]
    USER --> API[FastAPI REST API]
    USER --> MCPCLIENT[MCP Client]

    UI --> API

    API --> INGEST[Document Ingestion]
    INGEST --> PARSE[Parsing / OCR]
    PARSE --> CHUNK[Document Chunking]
    CHUNK --> EMBED[Embedding Generation]
    EMBED --> VECTOR[(Qdrant)]

    API --> RAG[RAG Pipeline]
    RAG --> VECTOR
    VECTOR --> RERANK[Cross Encoder Reranker]
    RERANK --> LLM[Ollama LLM]
    LLM --> RAG

    API --> AGENT[LangGraph Agent]

    AGENT --> TOOLS[Shared Tool Layer]

    TOOLS --> VECTOR
    TOOLS --> CALC[Calculator]
    TOOLS --> WEB[Tavily Search]
    TOOLS --> OCR[Tesseract OCR]

    MCPCLIENT --> MCPSERVER[MCP Server]
    MCPSERVER --> TOOLS
```

---

## 2. Document Ingestion & Retrieval

```mermaid
flowchart LR
    DOC[Document]

    DOC --> TYPE{File Type}

    TYPE -->|PDF| PDF[PDF Parser]
    TYPE -->|Image| OCR[Tesseract OCR]
    TYPE -->|TXT / MD| TEXT[Text Parser]

    PDF --> CHUNK[Chunking]
    OCR --> CHUNK
    TEXT --> CHUNK

    CHUNK --> EMB[Ollama Embeddings]
    EMB --> QDRANT[(Qdrant)]

    QUERY[User Query] --> QEMB[Query Embedding]
    QEMB --> SEARCH[Vector Search]
    QDRANT --> SEARCH

    SEARCH --> TOP20[Top 20 Candidates]
    TOP20 --> RERANK[Cross Encoder]
    RERANK --> TOP5[Top 5 Relevant Passages]
    TOP5 --> CONTEXT[Grounded Context]
```

---

## 3. LangGraph Agent Workflow

```mermaid
flowchart TD
    START[User Query] --> AGENT[LangGraph ReAct Agent]

    AGENT --> DECIDE{Select Tool}

    DECIDE -->|Document Evidence| RETRIEVE[retrieve_documents]
    DECIDE -->|Calculation| CALC[calculator]
    DECIDE -->|Web Information| SEARCH[web_search]
    DECIDE -->|Scanned Content| OCR[ocr_scan]

    RETRIEVE --> AGENT
    CALC --> AGENT
    SEARCH --> AGENT
    OCR --> AGENT

    AGENT --> CHECK{Enough Evidence?}

    CHECK -->|No| DECIDE
    CHECK -->|Yes| GENERATE[Generate Response]

    GENERATE --> CITATIONS[Citations]
    CITATIONS --> TRACE[Run Trace]
    TRACE --> END[Final Response]
```

---

## 4. MCP Tool Architecture

```mermaid
sequenceDiagram
    participant Client as MCP Client
    participant Server as DocAgent MCP Server
    participant Tools as Shared Tools
    participant Qdrant as Qdrant
    participant Web as Tavily
    participant Files as Documents

    Client->>Server: Tool Request
    Server->>Tools: Execute Tool

    alt retrieve_documents
        Tools->>Qdrant: Vector Search
        Qdrant-->>Tools: Relevant Chunks
    else web_search
        Tools->>Web: Search Query
        Web-->>Tools: Search Results
    else ocr_scan
        Tools->>Files: Read Document
        Files-->>Tools: Document Data
        Tools-->>Tools: OCR Processing
    else calculator
        Tools-->>Tools: Evaluate Expression
    end

    Tools-->>Server: Tool Result
    Server-->>Client: Structured Response
```

---

# Core Features

### Agentic RAG

A LangGraph-powered agent can dynamically choose between document retrieval and auxiliary tools depending on the query.

### Multi-format Document Processing

Supports:

* PDF
* PNG
* JPG / JPEG
* TIFF
* BMP
* TXT
* Markdown

### Vector Retrieval

Documents are chunked, embedded and stored in **Qdrant** for semantic retrieval.

### Reranking

Retrieved candidates are passed through a **cross-encoder reranker** to improve the quality of the final context supplied to the generation layer.

### Local LLM Inference

Ollama provides local inference for:

* chat generation
* document embeddings

### MCP Integration

DocAgent exposes its tool layer through **FastMCP**, allowing compatible MCP clients to interact with the system.

### OCR

Scanned documents and images can be processed through **Tesseract OCR**.

### Web Search

The agent can optionally use **Tavily** for external web search.

### Structured Tracing

Agent and RAG executions can be recorded as structured JSONL traces for debugging and observability.

### Containerized Deployment

The application includes Docker and Docker Compose configuration for running the backend, vector database, Ollama and Streamlit services.

---

# Technology Stack

| Layer              | Technology                            |
| ------------------ | ------------------------------------- |
| Language           | Python                                |
| API                | FastAPI                               |
| Validation         | Pydantic v2                           |
| Agent Framework    | LangGraph                             |
| LLM Framework      | LangChain                             |
| LLM Runtime        | Ollama                                |
| Vector Database    | Qdrant                                |
| Embeddings         | Ollama                                |
| Reranking          | Sentence Transformers / Cross Encoder |
| OCR                | Tesseract                             |
| Tool Protocol      | MCP / FastMCP                         |
| Web Search         | Tavily                                |
| Frontend           | Streamlit                             |
| Database Layer     | SQLAlchemy                            |
| Containerization   | Docker                                |
| Orchestration      | Docker Compose                        |
| Testing            | Pytest                                |
| CI/CD              | GitHub Actions                        |
| Container Registry | GitHub Container Registry             |

---

# RAG Pipeline

DocAgent follows a multi-stage retrieval pipeline:

```text
Document
   │
   ▼
Parsing / OCR
   │
   ▼
Chunking
   │
   ▼
Embedding Generation
   │
   ▼
Qdrant Vector Store
   │
   ▼
Semantic Retrieval
   │
   ▼
Top 20 Candidates
   │
   ▼
Cross-Encoder Reranking
   │
   ▼
Top 5 Passages
   │
   ▼
LLM Generation
   │
   ▼
Grounded Answer + Citations
```

The default retrieval configuration uses:

```text
TOP_K_RETRIEVE = 20
TOP_K_RERANK   = 5
```

---

# Agent Tools

The agent operates through a shared tool layer.

## `retrieve_documents`

Retrieves relevant chunks from the Qdrant vector store.

Returns document context and associated metadata for grounded generation.

## `calculator`

Performs arithmetic calculations required during agent execution.

## `web_search`

Uses Tavily to retrieve information from the public web.

Requires:

```env
TAVILY_API_KEY=
```

## `ocr_scan`

Processes image or scanned PDF content through OCR.

---

# API

DocAgent exposes a FastAPI REST interface.

| Method | Endpoint      | Description                |
| ------ | ------------- | -------------------------- |
| `GET`  | `/health`     | Service health check       |
| `POST` | `/ingest`     | Ingest and index documents |
| `POST` | `/query`      | Run grounded RAG           |
| `POST` | `/agent/chat` | Run the LangGraph agent    |

Interactive API documentation:

```text
http://localhost:8000/docs
```

---

# Example API Usage

## Ingest a document

```bash
curl -X POST "http://localhost:8000/ingest" \
  -F "file=@document.pdf"
```

## Query the knowledge base

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What does the document say about the deployment process?"
  }'
```

## Run the agent

```bash
curl -X POST "http://localhost:8000/agent/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Find the relevant information and summarize it."
  }'
```

---

# MCP Server

Start the MCP server with:

```bash
python -m app.mcp_server
```

The MCP layer exposes the same core tools used by the LangGraph agent.

This keeps the tool implementation centralized while allowing external MCP-compatible clients to interact with DocAgent.

---

# Quick Start

## 1. Clone

```bash
git clone https://github.com/hardikkaurani/DocAgent.git
cd DocAgent
```

## 2. Configure Environment

```bash
cp .env.example .env
```

Configure the required environment variables.

Example:

```env
OLLAMA_BASE_URL=http://localhost:11434

OLLAMA_LLM_MODEL=llama3.1
OLLAMA_EMBED_MODEL=nomic-embed-text

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=docagent_chunks

TOP_K_RETRIEVE=20
TOP_K_RERANK=5

TAVILY_API_KEY=
```

---

# Docker Setup

Start the infrastructure:

```bash
docker compose up -d
```

Pull the required Ollama models:

```bash
./scripts/pull_ollama_models.sh
```

Available services:

| Service   | Address                      |
| --------- | ---------------------------- |
| Streamlit | `http://localhost:8501`      |
| FastAPI   | `http://localhost:8000`      |
| Swagger   | `http://localhost:8000/docs` |
| Qdrant    | `http://localhost:6333`      |
| Ollama    | `http://localhost:11434`     |

---

# Local Development

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements-dev.txt
```

Start infrastructure:

```bash
docker compose up -d qdrant ollama
```

Start FastAPI:

```bash
uvicorn app.main:app --reload
```

Start Streamlit:

```bash
streamlit run streamlit_app/app.py
```

For OCR functionality, ensure **Tesseract** and **Poppler** are installed and available on the system PATH.

---

# Testing

Run the complete test suite:

```bash
pytest
```

The test suite covers areas including:

* document chunking
* request/response schemas
* API behavior
* ingestion and retrieval
* agent behavior
* citation extraction

Tests that require external services can gracefully skip when those services are unavailable.

---

# Observability

DocAgent includes structured execution tracing.

Run information can be stored as JSONL:

```text
runs/
└── <date>.jsonl
```

Traces can contain information such as:

* retrieved chunks
* agent tool calls
* execution metadata
* latency information
* generated responses

Optional LangSmith integration can be configured through:

```env
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=docagent
```

---

# Project Structure

```text
DocAgent/
│
├── app/
│   ├── agent/
│   │   ├── graph.py
│   │   └── tools/
│   │
│   ├── api/
│   │   └── routes/
│   │
│   ├── generation/
│   ├── ingestion/
│   ├── retrieval/
│   ├── tracing/
│   ├── vectorstore/
│   │
│   ├── config.py
│   ├── main.py
│   ├── mcp_server.py
│   └── schemas.py
│
├── streamlit_app/
│
├── tests/
│
├── scripts/
│
├── data/
│
├── Dockerfile
├── Dockerfile.streamlit
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── LICENSE
```

---

# Engineering Highlights

### Modular architecture

The backend separates:

```text
API
 ↓
Services
 ↓
Retrieval / Generation
 ↓
Agent / Tools
 ↓
Infrastructure
```

This keeps the agent, retrieval system, vector store and API boundaries independent.

### Shared tool execution

The LangGraph agent and MCP server consume the same underlying tools.

```text
               ┌── LangGraph Agent
Shared Tools ──┤
               └── MCP Server
```

This avoids maintaining duplicate tool implementations.

### Retrieval quality

The retrieval layer combines:

```text
Vector Similarity
       ↓
Candidate Retrieval
       ↓
Cross Encoder
       ↓
Relevant Context
```

### Local-first AI

The primary LLM and embedding runtime is Ollama, allowing the system to operate without requiring a hosted inference provider for its core workflow.

---

# CI/CD

The repository includes GitHub Actions automation for engineering workflows and Docker image publishing.

Container images can be published through **GitHub Container Registry (GHCR)**.

```text
Git Push
   ↓
GitHub Actions
   ↓
Build
   ↓
Test
   ↓
Docker Image
   ↓
GHCR
```

---

# Author

## Hardik Kaurani

**Software Developer | AI & Backend Engineering | RAG | RL & Open Source**

GitHub:
https://github.com/hardikkaurani

Repository:
https://github.com/hardikkaurani/DocAgent

---

# License

MIT License.

See [`LICENSE`](LICENSE) for the complete license text.

---

<p align="center">
  <strong>DocAgent</strong>
  <br />
  Built and maintained by <a href="https://github.com/hardikkaurani">Hardik Kaurani</a>
</p>
