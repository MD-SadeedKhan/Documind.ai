# DocuMind — AI Document Intelligence

A production-ready **Retrieval-Augmented Generation (RAG)** system that lets you upload documents and ask questions answered strictly from their content. Built with FastAPI, Groq LLM, FAISS, PostgreSQL, MinIO, and a polished single-file UI.

---

## ✨ Features

- 📄 Upload PDF, DOCX, and TXT documents
- 🧠 Semantic search via FAISS + sentence-transformers embeddings
- 💬 Chat-style UI with source attribution
- ⚡ Lightning-fast answers via Groq's llama-3.3-70b-versatile
- 🗄️ File storage on MinIO (S3-compatible)
- 🐘 Metadata & chunks persisted in PostgreSQL
- 🐳 One-command Docker deployment

---

## 🏗️ Architecture

```
User  ──▶  Frontend (index.html)
              │
              ▼
        FastAPI Backend
         ├── /api/upload   → parse → chunk → embed → FAISS + Postgres + MinIO
         └── /api/query    → embed query → FAISS search → Groq LLM → answer
```

---

## 📁 Project Structure

```
rag-system/
├── app/
│   ├── main.py                  # FastAPI app + lifespan + middleware
│   ├── core/
│   │   ├── config.py            # Pydantic settings from .env
│   │   └── dependencies.py      # Singleton service providers
│   ├── api/routes/
│   │   ├── upload.py            # POST /api/upload, GET /api/documents
│   │   └── query.py             # POST /api/query
│   ├── services/
│   │   ├── parser.py            # PDF / DOCX / TXT text extraction
│   │   ├── chunker.py           # RecursiveCharacterTextSplitter
│   │   ├── embedding.py         # sentence-transformers wrapper
│   │   ├── vector_store.py      # FAISS IndexFlatIP + persistence
│   │   ├── retrieval.py         # Ties embedder + FAISS together
│   │   ├── llm.py               # Groq API wrapper with strict prompt
│   │   ├── storage.py           # MinIO integration
│   │   └── db.py                # SQLAlchemy session + ORM queries
│   └── models/
│       ├── schemas.py           # Pydantic request / response models
│       └── database.py          # SQLAlchemy ORM models
├── frontend/
│   └── index.html               # Full SaaS-style UI (Tailwind + Vanilla JS)
├── data/faiss/                  # FAISS index persisted here
├── scripts/
│   └── init_db.sql              # DB schema (also auto-created by SQLAlchemy)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### Option A — Docker (recommended)

**1. Clone and configure**
```bash
git clone <repo-url>
cd rag-system
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

**2. Start all services**
```bash
docker compose up --build
```

**3. Open the UI**
```
http://localhost:8000
```

| Service        | URL                          |
|----------------|------------------------------|
| DocuMind UI    | http://localhost:8000        |
| API docs       | http://localhost:8000/docs   |
| MinIO console  | http://localhost:9001        |
| PostgreSQL     | localhost:5432               |

---

### Option B — Local Development

**1. Prerequisites**
- Python 3.12+
- PostgreSQL running locally
- MinIO running locally (or `docker compose up postgres minio`)

**2. Install dependencies**
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Configure environment**
```bash
cp .env.example .env
# Edit .env — at minimum set GROQ_API_KEY
```

**4. Start only infrastructure**
```bash
docker compose up postgres minio -d
```

**5. Run the API**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**6. Open the UI**
```
http://localhost:8000
```

---

## 🔑 Environment Variables

| Variable            | Required | Default                    | Description                           |
|---------------------|----------|----------------------------|---------------------------------------|
| `GROQ_API_KEY`      | ✅ Yes   | —                          | Get from https://console.groq.com     |
| `GROQ_MODEL`        | No       | llama-3.3-70b-versatile    | Groq model name                       |
| `GROQ_MAX_TOKENS`   | No       | 1024                       | Max tokens in LLM response            |
| `GROQ_TEMPERATURE`  | No       | 0.2                        | LLM temperature (lower = more precise)|
| `EMBEDDING_MODEL`   | No       | all-MiniLM-L6-v2           | sentence-transformers model           |
| `CHUNK_SIZE`        | No       | 500                        | Characters per chunk                  |
| `CHUNK_OVERLAP`     | No       | 50                         | Overlap between chunks                |
| `FAISS_TOP_K`       | No       | 5                          | Top-K chunks retrieved per query      |
| `POSTGRES_HOST`     | No       | localhost                  | Use `postgres` in Docker              |
| `POSTGRES_PORT`     | No       | 5432                       |                                       |
| `POSTGRES_DB`       | No       | ragdb                      |                                       |
| `POSTGRES_USER`     | No       | raguser                    |                                       |
| `POSTGRES_PASSWORD` | No       | ragpass                    |                                       |
| `MINIO_ENDPOINT`    | No       | localhost:9000             | Use `minio:9000` in Docker            |
| `MINIO_ACCESS_KEY`  | No       | minioadmin                 |                                       |
| `MINIO_SECRET_KEY`  | No       | minioadmin                 |                                       |
| `MINIO_BUCKET`      | No       | documents                  |                                       |

---

## 📡 API Reference

### `POST /api/upload`

Upload one or more documents for processing.

```bash
curl -X POST http://localhost:8000/api/upload \
  -F "files=@report.pdf" \
  -F "files=@notes.txt"
```

**Response**
```json
{
  "success": true,
  "message": "Successfully processed 2 file(s).",
  "documents": [
    {
      "id": 1,
      "file_name": "report.pdf",
      "file_url": "documents/report.pdf",
      "chunk_count": 42,
      "created_at": "2025-01-15T10:30:00Z"
    }
  ]
}
```

---

### `POST /api/query`

Ask a question answered from your documents.

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?", "top_k": 5}'
```

**Response**
```json
{
  "question": "What are the main findings?",
  "answer": "According to the document, the main findings are...",
  "sources": [
    {
      "document_name": "report.pdf",
      "chunk_index": 3,
      "chunk_text": "The study found that...",
      "score": 0.9241
    }
  ],
  "model_used": "llama-3.3-70b-versatile"
}
```

---

### `GET /api/documents`

List all uploaded documents.

```bash
curl http://localhost:8000/api/documents
```

---

### `GET /health`

System health check.

```bash
curl http://localhost:8000/health
```

---

## 🔒 LLM Grounding Rule

The system prompt enforces strict document-grounding:

> *"Answer ONLY from the provided context. If the answer is not found, respond with: 'Not found in the uploaded documents.'"*

The LLM will never hallucinate or use external knowledge.

---

## 🛠️ Tech Stack

| Layer         | Technology                              |
|---------------|-----------------------------------------|
| Backend       | FastAPI (async)                         |
| LLM           | Groq API — llama-3.3-70b-versatile      |
| Embeddings    | sentence-transformers / all-MiniLM-L6-v2|
| Vector DB     | FAISS IndexFlatIP (cosine similarity)   |
| Database      | PostgreSQL + SQLAlchemy ORM             |
| File Storage  | MinIO (S3-compatible)                   |
| Frontend      | Single HTML — Tailwind CSS + Vanilla JS |
| Deployment    | Docker + Docker Compose                 |

---

## 🧹 Resetting the System

To wipe all data and start fresh:

```bash
docker compose down -v          # removes volumes
rm -rf data/faiss/              # removes FAISS index
docker compose up --build
```
