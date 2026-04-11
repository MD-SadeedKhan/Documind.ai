-- DocuMind RAG System — Database Schema
-- This runs automatically when PostgreSQL container first starts.
-- SQLAlchemy also creates these tables on startup via create_all(),
-- so this script is a safety net / reference.

CREATE TABLE IF NOT EXISTS documents (
    id          SERIAL PRIMARY KEY,
    file_name   VARCHAR(255) NOT NULL,
    file_url    VARCHAR(512) NOT NULL,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           SERIAL PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_text   TEXT    NOT NULL,
    chunk_index  INTEGER NOT NULL,
    faiss_index  INTEGER,
    CONSTRAINT uq_doc_chunk UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_faiss_index  ON chunks(faiss_index);
