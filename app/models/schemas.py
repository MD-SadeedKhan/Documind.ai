from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional


# ── Upload ────────────────────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    id: int
    file_name: str
    file_url: str
    chunk_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class UploadResponse(BaseModel):
    success: bool
    message: str
    documents: list[DocumentResponse]


# ── Query ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="The user question")
    top_k: Optional[int] = Field(default=5, ge=1, le=20)
    document_id: Optional[int] = Field(default=None, description="Optional: filter results to specific document")


class SourceChunk(BaseModel):
    document_name: str
    chunk_index: int
    chunk_text: str
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunk]
    model_used: str


# ── Documents list ────────────────────────────────────────────────────────────

class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, str]
