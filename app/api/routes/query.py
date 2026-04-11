import logging
from fastapi import APIRouter, HTTPException, Depends

from app.core.config import get_settings, Settings
from app.core.dependencies import (
    get_embedding_service,
    get_vector_store_service,
    get_llm_service,
)
from app.models.schemas import QueryRequest, QueryResponse, SourceChunk
from app.services.retrieval import RetrievalService
from app.services.embedding import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.services.llm import LLMService

router = APIRouter(prefix="/api", tags=["query"])
logger = logging.getLogger(__name__)


@router.post("/query", response_model=QueryResponse, summary="Ask a question")
async def query_documents(
    request: QueryRequest,
    settings: Settings = Depends(get_settings),
    embedding_svc: EmbeddingService = Depends(get_embedding_service),
    vector_store_svc: VectorStoreService = Depends(get_vector_store_service),
    llm_svc: LLMService = Depends(get_llm_service),
) -> QueryResponse:
    if vector_store_svc.total_vectors() == 0:
        raise HTTPException(
            status_code=404,
            detail="No documents have been uploaded yet. Please upload documents first.",
        )

    # 1. Retrieve relevant chunks
    retrieval_svc = RetrievalService(embedding_svc, vector_store_svc)
    top_k = request.top_k or settings.FAISS_TOP_K
    chunks = retrieval_svc.retrieve(
        request.question,
        top_k=top_k,
        document_id=request.document_id,  # Pass optional document filter
    )

    if not chunks:
        return QueryResponse(
            question=request.question,
            answer="Not found in the uploaded documents.",
            sources=[],
            model_used=settings.GROQ_MODEL,
        )

    # Deduplicate identical retrieved chunks before generating the answer.
    unique_keys = set()
    unique_chunks: list[dict] = []
    for chunk in chunks:
        key = (
            chunk.get("document_id"),
            chunk.get("chunk_index"),
            chunk.get("chunk_text"),
        )
        if key in unique_keys:
            continue
        unique_keys.add(key)
        unique_chunks.append(chunk)

    # 2. Generate answer with LLM
    answer = llm_svc.generate_answer(request.question, unique_chunks)

    # 3. Build source list from unique chunks
    sources = [
        SourceChunk(
            document_name=c.get("document_name", "Unknown"),
            chunk_index=c.get("chunk_index", 0),
            chunk_text=c.get("chunk_text", ""),
            score=round(c.get("score", 0.0), 4),
        )
        for c in unique_chunks
    ]

    logger.info(
        f"Query answered — '{request.question[:60]}…' | "
        f"{len(sources)} sources | model={settings.GROQ_MODEL}"
    )

    return QueryResponse(
        question=request.question,
        answer=answer,
        sources=sources,
        model_used=settings.GROQ_MODEL,
    )
