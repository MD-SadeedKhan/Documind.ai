import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse

from app.core.config import get_settings, Settings
from app.core.dependencies import (
    get_embedding_service,
    get_vector_store_service,
    get_storage_service,
    get_db_service,
)
from app.models.schemas import UploadResponse, DocumentResponse
from app.services.parser import extract_text, SUPPORTED_EXTENSIONS
from app.services.chunker import chunk_text
from app.services.embedding import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.services.storage import StorageService
from app.services.db import DatabaseService

router = APIRouter(prefix="/api", tags=["upload"])
logger = logging.getLogger(__name__)

CONTENT_TYPE_MAP = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}


@router.post("/upload", response_model=UploadResponse, summary="Upload documents")
async def upload_documents(
    files: list[UploadFile] = File(...),
    settings: Settings = Depends(get_settings),
    embedding_svc: EmbeddingService = Depends(get_embedding_service),
    vector_store_svc: VectorStoreService = Depends(get_vector_store_service),
    storage_svc: StorageService = Depends(get_storage_service),
    db_svc: DatabaseService = Depends(get_db_service),
) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    processed_docs: list[DocumentResponse] = []
    errors: list[str] = []

    for upload_file in files:
        try:
            file_bytes = await upload_file.read()
            filename = upload_file.filename or "unnamed"
            ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

            if ext not in SUPPORTED_EXTENSIONS:
                errors.append(f"{filename}: unsupported file type '{ext}'.")
                continue

            if len(file_bytes) == 0:
                errors.append(f"{filename}: file is empty.")
                continue

            # 1. Upload raw file to MinIO
            content_type = CONTENT_TYPE_MAP.get(ext, "application/octet-stream")
            file_url = storage_svc.upload_file(file_bytes, filename, content_type)

            # 2. Save document record to Postgres
            doc = db_svc.create_document(file_name=filename, file_url=file_url)

            # 3. Parse text
            text = extract_text(file_bytes, filename)

            # 4. Chunk text
            chunks = chunk_text(text, settings)
            if not chunks:
                errors.append(f"{filename}: could not extract any text chunks.")
                continue

            # 5. Embed chunks
            embeddings = embedding_svc.embed_texts(chunks)

            # 6. Build metadata entries for FAISS
            chunk_metas = [
                {
                    "chunk_id": None,       # filled after DB insert
                    "document_id": doc.id,
                    "document_name": filename,
                    "chunk_index": i,
                    "chunk_text": chunk,
                }
                for i, chunk in enumerate(chunks)
            ]

            # 7. Add to FAISS, get indices back
            faiss_indices = vector_store_svc.add_embeddings(embeddings, chunk_metas)

            # 8. Persist chunks in Postgres with their FAISS indices
            db_svc.create_chunks(
                document_id=doc.id,
                chunks=chunks,
                faiss_indices=faiss_indices,
            )

            chunk_count = len(chunks)
            logger.info(f"Processed '{filename}': {chunk_count} chunks stored.")

            processed_docs.append(
                DocumentResponse(
                    id=doc.id,
                    file_name=doc.file_name,
                    file_url=doc.file_url,
                    chunk_count=chunk_count,
                    created_at=doc.created_at,
                )
            )

        except Exception as exc:
            logger.exception(f"Failed to process '{upload_file.filename}': {exc}")
            errors.append(f"{upload_file.filename}: {str(exc)}")

    if not processed_docs and errors:
        raise HTTPException(status_code=422, detail="; ".join(errors))

    message = f"Successfully processed {len(processed_docs)} file(s)."
    if errors:
        message += f" Skipped {len(errors)} file(s): {'; '.join(errors)}"

    return UploadResponse(
        success=True,
        message=message,
        documents=processed_docs,
    )


@router.get("/documents", summary="List all uploaded documents")
async def list_documents(
    db_svc: DatabaseService = Depends(get_db_service),
    vector_store_svc: VectorStoreService = Depends(get_vector_store_service),
):
    docs = db_svc.get_all_documents()
    result = []
    for doc in docs:
        count = db_svc.get_chunk_count_for_document(doc.id)
        result.append({
            "id": doc.id,
            "file_name": doc.file_name,
            "file_url": doc.file_url,
            "chunk_count": count,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
        })
    return {
        "documents": result,
        "total": len(result),
        "indexed_vectors": vector_store_svc.total_vectors(),
    }


@router.delete("/documents/{doc_id}", summary="Delete a document")
async def delete_document(
    doc_id: int,
    db_svc: DatabaseService = Depends(get_db_service),
    vector_store_svc: VectorStoreService = Depends(get_vector_store_service),
):
    """Delete a document from both database and vector store."""
    # Check if document exists
    doc = db_svc.get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")

    # Remove from vector store
    vectors_removed = vector_store_svc.delete_document(doc_id)

    # Delete from database
    success = db_svc.delete_document(doc_id)

    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete document from database.")

    logger.info(f"Deleted document {doc_id} ({doc.file_name}): {vectors_removed} vectors removed.")

    return {
        "success": True,
        "message": f"Document '{doc.file_name}' deleted successfully.",
        "document_id": doc_id,
        "vectors_removed": vectors_removed,
    }
