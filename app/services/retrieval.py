import logging
import re
from app.services.embedding import EmbeddingService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class RetrievalService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store_service: VectorStoreService,
    ):
        self.embedder = embedding_service
        self.vector_store = vector_store_service

    def retrieve(self, question: str, top_k: int = 5, document_id: int | None = None) -> list[dict]:
        """
        Convert question to embedding, search FAISS, return top_k chunks.
        If document_id is provided, only search within that document.
        For broad multi-document summary questions, ensure coverage from each document.
        """
        if self.vector_store.total_vectors() == 0:
            logger.warning("Vector store is empty — no documents uploaded yet.")
            return []

        query_embedding = self.embedder.embed_query(question)

        if document_id is not None:
            results = self.vector_store.search(query_embedding, top_k=top_k, document_id=document_id)
        elif self._needs_document_coverage(question):
            results = self.vector_store.search(query_embedding, top_k=top_k * 4)
            results = self._ensure_document_coverage(results, top_k)
        else:
            results = self.vector_store.search(query_embedding, top_k=top_k)

        logger.info(
            f"Retrieved {len(results)} chunks for question: '{question[:60]}…'" +
            (f" (filtered to document {document_id})" if document_id else "")
        )
        return results

    def _needs_document_coverage(self, question: str) -> bool:
        question = question or ""
        return bool(re.search(r"\b(each|every|all|per)\b.*\b(document|source|file|doc)\b", question, re.IGNORECASE))

    def _ensure_document_coverage(self, results: list[dict], top_k: int) -> list[dict]:
        if not results:
            return []

        unique_docs: dict[int, dict] = {}
        ordered: list[dict] = []
        for result in results:
            doc_id = result.get("document_id")
            if doc_id is None:
                continue
            if doc_id not in unique_docs:
                unique_docs[doc_id] = result
                ordered.append(result)
            if len(ordered) >= top_k:
                break

        if len(ordered) >= top_k:
            return ordered[:top_k]

        added_ids = set(item.get("document_id") for item in ordered)
        for result in results:
            if len(ordered) >= top_k:
                break
            if result.get("document_id") in added_ids and result not in ordered:
                continue
            ordered.append(result)

        return ordered[:top_k]
