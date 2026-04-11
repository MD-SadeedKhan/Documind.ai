import logging
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from app.core.config import Settings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """
    Wraps a FAISS IndexFlatIP (inner product on normalized vectors = cosine similarity).
    Persists the index and a metadata list to disk.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.index_path = Path(settings.FAISS_INDEX_PATH)
        self.metadata_path = Path(settings.FAISS_METADATA_PATH)
        self.dimension = settings.EMBEDDING_DIMENSION

        # Each entry: {"chunk_id": int, "document_id": int, "document_name": str, "chunk_index": int, "chunk_text": str}
        self.metadata: list[dict] = []
        self.index: faiss.Index = self._load_or_create()

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_or_create(self) -> faiss.Index:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        if self.index_path.exists() and self.metadata_path.exists():
            logger.info("Loading existing FAISS index from disk.")
            index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, "rb") as f:
                self.metadata = pickle.load(f)

            if index.ntotal != len(self.metadata):
                logger.warning(
                    "FAISS index/metadata mismatch detected: "
                    f"index.ntotal={index.ntotal}, metadata.len={len(self.metadata)}. "
                    "Resetting vector store to empty. Please re-upload documents."
                )
                self.metadata = []
                index = faiss.IndexFlatIP(self.dimension)
                self.index = index
                self._save()
                return index

            logger.info(f"FAISS index loaded — {index.ntotal} vectors.")
            return index

        logger.info("Creating new FAISS index.")
        return faiss.IndexFlatIP(self.dimension)

    def _save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    # ── Public API ────────────────────────────────────────────────────────────

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        chunk_metas: list[dict],
    ) -> list[int]:
        """
        Add embeddings + metadata to the index.
        Returns the list of FAISS indices assigned to each vector.
        """
        if embeddings.shape[0] == 0:
            return []

        start_idx = self.index.ntotal
        self.index.add(embeddings)
        self.metadata.extend(chunk_metas)
        self._save()

        return list(range(start_idx, self.index.ntotal))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        document_id: Optional[int] = None,
    ) -> list[dict]:
        """
        Search for similar vectors.
        Returns list of metadata dicts enriched with a 'score' field.
        If document_id is provided, only returns results from that document.
        """
        if self.index.ntotal == 0:
            return []

        k = min(top_k * 2, self.index.ntotal)  # Get more results to filter
        scores, indices = self.index.search(query_embedding, k)

        results: list[dict] = []
        seen_keys: set[tuple] = set()
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            # Check if index is valid and not deleted
            if idx >= len(self.metadata):
                continue
            meta = self.metadata[idx].copy()
            # Skip deleted entries
            if meta.get("_deleted"):
                continue
            # Filter by document_id if specified
            if document_id is not None and meta.get("document_id") != document_id:
                continue
            # Deduplicate identical document/chunk combinations
            key = (meta.get("document_id"), meta.get("chunk_index"), meta.get("chunk_text"))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            meta["score"] = float(score)
            results.append(meta)
            if len(results) >= top_k:
                break

        return results

    def delete_document(self, document_id: int) -> int:
        """
        Remove metadata for a specific document.
        Note: Keep FAISS index as-is (can't remove specific vectors from FAISS).
        Search() handles bounds checking to skip deleted entries.
        Returns the number of vectors marked as deleted.
        """
        indices_to_remove = [
            i for i, meta in enumerate(self.metadata)
            if meta.get("document_id") == document_id
        ]

        if not indices_to_remove:
            return 0

        # Mark items as deleted (keeps list indices in sync with FAISS)
        for i in indices_to_remove:
            self.metadata[i] = {"document_id": None, "_deleted": True}

        self._save()
        logger.info(f"Deleted {len(indices_to_remove)} vectors for document_id={document_id}")
        return len(indices_to_remove)

    def total_vectors(self) -> int:
        """Return count of non-deleted vectors only."""
        return sum(1 for meta in self.metadata if not meta.get("_deleted"))
