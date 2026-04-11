import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from app.core.config import Settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, settings: Settings):
        self.settings = settings
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded.")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of strings.
        Returns float32 numpy array of shape (N, EMBEDDING_DIMENSION).
        """
        if not texts:
            return np.empty((0, self.settings.EMBEDDING_DIMENSION), dtype=np.float32)
        embeddings = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.
        Returns float32 numpy array of shape (1, EMBEDDING_DIMENSION).
        """
        embedding = self._model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding.astype(np.float32)
