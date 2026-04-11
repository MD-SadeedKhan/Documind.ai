from functools import lru_cache
from app.core.config import get_settings
from app.services.embedding import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.services.storage import StorageService
from app.services.db import DatabaseService
from app.services.llm import LLMService


@lru_cache()
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService(get_settings())


@lru_cache()
def get_vector_store_service() -> VectorStoreService:
    return VectorStoreService(get_settings())


@lru_cache()
def get_storage_service() -> StorageService:
    return StorageService(get_settings())


@lru_cache()
def get_db_service() -> DatabaseService:
    return DatabaseService(get_settings())


@lru_cache()
def get_llm_service() -> LLMService:
    return LLMService(get_settings())
