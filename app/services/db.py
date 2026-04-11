import logging
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from app.core.config import Settings
from app.models.database import Base, Document, Chunk

logger = logging.getLogger(__name__)


class DatabaseService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine = create_engine(
            settings.DATABASE_URL,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            echo=settings.APP_ENV == "development",
        )
        self._SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        self._create_tables()

    def _create_tables(self) -> None:
        logger.info("Ensuring database tables exist…")
        Base.metadata.create_all(bind=self.engine)
        logger.info("Database tables ready.")

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        db: Session = self._SessionLocal()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    # ── Documents ─────────────────────────────────────────────────────────────

    def create_document(self, file_name: str, file_url: str) -> Document:
        with self.session() as db:
            doc = Document(file_name=file_name, file_url=file_url)
            db.add(doc)
            db.flush()
            db.refresh(doc)
            return Document(
                id=doc.id,
                file_name=doc.file_name,
                file_url=doc.file_url,
                created_at=doc.created_at,
            )

    def get_all_documents(self) -> list[Document]:
        with self.session() as db:
            return db.query(Document).order_by(Document.created_at.desc()).all()

    def get_document_by_id(self, doc_id: int) -> Document | None:
        with self.session() as db:
            return db.query(Document).filter(Document.id == doc_id).first()

    # ── Chunks ────────────────────────────────────────────────────────────────

    def create_chunks(
        self, document_id: int, chunks: list[str], faiss_indices: list[int]
    ) -> list[Chunk]:
        created: list[Chunk] = []
        with self.session() as db:
            for i, (text, faiss_idx) in enumerate(zip(chunks, faiss_indices)):
                chunk = Chunk(
                    document_id=document_id,
                    chunk_text=text,
                    chunk_index=i,
                    faiss_index=faiss_idx,
                )
                db.add(chunk)
                created.append(chunk)
            db.flush()
            for c in created:
                db.refresh(c)
            return [
                Chunk(
                    id=c.id,
                    document_id=c.document_id,
                    chunk_text=c.chunk_text,
                    chunk_index=c.chunk_index,
                    faiss_index=c.faiss_index,
                )
                for c in created
            ]

    def get_chunk_count_for_document(self, document_id: int) -> int:
        with self.session() as db:
            return db.query(Chunk).filter(Chunk.document_id == document_id).count()

    def delete_document(self, document_id: int) -> bool:
        """Delete a document and all its chunks. Returns True if deletion was successful."""
        with self.session() as db:
            doc = db.query(Document).filter(Document.id == document_id).first()
            if not doc:
                return False
            db.delete(doc)
            return True

    def get_chunks_by_document_id(self, document_id: int) -> list[Chunk]:
        """Get all chunks for a document (used for getting FAISS indices on deletion)."""
        with self.session() as db:
            chunks = db.query(Chunk).filter(Chunk.document_id == document_id).all()
            return [
                Chunk(
                    id=c.id,
                    document_id=c.document_id,
                    chunk_text=c.chunk_text,
                    chunk_index=c.chunk_index,
                    faiss_index=c.faiss_index,
                )
                for c in chunks
            ]
