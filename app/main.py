import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.core.dependencies import (
    get_embedding_service,
    get_vector_store_service,
    get_storage_service,
    get_db_service,
    get_llm_service,
)
from app.api.routes import upload, query

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up all singleton services on startup."""
    settings = get_settings()
    logger.info(f"Starting RAG API — env={settings.APP_ENV}")

    # Pre-initialise services (loads model, FAISS index, DB tables, etc.)
    get_embedding_service()
    get_vector_store_service()
    get_db_service()

    try:
        get_storage_service()
    except Exception as e:
        logger.warning(f"MinIO not reachable at startup (will retry on request): {e}")

    logger.info("All services initialised. Ready to serve.")
    yield
    logger.info("RAG API shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
settings = get_settings()

app = FastAPI(
    title="DocuMind RAG API",
    description="Production-ready Retrieval-Augmented Generation document Q&A system.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.4f}s"
    return response


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(upload.router)
app.include_router(query.router)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["system"])
async def health_check():
    vs = get_vector_store_service()
    return {
        "status": "ok",
        "version": "1.0.0",
        "indexed_vectors": vs.total_vectors(),
        "services": {
            "embedding": "ok",
            "vector_store": "ok",
            "database": "ok",
        },
    }


# ── Serve frontend ────────────────────────────────────────────────────────────
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    @app.get("/", include_in_schema=False)
    async def serve_ui():
        return FileResponse(str(frontend_path / "index.html"))


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please try again."},
    )
