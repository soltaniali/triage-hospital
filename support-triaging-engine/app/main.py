"""Support Triaging Engine — FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging, get_logger

settings = get_settings()
setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    logger.info("Starting Support Triaging Engine...")
    logger.info("LLM Provider: %s | Model: %s", settings.LLM_PROVIDER, settings.LLM_MODEL)
    logger.info("Embedding Model: %s | Cache Threshold: %.2f", settings.EMBEDDING_MODEL, settings.CACHE_SIMILARITY_THRESHOLD)
    yield
    logger.info("Shutting down Support Triaging Engine.")


app = FastAPI(
    title="Support Triaging Engine",
    description="Production-grade microservice for automated support ticket triage with semantic caching",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(router, prefix="/api/v1", tags=["triage"])


@app.get("/")
async def root():
    return {
        "service": "Support Triaging Engine",
        "version": "1.0.0",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
        log_level=settings.LOG_LEVEL.lower(),
    )
