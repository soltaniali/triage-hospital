"""FastAPI dependency injection — wires up all services.

Services are created as module-level singletons and injected via FastAPI's Depends.
The triage pipeline is now orchestrated by a compiled LangGraph StateGraph.
"""

from functools import lru_cache

from fastapi import Request

from app.services.cache_service import SemanticCache
from app.services.context_optimizer import ContextOptimizer
from app.services.embedding_service import EmbeddingService
from app.services.triage_service import TriageService

# Module-level singletons (lazy-loaded)
_embedding_service: EmbeddingService | None = None
_cache: SemanticCache | None = None
_triage_service: TriageService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def get_cache() -> SemanticCache:
    global _cache
    if _cache is None:
        _cache = SemanticCache(embedding_service=get_embedding_service())
    return _cache


def get_triage_service() -> TriageService:
    global _triage_service
    if _triage_service is None:
        _triage_service = TriageService(
            context_optimizer=ContextOptimizer(),
            cache=get_cache(),
        )
    return _triage_service
