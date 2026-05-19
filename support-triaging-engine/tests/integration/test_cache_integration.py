"""Integration tests for the semantic cache (ChromaDB)."""

import pytest

from app.models.response_models import TicketAnalysis
from app.services.cache_service import SemanticCache
from app.services.embedding_service import EmbeddingService


@pytest.fixture
async def embedding_service():
    """Provide a real embedding service for integration tests."""
    return EmbeddingService()


@pytest.fixture
async def cache(embedding_service, tmp_path):
    """Provide a cache with temporary storage."""
    cache = SemanticCache(
        embedding_service=embedding_service,
        persist_dir=str(tmp_path / "chroma_test"),
        similarity_threshold=0.85,
    )
    yield cache
    # Cleanup
    await cache.clear()


class TestSemanticCacheIntegration:
    """Integration tests for the SemanticCache with real embeddings."""

    @pytest.mark.asyncio
    async def test_cache_miss_on_empty_collection(self, cache):
        result = await cache.get_cached_analysis("App crashes on save button")
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_store_and_retrieve(self, cache):
        analysis = TicketAnalysis(
            department="Technical and Bug",
            en_summary="App crashes on save.",
            urgency_level=4,
            detected_bugs=["NullPointerException"],
        )

        await cache.store_analysis("T1", "App crashes when clicking save button", analysis)

        # Identical query should hit
        result = await cache.get_cached_analysis("App crashes when clicking save button")
        assert result is not None
        cached_analysis, score = result
        assert cached_analysis.department == "Technical and Bug"
        assert score > 0.95  # Nearly identical

    @pytest.mark.asyncio
    async def test_cache_hit_for_similar_tickets(self, cache):
        analysis = TicketAnalysis(
            department="Technical and Bug",
            en_summary="Application throws null pointer on save.",
            urgency_level=4,
            detected_bugs=["NullPointerException"],
        )

        await cache.store_analysis("T2", "The app crashes with NullPointerException when clicking Save", analysis)

        # Similar but not identical query
        result = await cache.get_cached_analysis("Application crashes with NullPointerException when I click save button")
        assert result is not None
        _, score = result
        assert score > 0.85  # Should be above threshold

    @pytest.mark.asyncio
    async def test_cache_miss_for_dissimilar_tickets(self, cache):
        analysis = TicketAnalysis(
            department="Technical and Bug",
            en_summary="App crashes.",
            urgency_level=3,
        )

        await cache.store_analysis("T3", "The app crashes when saving", analysis)

        # Completely different query
        result = await cache.get_cached_analysis("I want to upgrade my subscription plan to enterprise level")
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_count(self, cache):
        assert await cache.count() == 0

        analysis = TicketAnalysis(department="Complaints", en_summary="Bad service.", urgency_level=2)

        await cache.store_analysis("C1", "Customer is unhappy", analysis)
        assert await cache.count() == 1

        await cache.store_analysis("C2", "Service is terrible", analysis)
        assert await cache.count() == 2

    @pytest.mark.asyncio
    async def test_cache_clear(self, cache):
        analysis = TicketAnalysis(department="Complaints", en_summary="Issue.", urgency_level=1)

        await cache.store_analysis("X1", "Some issue", analysis)
        assert await cache.count() == 1

        await cache.clear()
        assert await cache.count() == 0
