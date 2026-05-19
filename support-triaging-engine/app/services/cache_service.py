"""Hierarchical Semantic Cache — two-level caching for embedding clusters.

Architecture:
  L1: Exact input hash match (fast in-memory OrderedDict / LRU)
  L2: Semantic similarity search within a single embedding cluster (ChromaDB)

Cache key format: "cluster_id:embedding_hash"
Each entry stores: { embedding_vector, metadata, timestamp }

L1 provides sub-millisecond hits for identical inputs.
L2 provides ~10ms hits via cosine similarity within the same cluster.
Entries outside the cluster are never compared — this bounds search cost.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings
from app.core.exceptions import CacheError, VectorStoreError
from app.core.logging import get_logger
from app.services.embedding_service import EmbeddingService

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class CacheStats:
    """Statistics for the hierarchical cache."""
    l1_hits: int = 0
    l1_misses: int = 0
    l2_hits: int = 0
    l2_misses: int = 0
    total_entries: int = 0
    last_updated: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class CacheEntry:
    """A single cache entry."""
    embedding_vector: List[float]
    metadata: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class HierarchicalCache:
    """Two-level hierarchical cache for embedding clusters.

    Thread-safe. Uses a read-write lock for L1 updates.
    """

    L1_KEY_PREFIX = "h1"
    DEFAULT_CLUSTER = "default"

    def __init__(
        self,
        embedding_service: EmbeddingService,
        persist_dir: str | None = None,
        l1_size: int | None = None,
        l2_max_per_cluster: int | None = None,
        similarity_threshold: float | None = None,
    ):
        self._embedding_service = embedding_service
        self._persist_dir = persist_dir or settings.CACHE_PERSIST_DIR
        self._l1_max_size = l1_size or settings.L1_CACHE_SIZE
        self._l2_max_per_cluster = l2_max_per_cluster or settings.L2_MAX_ENTRIES_PER_CLUSTER
        self._threshold = similarity_threshold or settings.CACHE_SIMILARITY_THRESHOLD

        # L1: Thread-safe in-memory LRU
        self._l1_lock = threading.RLock()
        self._l1_cache: OrderedDict[str, CacheEntry] = OrderedDict()

        # L2: ChromaDB-backed, lazily initialized collections per cluster
        self._l2_lock = threading.RLock()
        self._l2_client: chromadb.PersistentClient | None = None
        self._l2_collections: Dict[str, chromadb.Collection] = {}

        # Stats
        self._stats = CacheStats()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get_from_cache(
        self,
        cluster_id: str,
        embedding_vector: Optional[List[float]] = None,
        text_hint: Optional[str] = None,
    ) -> Optional[Tuple[Dict[str, Any], float]]:
        """Check both L1 and L2 cache levels.

        Args:
            cluster_id: The embedding cluster identifier.
            embedding_vector: Pre-computed embedding (if available).
            text_hint: Raw text (will compute hash for L1 lookup).

        Returns:
            (metadata_dict, similarity_score) or None if miss.
        """
        # --- L1: Exact hash match ---
        if text_hint is not None:
            text_hash = self._embedding_service.hash_text(text_hint)
            l1_key = f"{cluster_id}:{text_hash}"
            with self._l1_lock:
                if l1_key in self._l1_cache:
                    entry = self._l1_cache[l1_key]
                    self._l1_cache.move_to_end(l1_key)
                    self._stats.l1_hits += 1
                    logger.debug("L1 cache HIT: key=%s", l1_key)
                    return (entry.metadata, 1.0)

            self._stats.l1_misses += 1

        # --- L2: Semantic similarity within cluster ---
        if embedding_vector is None and text_hint is not None:
            embedding_vector = await self._embedding_service.embed(text_hint)
        if embedding_vector is None:
            self._stats.l2_misses += 1
            return None

        result = await self._l2_search(cluster_id, embedding_vector)
        if result is not None:
            self._stats.l2_hits += 1
            if text_hint is not None:
                text_hash = self._embedding_service.hash_text(text_hint)
                self._add_to_l1(cluster_id, text_hash, embedding_vector, result[0])
            return result

        self._stats.l2_misses += 1
        return None

    async def add_to_cache(
        self,
        cluster_id: str,
        embedding_vector: List[float],
        metadata: Dict[str, Any],
        text: str = "",
    ) -> None:
        """Store entry in both L1 and L2 cache levels."""
        text_hash = self._embedding_service.hash_text(text) if text else ""
        self._add_to_l1(cluster_id, text_hash, embedding_vector, metadata)
        await self._l2_store(cluster_id, text_hash, embedding_vector, metadata)
        with self._l2_lock:
            self._stats.total_entries += 1

    def cache_stats(self) -> CacheStats:
        """Return current cache statistics."""
        with self._l1_lock:
            return CacheStats(
                l1_hits=self._stats.l1_hits,
                l1_misses=self._stats.l1_misses,
                l2_hits=self._stats.l2_hits,
                l2_misses=self._stats.l2_misses,
                total_entries=self._stats.total_entries,
            )

    # ------------------------------------------------------------------
    # L1: In-memory LRU
    # ------------------------------------------------------------------

    def _add_to_l1(
        self,
        cluster_id: str,
        text_hash: str,
        embedding_vector: List[float],
        metadata: Dict[str, Any],
    ) -> None:
        """Add entry to L1 LRU cache. Evicts oldest if at capacity."""
        key = f"{cluster_id}:{text_hash}"
        entry = CacheEntry(embedding_vector=embedding_vector, metadata=metadata)
        with self._l1_lock:
            if key in self._l1_cache:
                self._l1_cache.move_to_end(key)
            self._l1_cache[key] = entry
            while len(self._l1_cache) > self._l1_max_size:
                oldest_key, _ = self._l1_cache.popitem(last=False)
                logger.debug("L1 evicted: key=%s", oldest_key)

    # ------------------------------------------------------------------
    # L2: ChromaDB per-cluster collections
    # ------------------------------------------------------------------

    def _ensure_l2_initialized(self, cluster_id: str) -> chromadb.Collection:
        """Lazy-initialize ChromaDB and return the cluster-specific collection."""
        with self._l2_lock:
            if cluster_id in self._l2_collections:
                return self._l2_collections[cluster_id]
            if self._l2_client is None:
                self._l2_client = chromadb.PersistentClient(
                    path=self._persist_dir,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            collection_name = f"cluster_{cluster_id}"
            collection = self._l2_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._l2_collections[cluster_id] = collection
            logger.info("L2 collection initialized: cluster=%s count=%d", cluster_id, collection.count())
            return collection

    async def _l2_search(
        self, cluster_id: str, embedding_vector: List[float]
    ) -> Optional[Tuple[Dict[str, Any], float]]:
        """Search L2 vector store within the given cluster."""
        try:
            collection = self._ensure_l2_initialized(cluster_id)
            if collection.count() == 0:
                return None
            results = collection.query(
                query_embeddings=[embedding_vector],
                n_results=1,
                include=["distances", "metadatas"],
            )
            if not results or not results["ids"] or not results["ids"][0]:
                return None
            distance = results["distances"][0][0]
            similarity = 1.0 - distance
            if similarity < self._threshold:
                logger.debug("L2 miss: cluster=%s similarity=%.4f < threshold=%.4f", cluster_id, similarity, self._threshold)
                return None
            metadata = results["metadatas"][0][0]
            stored = json.loads(metadata.get("payload", "{}"))
            logger.info("L2 HIT: cluster=%s similarity=%.4f", cluster_id, similarity)
            return (stored, similarity)
        except VectorStoreError:
            raise
        except Exception as e:
            raise CacheError(f"L2 search failed for cluster {cluster_id}: {e}")

    async def _l2_store(
        self, cluster_id: str, text_hash: str, embedding_vector: List[float], metadata: Dict[str, Any]
    ) -> None:
        """Store entry in the cluster-specific L2 ChromaDB collection."""
        try:
            collection = self._ensure_l2_initialized(cluster_id)
            payload = json.dumps(metadata)
            collection.add(
                ids=[text_hash],
                embeddings=[embedding_vector],
                metadatas=[{"payload": payload, "timestamp": datetime.now(timezone.utc).isoformat(), "cluster_id": cluster_id}],
                documents=[text_hash],
            )
            current_count = collection.count()
            if current_count > self._l2_max_per_cluster:
                self._prune_l2_cluster(collection, current_count)
            logger.debug("L2 stored: cluster=%s hash=%s", cluster_id, text_hash)
        except VectorStoreError:
            raise
        except Exception as e:
            raise CacheError(f"L2 store failed for cluster {cluster_id}: {e}")

    def _prune_l2_cluster(self, collection: chromadb.Collection, current_count: int) -> None:
        """Remove oldest entries from an L2 cluster that exceeds capacity."""
        excess = current_count - self._l2_max_per_cluster
        if excess <= 0:
            return
        try:
            all_data = collection.get(include=["metadatas"])
            if not all_data or not all_data["ids"]:
                return
            entries = sorted(
                zip(all_data["ids"], all_data["metadatas"] or []),
                key=lambda x: (x[1] or {}).get("timestamp", ""),
            )
            ids_to_prune = [eid for eid, _ in entries[:excess]]
            if ids_to_prune:
                collection.delete(ids=ids_to_prune)
                logger.info("L2 pruned %d entries from cluster (max=%d)", len(ids_to_prune), self._l2_max_per_cluster)
        except Exception as e:
            logger.warning("L2 pruning failed (non-fatal): %s", e)

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------

    async def clear_cluster(self, cluster_id: str) -> None:
        """Delete all entries for a given cluster."""
        with self._l2_lock:
            if cluster_id in self._l2_collections:
                collection = self._l2_collections[cluster_id]
                ids = collection.get()["ids"]
                if ids:
                    collection.delete(ids=ids)
                logger.info("Cleared L2 cluster: %s", cluster_id)
        with self._l1_lock:
            prefix = f"{cluster_id}:"
            keys_to_remove = [k for k in self._l1_cache if k.startswith(prefix)]
            for k in keys_to_remove:
                del self._l1_cache[k]

    async def clear_all(self) -> None:
        """Delete all cache entries across all levels."""
        with self._l1_lock:
            self._l1_cache.clear()
        with self._l2_lock:
            for collection in self._l2_collections.values():
                ids = collection.get()["ids"]
                if ids:
                    collection.delete(ids=ids)
            self._l2_collections.clear()
        self._stats = CacheStats()
        logger.info("Hierarchical cache fully cleared")


# ------------------------------------------------------------------
# Backward-compatible SemanticCache adapter
# ------------------------------------------------------------------

class SemanticCache:
    """Backward-compatible wrapper delegating to HierarchicalCache.

    Maintains the original get_cached_analysis / store_analysis interface
    while using the new two-level hierarchical cache internally.
    """

    COLLECTION_NAME = "ticket_cache"
    DEFAULT_CLUSTER = "default"

    def __init__(
        self,
        embedding_service: EmbeddingService,
        persist_dir: str | None = None,
        similarity_threshold: float | None = None,
    ):
        self._hierarchical = HierarchicalCache(
            embedding_service=embedding_service,
            persist_dir=persist_dir,
            similarity_threshold=similarity_threshold,
        )
        self._embedding_service = embedding_service
        self._threshold = similarity_threshold or settings.CACHE_SIMILARITY_THRESHOLD

    @property
    def threshold(self) -> float:
        return self._threshold

    async def get_cached_analysis(self, ticket_text: str, cluster_id: str = "") -> Optional[Tuple[Any, float]]:
        """Check hierarchical cache for similar ticket."""
        from app.models.response_models import TicketAnalysis
        cluster = cluster_id or self.DEFAULT_CLUSTER
        embedding = await self._embedding_service.embed(ticket_text)
        result = await self._hierarchical.get_from_cache(
            cluster_id=cluster, embedding_vector=embedding, text_hint=ticket_text,
        )
        if result is None:
            return None
        metadata, similarity = result
        analysis_json = metadata.get("analysis")
        if not analysis_json:
            return None
        analysis = TicketAnalysis(**json.loads(analysis_json))
        return (analysis, similarity)

    async def store_analysis(
        self, ticket_id: str, ticket_text: str, analysis: Any, cluster_id: str = "",
    ) -> None:
        """Store analysis in hierarchical cache."""
        cluster = cluster_id or self.DEFAULT_CLUSTER
        embedding = await self._embedding_service.embed(ticket_text)
        analysis_json = analysis.model_dump_json()
        metadata = {
            "ticket_id": ticket_id,
            "analysis": analysis_json,
            "department": getattr(analysis, "department", ""),
            "urgency_level": getattr(analysis, "urgency_level", 0),
        }
        await self._hierarchical.add_to_cache(
            cluster_id=cluster, embedding_vector=embedding, metadata=metadata, text=ticket_text,
        )

    def cache_stats(self) -> CacheStats:
        return self._hierarchical.cache_stats()

    async def clear(self) -> None:
        await self._hierarchical.clear_all()

    async def count(self) -> int:
        return self._hierarchical.cache_stats().total_entries
