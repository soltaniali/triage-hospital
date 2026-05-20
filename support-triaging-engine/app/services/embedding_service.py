"""Embedding Service — generates vector embeddings via OpenAI-compatible API.

Uses Metis AI (or any OpenAI-compatible embeddings endpoint).
E.g. text-embedding-3-large via https://api.metisai.ir/openai/v1

No local GPU or sentence-transformers needed — fast, cheap, always available.
"""

from __future__ import annotations

from typing import List

import httpx

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class EmbeddingService:
    """Generates embeddings from text using a remote OpenAI-compatible embeddings API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
    ):
        self._base_url = (base_url or settings.EMBEDDING_BASE_URL).rstrip("/")
        self._api_key = api_key or settings.EMBEDDING_API_KEY
        self._model = model or settings.EMBEDDING_MODEL
        self._timeout = timeout or settings.EMBEDDING_TIMEOUT_SECONDS

    async def embed(self, text: str) -> List[float]:
        """Generate embedding vector for input text via remote API."""
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed empty text")
        if not self._api_key:
            raise EmbeddingError("EMBEDDING_API_KEY is required; set it in the environment")

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/embeddings",
                    json={
                        "model": self._model,
                        "input": text.strip(),
                    },
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                )

                if response.status_code != 200:
                    raise EmbeddingError(
                        f"Embedding API returned status {response.status_code}: "
                        f"{response.text[:500]}"
                    )

                data = response.json()
                embedding = data["data"][0]["embedding"]
                logger.debug(
                    "Embedding generated: model=%s dims=%d chars=%d",
                    self._model,
                    len(embedding),
                    len(text),
                )
                return embedding

        except EmbeddingError:
            raise
        except httpx.TimeoutException:
            raise EmbeddingError(f"Embedding API timed out after {self._timeout}s")
        except httpx.RequestError as e:
            raise EmbeddingError(f"Embedding API connection failed: {e}")
        except Exception as e:
            raise EmbeddingError(f"Embedding generation failed: {e}")

    @staticmethod
    def hash_text(text: str) -> str:
        """Return a deterministic SHA-256 hash of the normalized input text.
        Used as the L1 cache key for exact-match lookups.
        """
        import hashlib
        return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts via remote API."""
        if not texts:
            return []
        if not self._api_key:
            raise EmbeddingError("EMBEDDING_API_KEY is required; set it in the environment")

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/embeddings",
                    json={
                        "model": self._model,
                        "input": [t.strip() for t in texts],
                    },
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                )

                if response.status_code != 200:
                    raise EmbeddingError(
                        f"Embedding API returned status {response.status_code}: "
                        f"{response.text[:500]}"
                    )

                data = response.json()
                embeddings = [item["embedding"] for item in data["data"]]
                logger.debug(
                    "Batch embeddings: count=%d model=%s", len(embeddings), self._model
                )
                return embeddings

        except EmbeddingError:
            raise
        except httpx.TimeoutException:
            raise EmbeddingError(f"Embedding API timed out after {self._timeout}s")
        except httpx.RequestError as e:
            raise EmbeddingError(f"Embedding API connection failed: {e}")
        except Exception as e:
            raise EmbeddingError(f"Batch embedding generation failed: {e}")
