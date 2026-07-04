from __future__ import annotations

import logging
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Generates text embeddings using OpenAI's embedding API."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", batch_size: int = 100):
        """
        Args:
            api_key: OpenAI API key.
            model: Embedding model to use.
            batch_size: Number of texts to embed per API call.
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (each is a list of floats).
        """
        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            logger.info(f"Embedding batch {i // self.batch_size + 1}: {len(batch)} texts")

            batch_embeddings = self._embed_batch(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a single batch of texts."""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )

        # Extract embeddings in the same order as input
        embeddings = [item.embedding for item in response.data]
        return embeddings
