from __future__ import annotations

import numpy as np
from openai import OpenAI

from src.config import settings


class OpenAIEmbeddingClient:
    def __init__(self, api_key: str | None, model_name: str | None) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing. Set it in your environment before creating embeddings.")

        self.model_name = model_name or "text-embedding-3-small"
        self.client = OpenAI(api_key=api_key)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=texts,
                encoding_format="float",
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to generate embeddings from OpenAI: {exc}") from exc

        vectors = np.array(
            [item.embedding for item in response.data],
            dtype=np.float32,
        )
        return _normalize_vectors(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        return self.embed_texts([query])[0]


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def _get_client() -> OpenAIEmbeddingClient:
    return OpenAIEmbeddingClient(
        api_key=settings.openai_api_key,
        model_name=settings.embedding_model,
    )


def embed_texts(texts: list[str]) -> np.ndarray:
    return _get_client().embed_texts(texts)


def embed_query(query: str) -> np.ndarray:
    return _get_client().embed_query(query)
