from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    model_name: str | None
    embedding_model: str | None
    chunk_size: int | None
    chunk_overlap: int | None
    top_k: int | None


def get_settings() -> Settings:
    openai_api_key = os.getenv("OPENAI_API_KEY")

    model_name = os.getenv("MODEL_NAME")

    embedding_model = os.getenv("EMBEDDING_MODEL")

    chunk_size_raw = os.getenv("CHUNK_SIZE")
    chunk_size = int(chunk_size_raw) if chunk_size_raw else None

    chunk_overlap_raw = os.getenv("CHUNK_OVERLAP")
    chunk_overlap = int(chunk_overlap_raw) if chunk_overlap_raw else None

    top_k_raw = os.getenv("TOP_K")
    top_k = int(top_k_raw) if top_k_raw else None

    return Settings(
        openai_api_key=openai_api_key,
        model_name=model_name,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
    )


settings = get_settings()
