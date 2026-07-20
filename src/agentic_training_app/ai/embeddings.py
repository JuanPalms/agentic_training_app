"""Bedrock embeddings wrapper, shared by R5 (ingestion, embedding recipes) and
R3 (embedding retrieval queries) so both sides use the exact same model/
dimension - a mismatch here would silently break retrieval quality."""

from __future__ import annotations

from typing import Protocol

from langchain_aws.embeddings import BedrockEmbeddings

from agentic_training_app.ai.settings import AISettings, get_settings


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def get_embedder(settings: AISettings | None = None) -> BedrockEmbeddings:
    settings = settings or get_settings()
    return BedrockEmbeddings(
        model_id=settings.bedrock_embedding_model_id,
        region_name=settings.aws_region,
    )
