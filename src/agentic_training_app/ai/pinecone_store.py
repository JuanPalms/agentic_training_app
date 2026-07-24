"""Pinecone recipe-corpus namespace access, shared by R5 (upsert at ingestion
time) and R3 (query at meal-plan-generation time). Per CLAUDE.md, Pinecone is
this project's one vector store / cloud dependency beyond Bedrock; the
"recipe corpus" namespace is the only one this MVP actually uses (the
"exercise library" namespace referenced in CLAUDE.md is intentionally unused -
R2 is agentic, not RAG, per SPEC.md's explicit clarification).
"""

from __future__ import annotations

from typing import Any, Protocol

from pinecone import Pinecone, ServerlessSpec

from agentic_training_app.ai.settings import AISettings, get_settings


class VectorIndex(Protocol):
    def upsert(self, vectors: list[dict], namespace: str) -> Any: ...

    def query(
        self,
        vector: list[float],
        top_k: int,
        namespace: str,
        include_metadata: bool,
        filter: dict | None = None,
    ) -> Any: ...


def get_pinecone_client(settings: AISettings | None = None) -> Pinecone:
    settings = settings or get_settings()
    if not settings.pinecone_api_key:
        raise RuntimeError(
            "AI_PINECONE_API_KEY is not set - required to talk to the recipe-corpus "
            "Pinecone index. Set it via environment variable or .env before calling "
            "R3 (generate_meal_plan) or R5 (ingest_cookbooks)."
        )
    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index(pc: Pinecone, settings: AISettings) -> None:
    """Idempotent: creates the recipe-corpus index only if it doesn't already
    exist. Safe to call on every ingestion run."""

    existing = {info["name"] for info in pc.list_indexes()}
    if settings.pinecone_index_name not in existing:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=settings.pinecone_embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )


def get_index(pc: Pinecone, settings: AISettings) -> VectorIndex:
    return pc.Index(settings.pinecone_index_name)


def upsert_recipe_vector(
    index: VectorIndex,
    namespace: str,
    vector_id: str,
    embedding: list[float],
    metadata: dict,
) -> None:
    """Upsert-by-id: re-running with the same `vector_id` overwrites rather
    than duplicates, which is exactly R5's idempotency requirement (upsert by
    a stable recipe-identity key, not always-insert)."""

    index.upsert(vectors=[{"id": vector_id, "values": embedding, "metadata": metadata}], namespace=namespace)


def upsert_vector(
    index: VectorIndex,
    namespace: str,
    vector_id: str,
    embedding: list[float],
    metadata: dict,
) -> None:
    """Namespace-agnostic upsert-by-id. Same semantics as
    `upsert_recipe_vector` (idempotent by `vector_id`) but with a generic name,
    used by the training-science ingestion pipeline (`ingest_training_science`)
    which upserts evidence passages, not recipes."""

    index.upsert(vectors=[{"id": vector_id, "values": embedding, "metadata": metadata}], namespace=namespace)


def _normalize_matches(response: Any) -> list[dict]:
    matches = getattr(response, "matches", None)
    if matches is None and isinstance(response, dict):
        matches = response.get("matches", [])
    result = []
    for m in matches or []:
        if isinstance(m, dict):
            result.append({"id": m.get("id"), "score": m.get("score"), "metadata": m.get("metadata") or {}})
        else:
            result.append(
                {"id": getattr(m, "id", None), "score": getattr(m, "score", None), "metadata": getattr(m, "metadata", None) or {}}
            )
    return result


def query_vectors(
    index: VectorIndex,
    namespace: str,
    query_embedding: list[float],
    top_k: int,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """Namespace-agnostic query with an optional raw Pinecone metadata filter
    (e.g. `{"dimension": {"$eq": "reps_rest"}}`), used by the evidence-card
    builder to pull training-science passages by topic. Returns the same
    normalized (id, score, metadata) dicts as `query_recipes`."""

    kwargs: dict = {
        "vector": query_embedding,
        "top_k": top_k,
        "namespace": namespace,
        "include_metadata": True,
    }
    if metadata_filter:
        kwargs["filter"] = metadata_filter
    return _normalize_matches(index.query(**kwargs))


def query_recipes(
    index: VectorIndex,
    namespace: str,
    query_embedding: list[float],
    top_k: int,
    cuisine_filter: str | None = None,
) -> list[dict]:
    """Returns raw Pinecone matches (id, score, metadata) - no reranking, no
    filtering beyond the optional cuisine metadata filter. Per the
    diagnostic-first convention, callers (R3) should log this pre-any-further-
    processing result so retrieval-vs-composition problems can be told apart."""

    kwargs: dict = {
        "vector": query_embedding,
        "top_k": top_k,
        "namespace": namespace,
        "include_metadata": True,
    }
    if cuisine_filter:
        kwargs["filter"] = {"cuisine": {"$eq": cuisine_filter}}
    response = index.query(**kwargs)
    matches = getattr(response, "matches", None)
    if matches is None and isinstance(response, dict):
        matches = response.get("matches", [])
    result = []
    for m in matches or []:
        if isinstance(m, dict):
            result.append({"id": m.get("id"), "score": m.get("score"), "metadata": m.get("metadata") or {}})
        else:
            result.append(
                {"id": getattr(m, "id", None), "score": getattr(m, "score", None), "metadata": getattr(m, "metadata", None) or {}}
            )
    return result
