"""ai-engineer-owned configuration for anything that calls Bedrock/Pinecone.

Deliberately separate from backend-developer's `config/settings.py` (per the
CLAUDE.md ownership boundary) so the two sides never fight over the same
pydantic-settings class. All values are overridable via environment variables
(or a `.env` file at the repo root) using the `AI_` prefix, e.g.
`AI_PINECONE_API_KEY=...`.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AI_", env_file=".env", extra="ignore")

    # --- Amazon Bedrock ---
    aws_region: str = "us-east-1"
    # Chat/completion model used for R2's LangGraph nodes, R3's (none, R3 does no
    # generative composition) and R5's recipe segmentation + nutrition estimation.
    bedrock_chat_model_id: str = "meta.llama3-70b-instruct-v1:0"
    # Embedding model used for R5's ingestion and R3's retrieval queries.
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    bedrock_chat_temperature: float = 0.2

    # --- Pinecone ---
    pinecone_api_key: str | None = None
    pinecone_index_name: str = "fit-coach-recipes"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    # Namespace holding R5's ingested recipe corpus, queried by R3. Per
    # CLAUDE.md this is one of two namespaces (exercise library, recipe corpus);
    # only the recipe-corpus one is used for MVP (R2 is agentic, not RAG).
    pinecone_recipe_namespace: str = "recipe-corpus"
    # Namespace holding the ingested training-science corpus (papers/reviews/
    # position stands), used to GENERATE the curated R2 evidence cards
    # (evidencia_entrenamiento.yaml) - not queried live at R2 request time.
    # Lives in the same index as the recipe corpus (same embedding model/
    # dimension), isolated by namespace so it never mixes with recipe queries.
    pinecone_training_science_namespace: str = "training-science"
    # Dimension must match bedrock_embedding_model_id's output (Titan v2 = 1024).
    pinecone_embedding_dimension: int = 1024

    # --- R5 ingestion input ---
    cookbooks_dir: Path = Path("data/cookbooks")
    # Input dir for the training-science ingestion pipeline: drop trusted,
    # up-to-date PDFs here (reviews, meta-analyses, position stands), each
    # optionally accompanied by a `<paper>.pdf.meta.yaml` sidecar carrying its
    # exact citation.
    training_science_dir: Path = Path("data/training_science")


def get_settings() -> AISettings:
    """Factory (not a module-level singleton) so tests can construct fresh,
    monkeypatched settings without import-order side effects."""

    return AISettings()
