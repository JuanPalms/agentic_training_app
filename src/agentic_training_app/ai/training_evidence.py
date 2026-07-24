"""Loads and queries the curated training-science evidence corpus
(`config/evidencia_entrenamiento.yaml`), which backs R2's programming
decisions (rep ranges, rest; weekly split in a later phase) with citable
scientific evidence.

Mirrors `recipe_catalog.py`'s direct-YAML-load-and-filter pattern (and the
exercise catalog's): the corpus is small and curated, so a direct filter is
sufficient - no Pinecone/embeddings needed (Pinecone stays a future option if
the corpus grows large). Nothing in this module ever calls Bedrock/Pinecone.

This corpus never determines WHICH exercises are used - that remains the
exclusive job of `catalogo_ejercicios.yaml` (`catalog.py`). It only informs
the sets/reps/rest (and, later, split) parameters, and is best-effort: if the
corpus is missing or no card matches a Goal, R2 falls back to its
deterministic `GOAL_TYPE_SCHEME` exactly as before.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

DIMENSIONS = ("reps_rest", "split")

DEFAULT_EVIDENCE_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "evidencia_entrenamiento.yaml"
)


class EvidenceParams(BaseModel):
    """Structured, machine-usable recommendation carried by a card. For
    `reps_rest` cards these are the fields R2's `assign_sets_reps` consumes."""

    reps_min: int | None = None
    reps_max: int | None = None
    rest_seconds: int | None = None


class EvidenceCita(BaseModel):
    titulo: str
    autores: str | None = None
    anio: int | None = None
    fuente: str | None = None
    doi: str | None = None


class EvidenceCard(BaseModel):
    id: str
    dimension: str
    goal_types: list[str]
    niveles: list[str]
    afirmacion: str
    parametros: EvidenceParams = EvidenceParams()
    cita: EvidenceCita


@lru_cache(maxsize=4)
def _load_evidence_cached(path_str: str) -> tuple[EvidenceCard, ...]:
    path = Path(path_str)
    if not path.exists():
        return ()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    entries = raw.get("fichas", []) if raw else []
    return tuple(EvidenceCard(**entry) for entry in entries)


def load_evidence(path: Path | None = None) -> list[EvidenceCard]:
    """Loads the full evidence corpus. Returns `[]` (never raises) if the file
    is absent - the corpus is best-effort enrichment, so a missing file must
    degrade gracefully to R2's deterministic fallback, not fail generation."""

    resolved = path or DEFAULT_EVIDENCE_PATH
    return list(_load_evidence_cached(str(resolved)))


def select_evidence(
    dimension: str,
    goal_type: str,
    experience_level: str,
    path: Path | None = None,
) -> list[EvidenceCard]:
    """Returns the cards applicable to `(dimension, goal_type,
    experience_level)`, in corpus order - so the FIRST match is the primary
    recommendation and the rest are additional backing (see the YAML header).
    Returns `[]` when nothing matches (the caller then keeps its deterministic
    default)."""

    return [
        card
        for card in load_evidence(path)
        if card.dimension == dimension
        and goal_type in card.goal_types
        and experience_level in card.niveles
    ]
