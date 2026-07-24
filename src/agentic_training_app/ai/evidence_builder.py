"""Builds candidate R2 evidence cards (`evidencia_entrenamiento.yaml` shape)
by mining the ingested `training-science` Pinecone corpus - the second half of
the "KB first, cards second" design.

For each (dimension, goal_type), it retrieves the most relevant evidence
statements from the KB and asks the LLM to synthesize one or more candidate
cards. Crucially, the LLM only proposes the `afirmacion` + parameters and
which retrieved statement each card is based on; the CITATION is then attached
in code, verbatim, from that statement's Pinecone metadata - so a card can
never carry an LLM-invented citation/DOI. Cards whose referenced statement's
citation was itself flagged unverified at ingestion (no sidecar) are marked so
in the output for the human review pass.

Output is written to a CANDIDATE file (never the live catalog): a human
reviews it, then promotes it to `config/evidencia_entrenamiento.yaml`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from agentic_training_app.ai.embeddings import Embedder, get_embedder
from agentic_training_app.ai.llm import ChatModel, LLMOutputParseError, call_llm_json, get_chat_model
from agentic_training_app.ai.pinecone_store import VectorIndex, get_index, get_pinecone_client, query_vectors
from agentic_training_app.ai.settings import AISettings, get_settings
from agentic_training_app.ai.training_evidence import DEFAULT_EVIDENCE_PATH

logger = logging.getLogger(__name__)

GOAL_TYPES = ("lose_weight", "gain_muscle", "recomposition")
ALL_NIVELES = ["principiante", "intermedio", "avanzado"]
RETRIEVE_TOP_K = 8

DEFAULT_CANDIDATE_PATH = DEFAULT_EVIDENCE_PATH.with_name("evidencia_entrenamiento.candidato.yaml")

_CITATION_FIELDS = ("titulo", "autores", "anio", "fuente", "doi")


def _topic_query(dimension: str, goal_type: str) -> str:
    goal_text = {
        "lose_weight": "fat loss while preserving lean mass in a caloric deficit",
        "gain_muscle": "muscle hypertrophy",
        "recomposition": "body recomposition (gain muscle and lose fat)",
    }.get(goal_type, goal_type)
    if dimension == "reps_rest":
        return f"repetition ranges and rest interval duration for {goal_text}"
    return f"weekly training frequency, muscle-group split and volume for {goal_text}"


def _niveles_from_aplica(aplica_a: str) -> list[str]:
    a = (aplica_a or "").lower()
    if "untrained" in a or "principiante" in a or "beginner" in a or "novice" in a:
        return ["principiante"]
    if "trained" in a or "advanced" in a or "avanzado" in a or "experienced" in a:
        return ["intermedio", "avanzado"]
    return list(ALL_NIVELES)


def retrieve_statements(
    index: VectorIndex,
    embedder: Embedder,
    namespace: str,
    dimension: str,
    goal_type: str,
    top_k: int = RETRIEVE_TOP_K,
) -> list[dict]:
    """Retrieves the KB statements most relevant to (dimension, goal_type),
    filtered by dimension. Returns the flat metadata dicts (afirmacion,
    cita_*, params, citation_verified)."""

    embedding = embedder.embed_query(_topic_query(dimension, goal_type))
    matches = query_vectors(
        index, namespace, embedding, top_k=top_k, metadata_filter={"dimension": {"$eq": dimension}}
    )
    return [m["metadata"] for m in matches if m.get("metadata")]


def _citation_from_statement(stmt: dict) -> dict:
    return {field: stmt.get(f"cita_{field}") for field in _CITATION_FIELDS if stmt.get(f"cita_{field}") is not None}


def synthesize_cards(llm: ChatModel, dimension: str, goal_type: str, statements: list[dict]) -> list[dict]:
    """Asks the LLM to synthesize candidate cards from the retrieved
    statements. The LLM returns, per card, the statement index it is based on
    plus the synthesized claim/params; the citation is attached in code from
    that statement's metadata (never from the LLM). Returns fully-formed card
    dicts ready to serialize."""

    if not statements:
        return []

    numbered = [
        {
            "index": i,
            "afirmacion": s.get("afirmacion"),
            "aplica_a": s.get("aplica_a"),
            "reps_min": s.get("reps_min"),
            "reps_max": s.get("reps_max"),
            "rest_seconds": s.get("rest_seconds"),
        }
        for i, s in enumerate(statements)
    ]
    system = (
        "You synthesize resistance-training programming recommendations from a list of "
        "evidence statements. Respond with ONLY a JSON array, no prose, no markdown fences."
    )
    user = (
        f"Goal type: '{goal_type}'. Dimension: '{dimension}'. Below are evidence statements "
        f"retrieved from a scientific-literature knowledge base. Synthesize 1-3 concise, "
        f"non-redundant recommendation cards for this goal, each grounded in ONE of the "
        f"statements. Use ONLY the information in the statements - never add facts or numbers "
        f"that are not supported. For a 'reps_rest' card, fill reps_min/reps_max/rest_seconds "
        f"from the statement (null if the statement lacks them).\n\n"
        f"Statements: {numbered}\n\n"
        'Respond as a JSON array: [{"source_index": <int, which statement this card is based on>, '
        '"afirmacion": "<one-sentence recommendation in Spanish>", "reps_min": <int|null>, '
        '"reps_max": <int|null>, "rest_seconds": <int|null>}, ...].'
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError as exc:
        logger.warning("synthesize_cards: unparseable LLM output for %s/%s (%s)", dimension, goal_type, exc)
        return []
    if not isinstance(raw, list):
        return []

    cards: list[dict] = []
    for n, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        src = item.get("source_index")
        if not isinstance(src, int) or not (0 <= src < len(statements)):
            continue  # citation integrity: must reference a real retrieved statement
        stmt = statements[src]
        afirmacion = item.get("afirmacion")
        if not isinstance(afirmacion, str) or not afirmacion.strip():
            continue
        parametros: dict[str, Any] = {}
        for key in ("reps_min", "reps_max", "rest_seconds"):
            value = item.get(key)
            if value is None:
                value = stmt.get(key)
            if isinstance(value, (int, float)):
                parametros[key] = int(value)
        card = {
            "id": f"{goal_type}-{dimension}-{n}",
            "dimension": dimension,
            "goal_types": [goal_type],
            "niveles": _niveles_from_aplica(stmt.get("aplica_a", "")),
            "afirmacion": afirmacion.strip(),
            "parametros": parametros,
            "cita": _citation_from_statement(stmt),
            "citation_verified": bool(stmt.get("citation_verified", False)),
        }
        cards.append(card)
    return cards


def build_evidence_cards(
    dimensions: tuple[str, ...] = ("reps_rest",),
    goal_types: tuple[str, ...] = GOAL_TYPES,
    llm: ChatModel | None = None,
    embedder: Embedder | None = None,
    index: VectorIndex | None = None,
    settings: AISettings | None = None,
) -> list[dict]:
    """Builds candidate cards for every (dimension, goal_type). Injectable
    clients for testing. Defaults to `reps_rest` only (Phase 1)."""

    settings = settings or get_settings()
    llm = llm or get_chat_model(settings)
    embedder = embedder or get_embedder(settings)
    if index is None:
        index = get_index(get_pinecone_client(settings), settings)

    namespace = settings.pinecone_training_science_namespace
    cards: list[dict] = []
    for dimension in dimensions:
        for goal_type in goal_types:
            statements = retrieve_statements(index, embedder, namespace, dimension, goal_type)
            cards.extend(synthesize_cards(llm, dimension, goal_type, statements))
    return cards


def write_candidate_yaml(cards: list[dict], path: Path | None = None) -> Path:
    resolved = path or DEFAULT_CANDIDATE_PATH
    header = (
        "## CANDIDATO generado por evidence_builder.py desde el corpus training-science.\n"
        "## REVISA antes de promover a evidencia_entrenamiento.yaml: verifica cada afirmacion\n"
        "## contra su cita, y sobre todo las fichas con `citation_verified: false` (su cita se\n"
        "## extrajo del PDF sin sidecar y no ha sido verificada por un humano).\n\n"
    )
    with resolved.open("w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump({"fichas": cards}, f, allow_unicode=True, sort_keys=False)
    return resolved


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cards = build_evidence_cards()
    if not cards:
        logger.info(
            "No candidate cards produced - is the training-science corpus ingested? "
            "Run `python -m agentic_training_app.ingestion.ingest_training_science` first."
        )
        return 0
    path = write_candidate_yaml(cards)
    logger.info("Wrote %d candidate card(s) to %s - review before promoting.", len(cards), path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
