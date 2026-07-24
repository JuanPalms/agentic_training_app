"""Training-science PDF -> Pinecone `training-science` namespace ingestion.

Standalone, manually-run script (like R5's `ingest_cookbooks`, never on the
FastAPI request path). Run it with:

    uv run python -m agentic_training_app.ingestion.ingest_training_science

Purpose: build a knowledge base of trusted, up-to-date training-science
documents (reviews, meta-analyses, position stands) that a SECOND step
(`ai/evidence_builder.py`) then mines to generate the curated R2 evidence
cards (`config/evidencia_entrenamiento.yaml`). Keeping ingestion and
card-generation separate means every generated card is grounded in a document
that physically exists in this KB, and its citation comes from that document's
real metadata - never invented by an LLM.

Pipeline per PDF in `data/training_science/`:
    1. Extract text (pypdf) and chunk it (same strategy as R5).
    2. Resolve the document's CITATION once: from a `<paper>.pdf.meta.yaml`
       sidecar if present (used verbatim, `citation_verified=True`), else a
       best-effort LLM extraction from the first chunk flagged
       `citation_verified=False` for later human review.
    3. Per chunk, the LLM extracts evidence STATEMENTS relevant to workout
       programming (rep ranges, rest, weekly split/frequency/volume), each
       tagged with a `dimension` ("reps_rest" | "split") and, when stated, the
       goal/population it applies to.
    4. Embed each statement and upsert into the `training-science` namespace,
       carrying the document citation in metadata, keyed by a stable id so
       re-running is idempotent.

Writes only to Pinecone.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import yaml
from pypdf import PdfReader

from agentic_training_app.ai.embeddings import Embedder, get_embedder
from agentic_training_app.ai.llm import ChatModel, LLMOutputParseError, call_llm_json, get_chat_model
from agentic_training_app.ai.pinecone_store import (
    VectorIndex,
    ensure_index,
    get_index,
    get_pinecone_client,
    upsert_vector,
)
from agentic_training_app.ai.settings import AISettings, get_settings
from agentic_training_app.ingestion.ingest_cookbooks import _chunk_text, extract_text_from_pdf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DIMENSIONS = ("reps_rest", "split")
_CITATION_FIELDS = ("titulo", "autores", "anio", "fuente", "doi")


def list_pdfs(docs_dir: Path) -> list[Path]:
    if not docs_dir.exists():
        logger.info(
            "Training-science directory %s does not exist yet - nothing to ingest. Create it "
            "and drop trusted PDFs (plus optional <paper>.pdf.meta.yaml sidecars) in, then re-run.",
            docs_dir,
        )
        return []
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        logger.info("Training-science directory %s has no .pdf files - nothing to ingest.", docs_dir)
    return pdfs


def _sidecar_path(pdf: Path) -> Path:
    return pdf.with_suffix(pdf.suffix + ".meta.yaml")


def load_sidecar_citation(pdf: Path) -> dict | None:
    """Reads `<paper>.pdf.meta.yaml` if present, returning a citation dict with
    only the recognized fields. Returns None if absent/unreadable so the caller
    falls back to best-effort extraction."""

    path = _sidecar_path(pdf)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        logger.warning("Could not parse sidecar %s (%s) - falling back to extraction", path, exc)
        return None
    citation = {k: raw.get(k) for k in _CITATION_FIELDS if raw.get(k) is not None}
    return citation or None


def extract_citation_llm(llm: ChatModel, first_chunk: str, filename: str) -> dict:
    """Best-effort citation extraction from a document's opening text, used
    only when no sidecar was provided. Always flagged unverified by the caller."""

    system = (
        "You extract bibliographic metadata from the first page of an academic document. "
        "Respond with ONLY a JSON object, no prose, no markdown fences."
    )
    user = (
        "From the document text below, extract its citation. Use null for any field you cannot "
        "find - do NOT guess a DOI. Respond as JSON: "
        '{"titulo": <string|null>, "autores": <string|null>, "anio": <int|null>, '
        '"fuente": <string|null>, "doi": <string|null>}.\n\n'
        f"FILENAME: {filename}\n\nTEXT (opening):\n{first_chunk[:4000]}"
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError:
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    citation = {k: raw.get(k) for k in _CITATION_FIELDS if raw.get(k) is not None}
    citation.setdefault("titulo", filename)  # never leave a passage citation-less
    return citation


def extract_statements(llm: ChatModel, text_chunk: str) -> list[dict]:
    """Extracts workout-programming evidence statements from a chunk of a
    training-science document. Each statement carries the dimension it informs
    and, when the text states it, the population/goal it applies to."""

    system = (
        "You extract evidence statements about resistance-training programming from scientific "
        "text. Respond with ONLY a JSON array, no prose, no markdown fences. If the excerpt "
        "contains no relevant, concrete finding, respond with []."
    )
    user = (
        "From the text below, extract concrete, evidence-based statements about how to program "
        "resistance training - specifically about (a) repetition ranges and rest intervals "
        "(dimension 'reps_rest'), or (b) weekly muscle-group split / training frequency / volume "
        "(dimension 'split'). Only extract claims actually supported by the text; do not invent "
        "numbers. For each statement include, when stated, the applicable goal "
        "(hypertrophy/strength/fat-loss/general) and population (untrained/trained).\n\n"
        'Respond as a JSON array: [{"dimension": "reps_rest"|"split", "afirmacion": "<the finding '
        'in one sentence>", "aplica_a": "<goal/population if stated, else \'general\'>", '
        '"reps_min": <int|null>, "reps_max": <int|null>, "rest_seconds": <int|null>}, ...].\n\n'
        f"TEXT:\n{text_chunk}"
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError as exc:
        logger.warning("extract_statements: unparseable LLM output for a chunk (%s) - skipping", exc)
        return []
    if not isinstance(raw, list):
        return []
    statements = []
    for item in raw:
        if (
            isinstance(item, dict)
            and item.get("dimension") in DIMENSIONS
            and isinstance(item.get("afirmacion"), str)
            and item["afirmacion"].strip()
        ):
            statements.append(item)
    return statements


def statement_identity(source_doc: str, dimension: str, afirmacion: str) -> str:
    normalized = " ".join(afirmacion.strip().lower().split())
    key = f"{source_doc}::{dimension}::{normalized}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _statement_metadata(source_doc: str, citation: dict, verified: bool, stmt: dict) -> dict:
    """Flat metadata (Pinecone rejects nested dicts / None values), carrying
    the document citation alongside the extracted statement."""

    meta = {
        "source_doc": source_doc,
        "citation_verified": verified,
        "dimension": stmt["dimension"],
        "afirmacion": stmt["afirmacion"].strip()[:1500],
        "aplica_a": str(stmt.get("aplica_a") or "general").strip().lower(),
    }
    for field in _CITATION_FIELDS:
        value = citation.get(field)
        if value is not None:
            meta[f"cita_{field}"] = value
    for numeric in ("reps_min", "reps_max", "rest_seconds"):
        value = stmt.get(numeric)
        if isinstance(value, (int, float)):
            meta[numeric] = value
    return meta


def ingest_pdf(path: Path, llm: ChatModel, embedder: Embedder, index: VectorIndex, namespace: str) -> int:
    source_doc = path.name
    logger.info("Extracting text from %s", source_doc)
    text = extract_text_from_pdf(path)
    if not text.strip():
        logger.warning("%s produced no extractable text (scanned/image PDF?) - skipping", source_doc)
        return 0

    chunks = _chunk_text(text)

    sidecar = load_sidecar_citation(path)
    if sidecar is not None:
        citation, verified = sidecar, True
        logger.info("%s: using sidecar citation (verified)", source_doc)
    else:
        citation = extract_citation_llm(llm, chunks[0] if chunks else "", source_doc)
        verified = False
        logger.info("%s: no sidecar - best-effort citation extracted, flagged UNVERIFIED", source_doc)

    seen: set[str] = set()
    upserted = 0
    for chunk in chunks:
        for stmt in extract_statements(llm, chunk):
            vector_id = statement_identity(source_doc, stmt["dimension"], stmt["afirmacion"])
            if vector_id in seen:
                continue
            seen.add(vector_id)
            embedding = embedder.embed_documents([stmt["afirmacion"]])[0]
            metadata = _statement_metadata(source_doc, citation, verified, stmt)
            upsert_vector(index, namespace, vector_id, embedding, metadata)
            upserted += 1

    logger.info("%s: upserted %d evidence statement(s)", source_doc, upserted)
    return upserted


def main() -> int:
    settings: AISettings = get_settings()
    pdfs = list_pdfs(settings.training_science_dir)
    if not pdfs:
        logger.info("Nothing to ingest. Exiting cleanly (this is not an error).")
        return 0

    llm = get_chat_model(settings)
    embedder = get_embedder(settings)
    pc = get_pinecone_client(settings)
    ensure_index(pc, settings)
    index = get_index(pc, settings)

    total = 0
    for pdf in pdfs:
        total += ingest_pdf(pdf, llm, embedder, index, settings.pinecone_training_science_namespace)

    logger.info("Ingestion complete: %d statement(s) across %d document(s).", total, len(pdfs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
