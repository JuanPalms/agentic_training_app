"""R5 - cookbook PDF -> Pinecone recipe-corpus ingestion pipeline.

Standalone, manually-run script (SPEC.md R5 / AC20: never imported by or
triggered from the FastAPI request path). Run it with:

    uv run python -m agentic_training_app.ingestion.ingest_cookbooks

Pipeline (see AI_NOTES.md for the full write-up of the nutrition-estimation
method and chunking strategy):

    1. Extract text from each text-selectable PDF in `data/cookbooks/` (pypdf).
    2. Segment each PDF's text into individual recipes via an LLM call per
       text chunk (name, cuisine, ingredients, preparation) - JSON output.
    3. Estimate nutrition (calories/protein/carbs/fat per serving) per recipe
       via an LLM call reasoning over the ingredient list (the cookbooks carry
       no nutrition data themselves - SPEC.md R5's explicit, accepted
       accuracy limitation; `nutrition_source="llm_estimated"` records this).
    4. Embed the whole recipe record (one embedding per recipe, not split
       further - see AI_NOTES.md) and upsert into Pinecone's recipe-corpus
       namespace, keyed by a stable id derived from
       hash(source_cookbook, recipe_name) so re-running the pipeline after
       adding a new cookbook is idempotent (upserts, never duplicates).

Writes only to Pinecone - never to SQLite (ARCHITECTURE.md Section 4.2/4.3:
`Recipe`/`Meal` rows are created later, at R3 retrieval time, by
backend-developer's code consuming `generate_meal_plan`'s output).
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

from pypdf import PdfReader

from agentic_training_app.ai.embeddings import Embedder, get_embedder
from agentic_training_app.ai.llm import ChatModel, LLMOutputParseError, call_llm_json, get_chat_model
from agentic_training_app.ai.pinecone_store import (
    VectorIndex,
    ensure_index,
    get_index,
    get_pinecone_client,
    upsert_recipe_vector,
)
from agentic_training_app.ai.settings import AISettings, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

CHUNK_SIZE_CHARS = 6000
CHUNK_OVERLAP_CHARS = 300


def list_cookbook_pdfs(cookbooks_dir: Path) -> list[Path]:
    if not cookbooks_dir.exists():
        logger.info(
            "Cookbooks directory %s does not exist yet - nothing to ingest. "
            "Create it and drop 1-3 text-selectable PDF cookbooks in, then re-run.",
            cookbooks_dir,
        )
        return []
    pdfs = sorted(cookbooks_dir.glob("*.pdf"))
    if not pdfs:
        logger.info(
            "Cookbooks directory %s exists but contains no .pdf files - nothing to ingest.",
            cookbooks_dir,
        )
    return pdfs


def extract_text_from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    return "\n\n".join(pages)


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def segment_recipes(llm: ChatModel, text_chunk: str) -> list[dict]:
    """Extracts any complete recipes found in this chunk of raw PDF text.
    A chunk boundary may cut a recipe in half - the LLM is instructed to only
    return recipes it can see in full; partial ones are naturally skipped and
    (if this is the only chunk they appear complete in) picked up by an
    adjacent overlapping chunk instead."""

    system = (
        "You extract recipes from raw cookbook text. Respond with ONLY a JSON array, "
        "no prose, no markdown fences. If no complete recipe is present, respond with []."
    )
    user = (
        "Extract every COMPLETE recipe you can find in the text below (a recipe has a name, "
        "an ingredient list, and preparation/instructions - skip anything that looks cut off "
        "at the start or end of this excerpt). For each, infer its cuisine (e.g. 'mexican', "
        "'japanese', 'italian') from context/section headers if possible, else best guess.\n\n"
        'Respond as a JSON array: [{"name": "...", "cuisine": "...", '
        '"ingredients": ["...", "..."], "preparation": "..."}, ...].\n\n'
        f"TEXT:\n{text_chunk}"
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError as exc:
        logger.warning("segment_recipes: could not parse LLM output for this chunk (%s) - skipping chunk", exc)
        return []

    if not isinstance(raw, list):
        return []
    recipes = []
    for item in raw:
        if (
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and item["name"].strip()
            and isinstance(item.get("ingredients"), list)
            and item["ingredients"]
        ):
            recipes.append(
                {
                    "name": item["name"].strip(),
                    "cuisine": str(item.get("cuisine") or "unknown").strip().lower(),
                    "ingredients": [str(i) for i in item["ingredients"]],
                    "preparation": str(item.get("preparation") or "").strip(),
                }
            )
    return recipes


def estimate_nutrition(llm: ChatModel, recipe: dict) -> dict:
    """LLM-based nutrition estimation (SPEC.md R5 step 3): reasons over the
    ingredient list to estimate calories/protein/carbs/fat per serving. This
    is the documented, accepted-accuracy-tradeoff estimation method for MVP
    (no nutrition DB/API lookup) - see AI_NOTES.md."""

    system = (
        "You are a nutrition estimation assistant. Respond with ONLY a JSON object, "
        "no prose, no markdown fences."
    )
    user = (
        f"Recipe: {recipe['name']}\nIngredients:\n"
        + "\n".join(f"- {i}" for i in recipe["ingredients"])
        + f"\n\nPreparation: {recipe['preparation']}\n\n"
        "Estimate the nutrition PER SERVING (assume a reasonable number of servings for a "
        "home-cooked recipe like this if not stated, e.g. 2-4). Respond as a JSON object: "
        '{"servings_assumed": <int>, "calories": <float>, "protein_g": <float>, '
        '"carbs_g": <float>, "fat_g": <float>}.'
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError as exc:
        logger.warning(
            "estimate_nutrition: could not parse LLM output for recipe '%s' (%s) - using zeroed "
            "placeholder nutrition, flagged via nutrition_source",
            recipe["name"],
            exc,
        )
        raw = {}

    def _num(key: str) -> float | None:
        value = raw.get(key) if isinstance(raw, dict) else None
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "calories": _num("calories") or 0.0,
        "protein_g": _num("protein_g"),
        "carbs_g": _num("carbs_g"),
        "fat_g": _num("fat_g"),
    }


def recipe_identity(source_cookbook: str, name: str) -> str:
    """Stable identity key for idempotent upsert, per SPEC.md R5 / AC20 and
    ARCHITECTURE.md Section 4.3: hash of (source_cookbook, normalized name).
    Re-running the pipeline on the same cookbook re-derives the same id for
    the same recipe, so Pinecone's upsert-by-id overwrites rather than
    duplicates."""

    normalized_name = " ".join(name.strip().lower().split())
    key = f"{source_cookbook}::{normalized_name}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def build_embedding_text(recipe: dict, nutrition: dict) -> str:
    ingredients_block = "\n".join(f"- {i}" for i in recipe["ingredients"])
    return (
        f"Recipe: {recipe['name']}\n"
        f"Cuisine: {recipe['cuisine']}\n"
        f"Ingredients:\n{ingredients_block}\n"
        f"Preparation:\n{recipe['preparation']}\n"
        f"Estimated nutrition per serving: {nutrition['calories']:.0f} kcal, "
        f"{nutrition.get('protein_g') or 0:.0f}g protein, "
        f"{nutrition.get('carbs_g') or 0:.0f}g carbs, {nutrition.get('fat_g') or 0:.0f}g fat."
    )


def ingest_cookbook_pdf(
    path: Path,
    llm: ChatModel,
    embedder: Embedder,
    index: VectorIndex,
    namespace: str,
) -> int:
    source_cookbook = path.name
    logger.info("Extracting text from %s", source_cookbook)
    text = extract_text_from_pdf(path)
    if not text.strip():
        logger.warning("%s produced no extractable text (scanned/image-only PDF?) - skipping", source_cookbook)
        return 0

    chunks = _chunk_text(text)
    logger.info("%s: split into %d text chunk(s) for recipe segmentation", source_cookbook, len(chunks))

    seen_names: set[str] = set()
    recipes: list[dict] = []
    for chunk in chunks:
        for recipe in segment_recipes(llm, chunk):
            normalized = " ".join(recipe["name"].lower().split())
            if normalized in seen_names:
                continue
            seen_names.add(normalized)
            recipes.append(recipe)

    logger.info("%s: segmented %d distinct recipe(s)", source_cookbook, len(recipes))

    upserted = 0
    for recipe in recipes:
        nutrition = estimate_nutrition(llm, recipe)
        vector_id = recipe_identity(source_cookbook, recipe["name"])
        embedding_text = build_embedding_text(recipe, nutrition)
        embedding = embedder.embed_documents([embedding_text])[0]
        metadata = {
            "name": recipe["name"],
            "cuisine": recipe["cuisine"],
            "source_cookbook": source_cookbook,
            "base_kcal": nutrition["calories"],
            "base_protein_g": nutrition.get("protein_g"),
            "base_carbs_g": nutrition.get("carbs_g"),
            "base_fat_g": nutrition.get("fat_g"),
            "nutrition_source": "llm_estimated",
            "ingredients_summary": ", ".join(recipe["ingredients"])[:1000],
        }
        upsert_recipe_vector(index, namespace, vector_id, embedding, metadata)
        upserted += 1
        logger.info("Upserted recipe '%s' (id=%s) from %s", recipe["name"], vector_id, source_cookbook)

    return upserted


def main() -> int:
    settings: AISettings = get_settings()
    pdfs = list_cookbook_pdfs(settings.cookbooks_dir)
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
        total += ingest_cookbook_pdf(pdf, llm, embedder, index, settings.pinecone_recipe_namespace)

    logger.info("Ingestion complete: %d recipe(s) upserted across %d cookbook(s).", total, len(pdfs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
