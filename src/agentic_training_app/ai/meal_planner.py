"""R3 - Meal/diet plan generation via RAG retrieval over the Pinecone
recipe-corpus namespace populated by R5's ingestion pipeline. Public entry
point: `generate_meal_plan(goal)`.

Approach (RAG, not an agent - SPEC.md R3 is locked as retrieval, not
multi-step reasoning): steps 1-2 are pure Mifflin-St Jeor/protein formula math
(see `nutrition.py`); step 3 is Bedrock-embedding + Pinecone retrieval, biased
per-day toward one of the Goal's requested cuisines (round-robin across days
so a multi-cuisine request visibly spans more than one cuisine across the
week, per AC10); step 4 is deterministic portion-scaling composition (no LLM
call - scaling a retrieved recipe's macros by a ratio is arithmetic, not
something that benefits from an LLM's judgment, and doing it in code avoids
introducing hallucinated numbers into the caloric/protein tolerance checks
that AC8/AC9 depend on).
"""

from __future__ import annotations

import logging
from typing import Any

from agentic_training_app.ai.embeddings import Embedder, get_embedder
from agentic_training_app.ai.nutrition import compute_full_nutrition_targets
from agentic_training_app.ai.pinecone_store import (
    VectorIndex,
    get_index,
    get_pinecone_client,
    query_recipes,
)
from agentic_training_app.ai.settings import AISettings, get_settings
from agentic_training_app.schemas.contracts import GoalData, MealPlanResult, MealResult

logger = logging.getLogger(__name__)

# Three meal slots/day, weighted so lunch/dinner carry more of the daily
# caloric target than breakfast - a simple, documented split, not a spec
# requirement (SPEC.md leaves meal-slot structure to ai-engineer).
MEAL_SLOTS: list[tuple[str, float]] = [
    ("breakfast", 0.25),
    ("lunch", 0.35),
    ("dinner", 0.40),
]

RETRIEVAL_TOP_K = 6


class MealPlanGenerationError(RuntimeError):
    """Raised for structural/programming failures in R3 (never for a Goal
    input problem - those are rejected earlier by backend-developer's
    validation)."""


class RecipeCorpusEmptyError(MealPlanGenerationError):
    """Raised when the Pinecone recipe-corpus namespace returns zero matches
    for every attempted query (cuisine-filtered and unfiltered). This is
    expected until R5's ingestion pipeline has been run at least once against
    `data/cookbooks/` - backend-developer should surface this as a clear 5xx
    ("meal plan generation unavailable - recipe corpus not yet ingested"),
    not a generic 500."""


def _query_text(cuisine: str | None) -> str:
    if cuisine:
        return f"A satisfying, high-protein {cuisine} recipe suitable for a structured meal plan"
    return "A satisfying, high-protein balanced recipe suitable for a structured meal plan"


def _retrieve_pool(
    index: VectorIndex,
    namespace: str,
    embedder: Embedder,
    cuisine: str | None,
    top_k: int = RETRIEVAL_TOP_K,
) -> list[dict]:
    """Retrieves the top-k recipe corpus matches for one cuisine (or the
    generic query if `cuisine` is None). Falls back to an unfiltered query if
    the cuisine-filtered query comes back empty - per the diagnostic-first
    convention, both the filtered and any fallback unfiltered result are
    logged pre-any-further-processing so retrieval problems are visible
    before reaching for reranking/model changes."""

    query_embedding = embedder.embed_query(_query_text(cuisine))
    matches = query_recipes(index, namespace, query_embedding, top_k=top_k, cuisine_filter=cuisine)
    logger.info(
        "meal_planner retrieval (pre-rerank): cuisine=%r top_k=%d hits=%d ids=%s",
        cuisine,
        top_k,
        len(matches),
        [m["id"] for m in matches],
    )
    if not matches and cuisine:
        logger.info("meal_planner: no hits for cuisine=%r, falling back to unfiltered query", cuisine)
        matches = query_recipes(index, namespace, query_embedding, top_k=top_k, cuisine_filter=None)
        logger.info(
            "meal_planner retrieval (unfiltered fallback): top_k=%d hits=%d ids=%s",
            top_k,
            len(matches),
            [m["id"] for m in matches],
        )
    return matches


def _day_cuisine_assignment(cuisine_preferences: list[str], meal_days: int) -> dict[int, str | None]:
    """Round-robins `cuisine_preferences` across days so that, per AC10, when
    more than one cuisine is requested and meal_days > 1, the plan visibly
    spans more than one cuisine across the week - structurally guaranteed by
    construction rather than left to retrieval balance."""

    if not cuisine_preferences:
        return {d: None for d in range(1, meal_days + 1)}
    return {d: cuisine_preferences[(d - 1) % len(cuisine_preferences)] for d in range(1, meal_days + 1)}


def _scale_meal(
    match: dict,
    slot: str,
    day_index: int,
    slot_target_kcal: float,
) -> MealResult:
    metadata = match.get("metadata") or {}
    base_kcal = float(metadata.get("base_kcal") or 0.0)
    base_protein_g = metadata.get("base_protein_g")
    base_carbs_g = metadata.get("base_carbs_g")
    base_fat_g = metadata.get("base_fat_g")

    if base_kcal > 0:
        scale = slot_target_kcal / base_kcal
        adapted_kcal = slot_target_kcal
        adapted_protein_g = base_protein_g * scale if base_protein_g is not None else None
        adapted_carbs_g = base_carbs_g * scale if base_carbs_g is not None else None
        adapted_fat_g = base_fat_g * scale if base_fat_g is not None else None
        notes = (
            f"Portion scaled {scale:.2f}x from base recipe ({base_kcal:.0f} kcal) to hit the "
            f"{slot} target of ~{slot_target_kcal:.0f} kcal for day {day_index}."
        )
    else:
        # Missing/zero base_kcal metadata - cannot scale responsibly; surface
        # the base value as-is and say so explicitly rather than inventing a number.
        scale = 1.0
        adapted_kcal = base_kcal
        adapted_protein_g = base_protein_g
        adapted_carbs_g = base_carbs_g
        adapted_fat_g = base_fat_g
        notes = "Base recipe had no usable base_kcal metadata - served unscaled."

    return MealResult(
        day_index=day_index,
        slot=slot,
        pinecone_id=match.get("id") or "",
        source_cookbook=metadata.get("source_cookbook"),
        name=metadata.get("name", "Unknown recipe"),
        cuisine=metadata.get("cuisine", "unknown"),
        base_kcal=base_kcal,
        base_protein_g=base_protein_g,
        base_carbs_g=base_carbs_g,
        base_fat_g=base_fat_g,
        nutrition_source=metadata.get("nutrition_source", "llm_estimated"),
        ingredients_summary=metadata.get("ingredients_summary"),
        adapted_kcal=adapted_kcal,
        adapted_protein_g=adapted_protein_g,
        adapted_carbs_g=adapted_carbs_g,
        adapted_fat_g=adapted_fat_g,
        adaptation_notes=notes,
    )


def generate_meal_plan(
    goal: GoalData,
    embedder: Embedder | None = None,
    index: VectorIndex | None = None,
    settings: AISettings | None = None,
) -> MealPlanResult:
    """R3 entry point per contracts.py. `embedder`/`index` are optional
    injection points (default to real Bedrock/Pinecone clients) so tests can
    supply fakes without touching real cloud credentials."""

    settings = settings or get_settings()
    targets = compute_full_nutrition_targets(
        weight_kg=goal.current_weight_kg,
        height_cm=goal.height_cm,
        age=goal.age,
        sex=goal.sex,
        activity_level=goal.activity_level,
        goal_type=goal.goal_type,
    )

    embedder = embedder or get_embedder(settings)
    if index is None:
        pc = get_pinecone_client(settings)
        index = get_index(pc, settings)

    day_cuisine = _day_cuisine_assignment(goal.cuisine_preferences, goal.meal_days)
    unique_cuisines = sorted({c for c in day_cuisine.values()}, key=lambda x: (x is None, x))
    pool_by_cuisine: dict[str | None, list[dict]] = {}
    for cuisine in unique_cuisines:
        pool_by_cuisine[cuisine] = _retrieve_pool(index, settings.pinecone_recipe_namespace, embedder, cuisine)

    # Global fallback pool (any cuisine that returned something) in case a
    # specific day's cuisine pool is empty even after the unfiltered retry.
    combined_pool = [m for pool in pool_by_cuisine.values() for m in pool]
    if not combined_pool:
        raise RecipeCorpusEmptyError(
            "Pinecone recipe-corpus namespace returned zero matches for every attempted "
            "query (cuisine-filtered and unfiltered). Run R5's ingestion pipeline "
            "(`uv run python -m agentic_training_app.ingestion.ingest_cookbooks`) against "
            "PDFs in data/cookbooks/ before generating meal plans."
        )

    target_kcal_per_day = targets["computed_target_kcal"]
    meals: list[MealResult] = []
    for day in range(1, goal.meal_days + 1):
        cuisine = day_cuisine[day]
        pool = pool_by_cuisine.get(cuisine) or combined_pool
        for slot_idx, (slot, weight) in enumerate(MEAL_SLOTS):
            recipe_match = pool[(slot_idx + day - 1) % len(pool)]
            slot_target_kcal = target_kcal_per_day * weight
            meals.append(_scale_meal(recipe_match, slot, day, slot_target_kcal))

    return MealPlanResult(
        days_count=goal.meal_days,
        computed_tdee_kcal=targets["computed_tdee_kcal"],
        computed_target_kcal=targets["computed_target_kcal"],
        computed_protein_target_g=targets["computed_protein_target_g"],
        target_protein_g_per_day=targets["computed_protein_target_g"],
        meals=meals,
    )
