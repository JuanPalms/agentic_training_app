"""R3 - Meal/diet plan generation via catalog-driven recipe generation
(SPEC.md Draft v10). Public entry point: `generate_meal_plan(goal)`.

Approach, per R3 step 3 (rewritten this revision - see AI_NOTES.md for the
full write-up of what changed relative to the old pure-RAG design):
  1-2. Pure Mifflin-St Jeor/protein formula math (see `nutrition.py`).
  3a. `catalogo_recetas_base.yaml` (`recipe_catalog.py`) is the EXCLUSIVE
      source of which dish is served per meal slot - a direct YAML filter,
      biased (never restricted) toward `Goal.cuisine_preferences`. No
      Pinecone/RAG involvement in this step at all.
  3b. Optional, style/flavor-only retrieval of 0+ passages from the Pinecone
      recipe-corpus namespace (R5), filtered by the chosen recipe's cuisine -
      never used for selection or nutrition figures (AC23), and never a hard
      dependency: any failure/empty result is caught and generation proceeds
      catalog-only.
  3c. One Bedrock chat call per meal slot adapts/generates a concrete recipe
      (ingredients+quantities, prep steps, macros scaled to the slot's
      caloric/protein target) inspired by the catalog entry, optionally
      style-influenced by the R5 passage. Followed inline by a deterministic,
      code-level repair pass (never another LLM retry loop) so a garbage/
      unparseable LLM response still yields a fully valid, macro-consistent
      MealResult - the same "fail-safe repair, not a retry loop" pattern used
      by R2's `workout_agent.py`. **As of Draft v10, every slot's generation
      call is independent - no same-day slot ever sees another same-day
      slot's output (Draft v8's model, restored - see R3 step 6/6a/6b).**
  6b. After all of a day's slots have been independently generated, a
      separate, post-hoc, per-day LLM-judge pass (`_judge_and_balance_day`)
      reviews that day's meals and may apply bounded, light quantity-only
      edits across at most `MAX_JUDGE_ROUNDS` rounds - never a full recipe
      regeneration, and never at the cost of discarding an already-valid
      quantified meal in favor of a quantity-less one (the AC29' safety net).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agentic_training_app.ai.embeddings import Embedder, get_embedder
from agentic_training_app.ai.llm import ChatModel, LLMOutputParseError, call_llm_json, get_chat_model
from agentic_training_app.ai.nutrition import compute_full_nutrition_targets
from agentic_training_app.ai.pinecone_store import (
    VectorIndex,
    get_index,
    get_pinecone_client,
    query_recipes,
)
from agentic_training_app.ai.recipe_catalog import (
    CatalogRecipe,
    RecipeCatalogExhaustedError,
    load_catalog,
    normalize_cuisine_preference,
    select_recipe,
)
from agentic_training_app.ai.settings import AISettings, get_settings
from agentic_training_app.schemas.contracts import GoalData, MealPlanResult, MealResult

logger = logging.getLogger(__name__)

# Meal-slot structure per day, weighted so each slot claims a share of the
# day's caloric/protein target (both `Goal.wants_snack` cases, SPEC.md R3
# step 3d / AC21). Slot names deliberately match the catalog's own
# `meal_type` vocabulary (desayuno/comida/cena/colacion) rather than the old
# English breakfast/lunch/dinner names, since `slot` and
# `recipe_catalog_nombre`/`cuisine` now trace directly back to the same
# catalog entry - keeping the vocabulary aligned avoids a pointless
# translation layer. The `wants_snack=true` weights are the `wants_snack=
# false` weights each scaled by 0.9, with the freed 10% given to `colacion`
# (0.25*0.9=0.225, 0.35*0.9=0.315, 0.40*0.9=0.36, +0.10 = 1.0 exactly).
MEAL_SLOTS_NO_SNACK: list[tuple[str, float]] = [
    ("desayuno", 0.25),
    ("comida", 0.35),
    ("cena", 0.40),
]
MEAL_SLOTS_WITH_SNACK: list[tuple[str, float]] = [
    ("desayuno", 0.225),
    ("comida", 0.315),
    ("cena", 0.36),
    ("colacion", 0.10),
]

STYLE_RETRIEVAL_TOP_K = 2

# R3 step 6 corrective-retry cap: bounded at 2 corrective retries (3 LLM
# calls total per slot at most: 1 initial attempt + up to 2 corrective
# retries) before falling back to the deterministic repair
# (`_deterministic_adaptation`) - still never an open-ended loop, just widened
# from the original single-retry cap after real Bedrock runs showed the
# natural variability of the LLM occasionally makes BOTH the initial attempt
# AND a single retry fail the same slot's checks (statistical bad luck, not a
# bug), falling back to the deterministic repair more often than ideal. This
# cap is unrelated to, and unchanged by, the Draft v9->v10 portion-balance
# mechanism swap below - it only governs per-slot language/quantity repair.
MAX_CORRECTIVE_RETRIES = 2

# R3 step 6b (SPEC.md Draft v10): the post-hoc, per-day judge pass is bounded
# to at most 2 review-and-correct rounds per day (AC28') - never an
# open-ended loop, and never spanning more than one day at a time (AC26'/
# AC30'). Draft v9's day-aware sequential generation + aggregate portion-
# ratio guardrail (±35% band) is retired entirely (see R3 step 6a) - this
# module no longer computes or compares any grams-per-caloric-weight ratio
# during generation itself.
MAX_JUDGE_ROUNDS = 2

# Parses the "<number><g|ml>" quantity every ingredient line is already
# mandated to carry (per `_build_generation_prompt`'s existing directive) -
# used both by the per-slot "missing quantities" corrective-retry check and
# by the judge pass's AC29' safety net (an edit is only ever accepted if its
# ingredients carry parseable quantities).
_INGREDIENT_QUANTITY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:g|ml)\b", re.IGNORECASE)

# Catches English-recipe artifacts (imperial units and common English
# quantity/descriptor words) that the LLM has been observed to emit on some
# slots despite the catalog itself being pure Spanish - see
# `_build_generation_prompt`'s language/unit directive and
# `_has_forbidden_units_or_english`, which rejects any ingredient line
# matching this so it goes through the corrective retry instead of reaching
# the user.
_FORBIDDEN_UNITS_OR_ENGLISH_RE = re.compile(
    r"\b(oz|ounces?|cups?|tbsp|tsp|tablespoons?|teaspoons?|lbs?|pounds?|"
    r"large|small|medium|chopped|diced|sliced|minced|crumbled|shredded|and|with)\b",
    re.IGNORECASE,
)

# Parses the grams (solids only - NOT ml) on an ingredient line, for the
# per-ingredient portion-realism safety net (see
# `_ingredients_have_unrealistic_portion`). Deliberately grams-only: liquids
# in `ml` (a 300ml broth, 250ml milk) are legitimately large and must never
# trip the check, so `_INGREDIENT_QUANTITY_RE`'s `g|ml` alternation is too
# broad here.
_INGREDIENT_GRAMS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*g\b", re.IGNORECASE)

# Hard "this is not a single-sitting portion" ceiling, in grams, for ONE
# ingredient line (R3 portion-realism fix, see AI_NOTES.md). This is the deterministic
# safety net half of the fix - it only catches the egregious cases (the
# reported ~400g-of-chicken-in-one-meal class), where a protein-heavy per-slot
# target got poured into a single ingredient. The fuzzy 250-350g gray zone is
# left to the per-day LLM judge (`_build_judge_prompt`), which has the
# nutritional context to decide case by case; code alone can't tell 350g of
# chicken (absurd) from 350g of mixed vegetables (fine). A flagged line
# triggers the same bounded corrective-retry loop as every other per-slot
# problem (never a hard failure) - the retry asks the LLM to distribute the
# protein across more than one realistic source rather than balloon one
# ingredient. Tunable; 350 sits just below the reported 400g complaint while
# staying above any realistic single solid portion.
MAX_REALISTIC_SINGLE_INGREDIENT_G = 350.0


class MealPlanGenerationError(RuntimeError):
    """Raised for structural/programming failures in R3 (never for a Goal
    input problem - those are rejected earlier by backend-developer's
    validation)."""


class RecipeCorpusEmptyError(MealPlanGenerationError):
    """Deprecated as of SPEC.md Draft v8 - kept only as an importable
    subclass of `MealPlanGenerationError` for backward compatibility with any
    caller still referencing it. `generate_meal_plan` no longer raises this:
    Pinecone/R5 style-inspiration retrieval (R3 step 3b) is optional
    enrichment as of this revision, never a hard dependency, so an empty/
    unreachable recipe-corpus namespace no longer fails meal plan generation
    (see `_resolve_style_clients`). The only remaining hard-failure case is
    `RecipeCatalogExhaustedError` (`recipe_catalog.py`), surfaced here as a
    plain `MealPlanGenerationError`, for a `meal_type` with zero catalog
    entries in any cuisine - which should not happen given the catalog's
    documented ~48-entry minimum."""


def _meal_slots_for_goal(wants_snack: bool) -> list[tuple[str, float]]:
    return MEAL_SLOTS_WITH_SNACK if wants_snack else MEAL_SLOTS_NO_SNACK


def _day_cuisine_assignment(normalized_cuisines: list[str], meal_days: int) -> dict[int, str | None]:
    """Round-robins the Goal's (already-normalized-to-catalog-vocabulary)
    cuisine preferences across days, so a multi-cuisine request visibly
    spans more than one cuisine across the `meal_days` window (AC10) -
    structurally guaranteed by construction, not left to chance. This is
    only a per-day *bias* passed into `select_recipe` - it never restricts
    which catalog entries are eligible (SPEC.md R3 step 3a)."""

    if not normalized_cuisines:
        return {d: None for d in range(1, meal_days + 1)}
    return {d: normalized_cuisines[(d - 1) % len(normalized_cuisines)] for d in range(1, meal_days + 1)}


def _query_style_text(cuisine: str) -> str:
    return f"Traditional {cuisine} recipe capturing typical seasoning, flavor, and plating style"


def _retrieve_style_passage(
    index: VectorIndex,
    namespace: str,
    embedder: Embedder,
    cuisine: str,
) -> dict | None:
    """R3 step 3b: optional, style/flavor-ONLY retrieval from the Pinecone
    recipe-corpus namespace (R5), filtered by cuisine. Never used for recipe
    selection (already decided in step 3a) and never used for nutrition
    figures (AC23) - only `name`/`ingredients_summary`/`source_cookbook` are
    read from the top match; any nutrition-looking metadata on it is
    deliberately ignored, since R5 no longer supplies nutrition data as of
    Draft v8 (and even if a stale value were present, it must not be
    consumed). Returns `None` (never raises) if retrieval fails or comes back
    empty - per the diagnostic-first convention, the pre-any-processing hit
    ids are logged before any further handling."""

    try:
        query_embedding = embedder.embed_query(_query_style_text(cuisine))
        matches = query_recipes(index, namespace, query_embedding, top_k=STYLE_RETRIEVAL_TOP_K, cuisine_filter=cuisine)
    except Exception as exc:  # noqa: BLE001 - best-effort, optional enrichment only (R3 step 3b)
        logger.warning(
            "meal_planner: style-inspiration retrieval failed for cuisine=%r (%s) - proceeding catalog-only",
            cuisine,
            exc,
        )
        return None

    logger.info(
        "meal_planner style-retrieval (pre-rerank, style-only, never used for selection/macros): "
        "cuisine=%r top_k=%d hits=%d ids=%s",
        cuisine,
        STYLE_RETRIEVAL_TOP_K,
        len(matches),
        [m["id"] for m in matches],
    )
    if not matches:
        return None
    metadata = matches[0].get("metadata") or {}
    return {
        "id": matches[0].get("id"),
        "name": metadata.get("name"),
        "ingredients_summary": metadata.get("ingredients_summary"),
        "source_cookbook": metadata.get("source_cookbook"),
    }


def _resolve_style_clients(
    settings: AISettings,
    embedder: Embedder | None,
    index: VectorIndex | None,
) -> tuple[Embedder | None, VectorIndex | None]:
    """R3 step 3b is optional enrichment, not a hard dependency (SPEC.md
    Draft v8, explicit change from Draft v6): if no embedder/index was
    injected and building the real Bedrock/Pinecone clients fails (e.g.
    `AI_PINECONE_API_KEY` unset, or Pinecone unreachable), meal plan
    generation proceeds catalog-only rather than raising
    `RecipeCorpusEmptyError` - that exception no longer applies to this
    reason as of this revision."""

    if embedder is not None and index is not None:
        return embedder, index
    try:
        embedder = embedder or get_embedder(settings)
        if index is None:
            pc = get_pinecone_client(settings)
            index = get_index(pc, settings)
        return embedder, index
    except Exception as exc:  # noqa: BLE001 - style retrieval is optional (R3 step 3b)
        logger.info(
            "meal_planner: R5 style-inspiration retrieval unavailable (%s) - proceeding with "
            "catalog-only generation for this request",
            exc,
        )
        return None, None


def _build_generation_prompt(
    recipe: CatalogRecipe,
    style_passage: dict | None,
    slot_target_kcal: float,
    slot_target_protein_g: float,
    retry_feedback: str | None = None,
) -> tuple[str, str]:
    """Builds the per-slot generation prompt (R3 step 3c). As of Draft v10
    this is generated independently per slot - no same-day context from any
    other slot is ever included here (see R3 step 6a/6b; day-level portion
    balancing is handled afterward, separately, by `_judge_and_balance_day`)."""

    system = (
        "Eres un asistente culinario y de nutrición que adapta una receta de referencia para un "
        "plan de comidas estructurado. Responde ÚNICAMENTE con un objeto JSON, sin texto "
        "adicional ni bloques de markdown. Todo el contenido en texto (ingredientes y "
        "preparación) debe estar escrito exclusivamente en español. Usa siempre el sistema "
        "métrico para las cantidades (gramos 'g' o mililitros 'ml'); nunca uses onzas, tazas, "
        "cucharadas americanas (tbsp/tsp), libras u otras unidades imperiales - usa 'cucharada'/"
        "'cucharadita' en gramos o mililitros aproximados cuando aplique."
    )
    style_block = ""
    if style_passage and (style_passage.get("name") or style_passage.get("ingredients_summary")):
        style_block = (
            "\n\nSolo como inspiración de estilo/sabor (nunca para cambiar la identidad del "
            "platillo, ya fijada arriba, ni sus cifras nutricionales, que vienen exclusivamente "
            "de las macros de referencia y los objetivos abajo), este es un fragmento real de "
            f"un recetario de la misma cocina:\nNombre: {style_passage.get('name')}\n"
            f"Ingredientes: {style_passage.get('ingredients_summary')}\n"
        )
    user = (
        f"Receta de referencia (entrada del catálogo - adáptala, no la copies textualmente): "
        f"'{recipe.nombre}' ({recipe.cuisine}, {recipe.meal_type}).\n"
        f"Ingredientes base (sin cantidades): {recipe.ingredientes_base}\n"
        f"Resumen de preparación base: {recipe.prep_basica}\n"
        f"Macros de referencia por porción: {recipe.macros_referencia.model_dump()}\n"
        f"{style_block}\n"
        f"Adapta esto en una receta concreta (agrega cantidades de ingredientes en gramos/"
        f"mililitros, escribe los pasos de preparación completos) escalada a aproximadamente "
        f"{slot_target_kcal:.0f} kcal y {slot_target_protein_g:.0f}g de proteína para esta "
        f"porción/turno - ajusta las porciones según sea necesario. Si las macros de referencia "
        f"están lejos del objetivo calórico, prioriza primero sustituir ingredientes por "
        f"versiones más ligeras y realistas para una dieta fit (por ejemplo: queso bajo en "
        f"grasa o panela en vez de queso manchego/amarillo, cortes de carne magros, menos "
        f"aceite o mantequilla, versiones light/bajas en grasa de lácteos) manteniendo el "
        f"platillo reconocible, y solo después ajusta el tamaño de las porciones; los "
        f"carbohidratos/grasas pueden variar naturalmente con estos ajustes. Las calorías "
        f"finales deben quedar dentro de un 15% del objetivo indicado.\n"
        f"IMPORTANTE - porciones realistas para UNA sola sentada: las cantidades deben ser "
        f"comibles de una vez por una persona. Ningún ingrediente sólido debe exceder "
        f"~{MAX_REALISTIC_SINGLE_INGREDIENT_G:.0f}g por porción (por ejemplo, evita cosas como "
        f"400g de pechuga de pollo en una sola comida). Cuando el objetivo de proteína de "
        f"{slot_target_protein_g:.0f}g sea alto, NO lo alcances inflando un solo ingrediente: "
        f"REPARTE la proteína entre 2 o más fuentes realistas (por ejemplo, combina la proteína "
        f"principal con una leguminosa, un lácteo bajo en grasa, huevo o semillas) manteniendo "
        f"el platillo reconocible. Es preferible quedar ligeramente por debajo del objetivo de "
        f"proteína de este turno que asignar una porción imposible de comer.\n"
        f"La lista de ingredientes debe estar COMPLETA: incluye TODOS los componentes "
        f"principales del platillo (sin omitir la proteína principal ni los ingredientes base "
        f"listados arriba). Por ejemplo, una 'tinga de pollo' debe incluir el pollo, y una 'sopa "
        f"de tortilla' debe incluir la tortilla y el caldo - nunca devuelvas solo uno o dos "
        f"ingredientes sueltos de un platillo que lleva varios.\n"
        f"El campo 'prep_text' debe contener los pasos de preparación básicos, concretos y en "
        f"orden (no lo dejes vacío ni pongas solo un título): explica brevemente cómo preparar "
        f"el platillo con las cantidades indicadas.\n"
        'Responde como un objeto JSON: {"ingredients": ["<cantidad en g/ml + ingrediente en '
        'español>", ...], "prep_text": "<pasos de preparación adaptados, en español>", '
        '"calories": <float>, "protein_g": <float>, "carbs_g": <float>, "fat_g": <float>}.'
    )
    if retry_feedback:
        user += f"\n\nCorrección requerida respecto al intento anterior: {retry_feedback}"
    return system, user


def _validate_llm_adaptation(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    ingredients = raw.get("ingredients")
    prep_text = raw.get("prep_text")
    if not isinstance(ingredients, list) or not ingredients:
        return None
    if not isinstance(prep_text, str) or not prep_text.strip():
        return None
    try:
        calories = float(raw.get("calories"))
        protein_g = float(raw.get("protein_g"))
        carbs_g = float(raw.get("carbs_g"))
        fat_g = float(raw.get("fat_g"))
    except (TypeError, ValueError):
        return None
    if calories <= 0:
        return None
    return {
        "ingredients": [str(i) for i in ingredients],
        "prep_text": prep_text.strip(),
        "calories": calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
    }


def _ingredients_violate_language_or_units(ingredients: list[str]) -> bool:
    """True if any ingredient line looks like it slipped into English/
    imperial units (oz, cups, tbsp, "large", "diced", ...) despite the
    Spanish/metric directive in `_build_generation_prompt` - observed to
    happen non-deterministically on some slots even though the catalog
    itself is pure Spanish (see module docstring / AI_NOTES.md)."""

    return any(_FORBIDDEN_UNITS_OR_ENGLISH_RE.search(line) for line in ingredients)


def _sum_ingredient_quantities_g_ml(ingredients: list[str]) -> float:
    """Sums the numeric grams/ml already mandated on every ingredient line -
    no new data source, just a sum over data already required by the
    existing prompt directive."""

    return sum(float(match.group(1)) for line in ingredients for match in _INGREDIENT_QUANTITY_RE.finditer(line))


def _ingredients_missing_quantities(ingredients: list[str]) -> bool:
    """True when more than half of the ingredient lines carry no parseable
    "<number>g/ml" quantity at all (per `_INGREDIENT_QUANTITY_RE`) - catches
    the case where the LLM returns a structurally valid response (a non-empty
    list of ingredient strings) but omits quantities entirely, e.g.
    `["filete de pescado blanco", "tortilla de maiz", ...]`. This check is
    independent of `_ingredients_violate_language_or_units` (no English/
    imperial-unit words are involved) and is reused, unchanged, both by
    `_generate_meal`'s per-slot corrective-retry loop and by the R3 step 6b
    judge pass's AC29' safety net (`_validate_judge_edit`). The >50%
    threshold is a simple, cheap heuristic (not perfectly precise)
    deliberately kept lenient enough to tolerate the occasional garnish/
    seasoning line with no explicit quantity."""

    if not ingredients:
        return True
    missing = sum(1 for line in ingredients if not _INGREDIENT_QUANTITY_RE.search(line))
    return missing / len(ingredients) > 0.5


def _ingredients_incomplete(ingredients: list[str], base_ingredient_count: int) -> bool:
    """True when the adapted ingredient list has dropped so many of the base
    recipe's components that it's clearly incomplete - the observed failure
    where, e.g., a 7-ingredient 'Tinga de pollo' came back as just
    `["100g jitomate"]` (missing the chicken itself) or a 6-ingredient 'Sopa
    de tortilla con pollo' as just `["150g pechuga de pollo"]` (missing the
    tortilla, broth, etc.). Nothing else catches this: the list is non-empty
    and its one line even carries a quantity, so `_validate_llm_adaptation`
    and `_ingredients_missing_quantities` both pass.

    Only guards genuinely multi-component recipes (>= 4 base ingredients);
    tiny snacks (1-3 base ingredients, e.g. 'edamame + sal', 'manzana +
    mantequilla de maní') are exempt so a legitimately terse 1-2 line snack
    never triggers a needless retry. For a guarded recipe, requires the
    adapted list to keep at least half (rounded up) of the base component
    count - lenient enough to tolerate reasonable consolidation (a sauce
    folding several base items into one line) while still catching the
    'collapsed to a single ingredient' case. The base count is the catalog
    entry's own `ingredientes_base` length, passed in by `_generate_meal`."""

    if base_ingredient_count < 4:
        return False
    return len(ingredients) < (base_ingredient_count + 1) // 2


def _ingredients_have_unrealistic_portion(ingredients: list[str]) -> bool:
    """True if any single ingredient line carries a solid (grams) quantity
    above `MAX_REALISTIC_SINGLE_INGREDIENT_G` - the deterministic safety net
    for the "400g of chicken in one sitting" class of problem (SPEC.md R3
    portion-realism fix). Grams-only by design (`_INGREDIENT_GRAMS_RE`): a
    large `ml` liquid is not a single-sitting realism problem. Only catches
    the egregious cases; the fuzzy gray zone is left to the per-day judge."""

    return any(
        float(match.group(1)) > MAX_REALISTIC_SINGLE_INGREDIENT_G
        for line in ingredients
        for match in _INGREDIENT_GRAMS_RE.finditer(line)
    )


def _deterministic_adaptation(
    recipe: CatalogRecipe,
    slot_target_kcal: float,
    slot_target_protein_g: float,
) -> dict:
    """Deterministic, code-level repair fallback - guarantees termination
    (mirrors R2's "deterministic repair, never another LLM retry loop"
    convention): scale the catalog's own reference macros by the ratio of
    the slot's target calories to the catalog reference calories, exactly
    the same "scale by ratio, don't hallucinate" reasoning the old pure-RAG
    R3 used for its arithmetic-only composition step. This fallback's
    ingredients (`recipe.ingredientes_base`) intentionally carry no
    quantities - reserved exclusively for the case where no LLM attempt for
    this slot (neither the initial generation nor any corrective retry, nor,
    as of Draft v10, any judge-pass edit) ever produced valid quantities."""

    m = recipe.macros_referencia
    scale = slot_target_kcal / m.calories if m.calories > 0 else 1.0
    return {
        "ingredients": list(recipe.ingredientes_base),
        "prep_text": recipe.prep_basica,
        "calories": slot_target_kcal if m.calories > 0 else m.calories,
        "protein_g": m.protein_g * scale,
        "carbs_g": m.carbs_g * scale,
        "fat_g": m.fat_g * scale,
        "notes": (
            f"Deterministic portion-scale fallback ({scale:.2f}x) applied to catalog reference "
            f"macros for '{recipe.nombre}' - LLM adaptation output was missing/invalid."
        ),
    }


def _detect_adaptation_problems(adapted: dict | None, base_ingredient_count: int = 0) -> dict:
    """Runs the per-slot checks (invalid/unparseable response, language/unit
    violation, missing per-ingredient quantities, per-ingredient portion
    realism, and ingredient-list completeness) against a single already-parsed
    LLM response, so the exact same detection logic can be reused across the
    initial attempt and every corrective retry inside `_generate_meal`'s
    bounded loop instead of being duplicated per attempt. `adapted` is the
    output of `_validate_llm_adaptation` (`None` means the raw response was
    invalid/unparseable); `base_ingredient_count` is the catalog entry's
    `ingredientes_base` length, used by the completeness check (0 means "skip",
    for the callers - like the judge-pass tests - that don't have a base
    recipe in hand).

    The `ingredients_incomplete` check catches the observed failure where the
    LLM drops most of a recipe's components (e.g. a 7-ingredient tinga coming
    back as just `["100g jitomate"]`, missing the chicken) - see
    `_ingredients_incomplete`.

    The `portion_unrealistic` check (R3 portion-realism fix, see AI_NOTES.md) is the
    deterministic safety net for the "single ingredient scaled to an
    unrealistic single-sitting portion" problem (e.g. ~400g of chicken in one
    meal), which arises because a high per-slot protein target poured into a
    mono-protein recipe balloons one ingredient. It only catches egregious
    cases; the fuzzy gray zone is handled post-hoc, per day, by
    `_judge_and_balance_day`.

    This is NOT the retired Draft v9 day-aware portion-balance guardrail
    (`portion_bad`, retired per R3 step 6a) - that compared a grams-per-
    caloric-weight ratio across same-day slots during sequential generation;
    this new check is a purely local, per-ingredient absolute ceiling with no
    cross-slot dependency, so it's compatible with Draft v10's independent
    per-slot generation."""

    if adapted is None:
        return {
            "invalid": True,
            "language_bad": False,
            "quantities_missing": False,
            "portion_unrealistic": False,
            "ingredients_incomplete": False,
        }
    language_bad = _ingredients_violate_language_or_units(adapted["ingredients"])
    quantities_missing = _ingredients_missing_quantities(adapted["ingredients"])
    portion_unrealistic = _ingredients_have_unrealistic_portion(adapted["ingredients"])
    ingredients_incomplete = _ingredients_incomplete(adapted["ingredients"], base_ingredient_count)
    return {
        "invalid": False,
        "language_bad": language_bad,
        "quantities_missing": quantities_missing,
        "portion_unrealistic": portion_unrealistic,
        "ingredients_incomplete": ingredients_incomplete,
    }


def _has_adaptation_problem(problems: dict) -> bool:
    return (
        problems["invalid"]
        or problems["language_bad"]
        or problems["quantities_missing"]
        or problems["portion_unrealistic"]
        or problems["ingredients_incomplete"]
    )


def _build_retry_feedback(problems: dict) -> str:
    """Builds the corrective-retry feedback text for whichever of the
    problems `_detect_adaptation_problems` flagged - reused for every
    corrective retry inside `_generate_meal`'s bounded loop (up to
    `MAX_CORRECTIVE_RETRIES` retries) rather than duplicated per attempt."""

    feedback_parts = []
    if problems["invalid"]:
        feedback_parts.append(
            "tu respuesta anterior no fue un JSON válido o le faltaban campos requeridos. "
            "Responde ÚNICAMENTE con un objeto JSON exacto con esta estructura, con TODOS los "
            'campos presentes: {"ingredients": ["<cantidad en g/ml + ingrediente en español>", '
            '...], "prep_text": "<pasos de preparación en español>", "calories": <float>, '
            '"protein_g": <float>, "carbs_g": <float>, "fat_g": <float>}. Cada ingrediente debe '
            "incluir su cantidad en gramos o mililitros."
        )
    if problems["language_bad"]:
        feedback_parts.append(
            "tu respuesta anterior usó unidades imperiales o palabras en inglés "
            "(por ejemplo: oz, cup/cups, tbsp, tsp, lb, large, diced, chopped). "
            "Reescribe TODOS los ingredientes en español, con cantidades en gramos "
            "o mililitros únicamente."
        )
    if problems["quantities_missing"]:
        feedback_parts.append(
            "a la mayoría de los ingredientes de tu respuesta anterior les faltó una cantidad "
            "numérica. TODOS y cada uno de los ingredientes deben incluir su cantidad en "
            'gramos o mililitros, sin excepción (por ejemplo: "45g pechuga de pollo", "200ml '
            'leche descremada").'
        )
    if problems["portion_unrealistic"]:
        feedback_parts.append(
            "tu respuesta anterior asignó una porción irreal para una sola sentada a un solo "
            f"ingrediente (más de {MAX_REALISTIC_SINGLE_INGREDIENT_G:.0f}g de un mismo alimento "
            "sólido, por ejemplo ~400g de pechuga de pollo). Ningún ingrediente sólido debe "
            f"exceder ~{MAX_REALISTIC_SINGLE_INGREDIENT_G:.0f}g por porción. Para alcanzar el "
            "objetivo de proteína sin una porción gigante, REPARTE la proteína entre 2 o más "
            "fuentes realistas (por ejemplo, combina la proteína principal con una leguminosa, "
            "un lácteo bajo en grasa o huevo) en vez de aumentar un solo ingrediente."
        )
    if problems["ingredients_incomplete"]:
        feedback_parts.append(
            "tu respuesta anterior dejó la lista de ingredientes incompleta: faltan componentes "
            "principales del platillo (por ejemplo, devolver una 'tinga de pollo' sin el pollo, o "
            "una 'sopa de tortilla' solo con el caldo). Incluye TODOS los ingredientes "
            "principales del platillo, sin omitir la proteína principal ni los componentes que "
            "aparecen en los ingredientes base de la receta de referencia, cada uno con su "
            "cantidad en gramos o mililitros."
        )
    return " ".join(feedback_parts)


def _generate_meal(
    llm: ChatModel,
    recipe: CatalogRecipe,
    style_passage: dict | None,
    slot: str,
    day_index: int,
    slot_target_kcal: float,
    slot_target_protein_g: float,
) -> MealResult:
    """R3 step 3c, generated independently per slot (Draft v10 - restores
    Draft v8's model; see R3 step 6a/6b). No same-day context from any other
    slot is passed into or influences this call - the within-day portion-
    balance concern is handled entirely afterward, post-hoc, by
    `_judge_and_balance_day`, once every slot of the day has already been
    generated via this function."""

    # Bounded corrective-retry loop (never an open-ended loop, same "repair
    # not retry" convention as the deterministic fallback below): up to
    # `MAX_CORRECTIVE_RETRIES` corrective retries after the initial attempt
    # (`1 + MAX_CORRECTIVE_RETRIES` LLM calls total per slot at most). The
    # same detection (`_detect_adaptation_problems`) and feedback
    # construction (`_build_retry_feedback`) - totally invalid/unparseable
    # response, language/unit violation, missing per-ingredient quantities -
    # are reused across every attempt rather than duplicated per attempt.
    adapted: dict | None = None
    retry_feedback: str | None = None
    max_attempts = 1 + MAX_CORRECTIVE_RETRIES
    for attempt in range(max_attempts):
        system, user = _build_generation_prompt(
            recipe,
            style_passage,
            slot_target_kcal,
            slot_target_protein_g,
            retry_feedback=retry_feedback,
        )
        try:
            raw = call_llm_json(llm, system, user)
        except LLMOutputParseError:
            raw = None

        candidate = _validate_llm_adaptation(raw)
        problems = _detect_adaptation_problems(candidate, base_ingredient_count=len(recipe.ingredientes_base))
        if problems["invalid"] and attempt == 0:
            logger.warning(
                "meal_planner: initial LLM adaptation for slot=%r day=%d recipe=%r was invalid/"
                "unparseable (raw JSON missing/malformed fields) - triggering a corrective retry "
                "(up to %d total) instead of falling straight to the deterministic fallback.",
                slot,
                day_index,
                recipe.nombre,
                MAX_CORRECTIVE_RETRIES,
            )

        if not _has_adaptation_problem(problems):
            adapted = candidate
            break

        adapted = None  # still bad this attempt - retry (if any attempts remain) or fall back
        if attempt < max_attempts - 1:
            retry_feedback = _build_retry_feedback(problems)

    if adapted is not None:
        notes = (
            f"LLM-adapted from catalog entry '{recipe.nombre}' ({recipe.cuisine}/{recipe.meal_type}) "
            f"toward the {slot} target of ~{slot_target_kcal:.0f} kcal for day {day_index}. "
            "Generated independently of any other same-day slot (Draft v10 - R3 step 6b restores "
            "independent/parallel per-slot generation)."
        )
        if style_passage:
            notes += " Style-influenced by an R5 cookbook passage (flavor/seasoning only)."
    else:
        adapted = _deterministic_adaptation(recipe, slot_target_kcal, slot_target_protein_g)
        notes = adapted.pop("notes")
        notes += " Generated independently of any other same-day slot (Draft v10)."

    ingredients_summary = ", ".join(adapted["ingredients"])[:2000]
    base_ingredients_summary = ", ".join(recipe.ingredientes_base)[:2000]
    prep_text = adapted["prep_text"][:4000]

    meal = MealResult(
        day_index=day_index,
        slot=slot,
        recipe_catalog_nombre=recipe.nombre,
        is_generated=True,
        pinecone_id=style_passage.get("id") if style_passage else None,
        source_cookbook=style_passage.get("source_cookbook") if style_passage else None,
        name=recipe.nombre,
        cuisine=recipe.cuisine,
        base_kcal=recipe.macros_referencia.calories,
        base_protein_g=recipe.macros_referencia.protein_g,
        base_carbs_g=recipe.macros_referencia.carbs_g,
        base_fat_g=recipe.macros_referencia.fat_g,
        nutrition_source="catalog_reference_estimate",
        ingredients_summary=ingredients_summary,
        base_ingredients_summary=base_ingredients_summary,
        prep_text=prep_text,
        adapted_kcal=adapted["calories"],
        adapted_protein_g=adapted["protein_g"],
        adapted_carbs_g=adapted["carbs_g"],
        adapted_fat_g=adapted["fat_g"],
        adaptation_notes=notes,
    )
    return meal


# --- R3 step 6b (SPEC.md Draft v10): post-hoc, per-day LLM-judge ------------


def _build_judge_prompt(
    day_meals: list[MealResult],
    slot_weights: dict[str, float],
) -> tuple[str, str]:
    """Builds the per-day judge review prompt. The judge sees every already-
    generated meal of the day (name, slot, caloric weight, ingredients with
    quantities, calories/protein) and may propose bounded quantity-only
    edits - it is explicitly instructed never to change a recipe's identity,
    ingredients' identity beyond quantity, or preparation text (AC27')."""

    system = (
        "Eres un juez de nutrición que revisa las comidas YA GENERADAS de un día completo de un "
        "plan de alimentación. Tienes DOS funciones: (1) detectar si alguna comida se ve "
        "desproporcionadamente grande o pequeña frente a las demás del mismo día, dado el peso "
        "calórico relativo de cada una; y (2) detectar porciones IRREALES para una sola sentada "
        "- especialmente un solo ingrediente sólido con una cantidad imposible de comer de una "
        f"vez (por ejemplo más de ~{MAX_REALISTIC_SINGLE_INGREDIENT_G:.0f}g de pechuga de pollo, "
        "carne o pescado en una comida). En ambos casos propón un ajuste de cantidades. Para una "
        "porción irreal, reduce la cantidad del ingrediente excesivo a un tamaño realista aunque "
        "eso deje esa comida algo por debajo de su proteína objetivo (es preferible una porción "
        "comible por debajo del objetivo que una porción imposible). NUNCA cambies el nombre de "
        "la receta, el tipo de comida (slot), ni el texto de preparación - solo puedes editar "
        "las cantidades de ingredientes ya presentes y sus calorías/macros resultantes. Responde "
        "ÚNICAMENTE con un objeto JSON, sin texto adicional ni bloques de markdown."
    )
    lines = []
    for meal in day_meals:
        weight = slot_weights.get(meal.slot, 1.0 / len(day_meals))
        protein = meal.adapted_protein_g if meal.adapted_protein_g is not None else 0.0
        lines.append(
            f"- slot: {meal.slot} | receta: {meal.name} | peso calórico relativo del día: "
            f"{weight:.2f} | calorías: {meal.adapted_kcal:.0f} kcal | proteína: {protein:.0f}g | "
            f"ingredientes: {meal.ingredients_summary}"
        )
    user = (
        "Estas son las comidas ya generadas para un día completo:\n"
        + "\n".join(lines)
        + "\n\nEvalúa cada comida en dos aspectos: (1) si su tamaño de porción es consistente "
        "con su peso calórico relativo frente a las demás comidas del día, y (2) si alguna "
        "porción es irreal para una sola sentada, en particular un solo ingrediente sólido con "
        f"más de ~{MAX_REALISTIC_SINGLE_INGREDIENT_G:.0f}g (por ejemplo ~400g de pechuga de "
        "pollo). Si detectas una porción irreal, reduce ese ingrediente a un tamaño realista "
        "(aunque la comida quede algo por debajo de su proteína objetivo). Si ninguna comida "
        "requiere cambios, responde con una lista de ediciones vacía. Cada edición debe mantener "
        "el mismo slot y receta, y ajustar únicamente cantidades/porciones (nunca cambies el "
        "platillo).\n"
        'Responde como un objeto JSON: {"edits": [{"slot": "<slot editado, sin cambios>", '
        '"ingredients": ["<cantidad en g/ml + ingrediente en español>", ...], '
        '"calories": <float>, "protein_g": <float>, "carbs_g": <float>, "fat_g": <float>}, ...]}. '
        'El campo "edits" debe ser una lista vacía si ninguna comida requiere cambios.'
    )
    return system, user


def _validate_judge_edit(raw_edit: Any, current_ingredient_count: int = 0) -> dict | None:
    """Validates a single proposed edit from the judge's `edits` list.
    Returns `None` (edit is discarded) if the edit is structurally
    malformed, references an unparseable macro figure, its ingredients don't
    carry valid, parseable quantities (the AC29' safety net, reusing
    `_ingredients_missing_quantities`), or - critically for the "ingredientes
    incompletos" fix - it DROPS ingredients relative to the meal it's editing.

    The judge is supposed to adjust quantities only (AC27'), so a valid edit
    re-lists the same ingredient set with new amounts and therefore keeps at
    least `current_ingredient_count` lines. Some judge responses instead
    return only the one ingredient they wanted to shrink (e.g. just "150g
    pechuga de pollo"), and since `_apply_judge_edit` overwrites the whole
    `ingredients_summary`, that would silently delete every other ingredient -
    reintroducing the incomplete-list bug that `_generate_meal`'s own
    completeness check already guards against on the generation side. Rejecting
    such an edit retains the meal's last known-complete version, exactly like
    the quantity-less safety net. `current_ingredient_count=0` disables this
    particular guard (for callers/tests without a reference count).

    The judge schema intentionally has no `name`/`prep_text`/
    `recipe_catalog_nombre` field, so there is nothing here for the judge to
    use to rewrite a recipe's identity - only `slot`/`ingredients`/macros are
    ever read from a judge edit."""

    if not isinstance(raw_edit, dict):
        return None
    slot = raw_edit.get("slot")
    ingredients = raw_edit.get("ingredients")
    if not isinstance(slot, str) or not slot.strip():
        return None
    if not isinstance(ingredients, list) or not ingredients or not all(isinstance(i, str) for i in ingredients):
        return None
    try:
        calories = float(raw_edit.get("calories"))
        protein_g = float(raw_edit.get("protein_g"))
        carbs_g = float(raw_edit.get("carbs_g"))
        fat_g = float(raw_edit.get("fat_g"))
    except (TypeError, ValueError):
        return None
    if calories <= 0:
        return None
    # AC29' critical safety net: an edit is only ever valid if it carries
    # parseable quantities - this is what prevents a judge edit from ever
    # replacing an already-quantified meal with a quantity-less one.
    if _ingredients_missing_quantities(ingredients):
        return None
    # Completeness safety net: a quantity-only edit must not drop ingredients
    # from the meal it edits (see docstring) - otherwise the judge silently
    # reintroduces an incomplete ingredient list.
    if len(ingredients) < current_ingredient_count:
        return None
    return {
        "slot": slot,
        "ingredients": [str(i) for i in ingredients],
        "calories": calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
    }


def _apply_judge_edit(meal: MealResult, edit: dict) -> MealResult:
    """Applies a validated judge edit to `meal`, touching only quantities/
    macros - `recipe_catalog_nombre`, `name`, `cuisine`, and every other
    identity/traceability field (AC19/AC27') are preserved unchanged."""

    ingredients_summary = ", ".join(edit["ingredients"])[:2000]
    return meal.model_copy(
        update={
            "ingredients_summary": ingredients_summary,
            "adapted_kcal": edit["calories"],
            "adapted_protein_g": edit["protein_g"],
            "adapted_carbs_g": edit["carbs_g"],
            "adapted_fat_g": edit["fat_g"],
        }
    )


def _judge_and_balance_day(
    llm: ChatModel,
    day_meals: list[MealResult],
    slot_weights: dict[str, float] | None = None,
) -> list[MealResult]:
    """R3 step 6b (SPEC.md Draft v10): post-hoc, per-day judge pass. Receives
    a single day's already-independently-generated `MealResult`s (AC26' -
    exactly one day, never spanning multiple days) and returns the
    (possibly edited) list in the same order/slots.

    Runs up to `MAX_JUDGE_ROUNDS` review-and-correct rounds (AC28') - round 1
    reviews the day as originally generated; round 2 reviews the
    (possibly-edited) result of round 1. After the last round, whatever state
    each meal is in is accepted as final - no further iteration.

    Critical safety net (AC29'): a round's proposed edit for a given meal is
    only ever applied if it is structurally valid AND carries valid,
    parseable quantities (`_validate_judge_edit`, reusing
    `_ingredients_missing_quantities`) - otherwise that specific edit is
    discarded and the meal's last known-valid version (the original R3 step
    3c output, or an earlier round's valid edit) is retained instead. The
    judge can therefore only ever move a meal from "has valid quantities" to
    "has different, still-valid quantities," or leave it unchanged - never
    from "has valid quantities" to "has none.\""""

    if not day_meals:
        return day_meals

    if slot_weights is None:
        slot_weights = {meal.slot: 1.0 / len(day_meals) for meal in day_meals}

    order = [meal.slot for meal in day_meals]
    current: dict[str, MealResult] = {meal.slot: meal for meal in day_meals}
    edits_applied_count: dict[str, int] = {slot: 0 for slot in order}
    safety_net_triggered: dict[str, bool] = {slot: False for slot in order}

    for round_num in range(1, MAX_JUDGE_ROUNDS + 1):
        day_snapshot = [current[slot] for slot in order]
        system, user = _build_judge_prompt(day_snapshot, slot_weights)
        try:
            raw = call_llm_json(llm, system, user)
        except LLMOutputParseError:
            raw = None

        raw_edits = raw.get("edits") if isinstance(raw, dict) else None
        if not isinstance(raw_edits, list):
            continue

        for raw_edit in raw_edits:
            edit_slot = raw_edit.get("slot") if isinstance(raw_edit, dict) else None
            if edit_slot not in current:
                # Unknown/unattributable slot - nothing valid to discard or
                # apply against, so this is simply ignored (not a safety-net
                # trigger, since no known meal's valid quantities are at risk).
                continue
            current_summary = current[edit_slot].ingredients_summary or ""
            current_ingredient_count = len(current_summary.split(", ")) if current_summary else 0
            edit = _validate_judge_edit(raw_edit, current_ingredient_count=current_ingredient_count)
            if edit is None:
                safety_net_triggered[edit_slot] = True
                logger.info(
                    "meal_planner judge pass: round %d proposed an invalid/quantity-less edit for "
                    "slot=%r - discarded, retaining the last known-valid version (AC29').",
                    round_num,
                    edit_slot,
                )
                continue
            current[edit_slot] = _apply_judge_edit(current[edit_slot], edit)
            edits_applied_count[edit_slot] += 1

    final_meals: list[MealResult] = []
    for slot in order:
        meal = current[slot]
        trace = (
            f" Post-hoc per-day judge pass (R3 step 6b) ran for this day ({MAX_JUDGE_ROUNDS} "
            f"review rounds); {edits_applied_count[slot]} edit(s) accepted for this meal."
        )
        if safety_net_triggered[slot]:
            trace += (
                " AC29' safety net triggered at least once: a judge-proposed edit for this meal was "
                "discarded for lacking valid quantities, and the last known-valid version was retained."
            )
        existing_notes = meal.adaptation_notes or ""
        final_meals.append(meal.model_copy(update={"adaptation_notes": existing_notes + trace}))
    return final_meals


def generate_meal_plan(
    goal: GoalData,
    embedder: Embedder | None = None,
    index: VectorIndex | None = None,
    llm: ChatModel | None = None,
    settings: AISettings | None = None,
) -> MealPlanResult:
    """R3 entry point per contracts.py. `embedder`/`index`/`llm` are optional
    injection points (default to real Bedrock/Pinecone clients) so tests can
    supply fakes without touching real cloud credentials. Unlike the old
    pure-RAG design, `embedder`/`index` are now genuinely optional at
    runtime too - style-inspiration retrieval (R3 step 3b) is best-effort.

    Per day: every slot is generated independently (Draft v10 - no same-day
    slot context is passed between slots), then the day's full set of
    already-generated meals goes through the post-hoc judge pass
    (`_judge_and_balance_day`, R3 step 6b) exactly once before moving to the
    next day (AC26'/AC30' - the judge is strictly per-day, never cross-day)."""

    settings = settings or get_settings()
    targets = compute_full_nutrition_targets(
        weight_kg=goal.current_weight_kg,
        height_cm=goal.height_cm,
        age=goal.age,
        sex=goal.sex,
        activity_level=goal.activity_level,
        goal_type=goal.goal_type,
    )

    catalog = load_catalog()
    llm = llm or get_chat_model(settings)
    embedder, index = _resolve_style_clients(settings, embedder, index)

    normalized_prefs: list[str] = []
    for pref in goal.cuisine_preferences:
        mapped = normalize_cuisine_preference(pref)
        if mapped and mapped not in normalized_prefs:
            normalized_prefs.append(mapped)

    day_cuisine = _day_cuisine_assignment(normalized_prefs, goal.meal_days)
    slots = _meal_slots_for_goal(goal.wants_snack)
    slot_weights = dict(slots)
    target_kcal_per_day = targets["computed_target_kcal"]
    target_protein_per_day = targets["computed_protein_target_g"]

    style_cache: dict[str, dict | None] = {}
    meals: list[MealResult] = []
    for day in range(1, goal.meal_days + 1):
        cuisine_bias = day_cuisine[day]
        # Draft v10 (R3 step 6/6a/6b): each of this day's slots is generated
        # independently - no slot sees any other same-day slot's output.
        day_meals: list[MealResult] = []
        for meal_type, weight in slots:
            try:
                recipe = select_recipe(catalog, meal_type, cuisine_bias, pick_index=day - 1)
            except RecipeCatalogExhaustedError as exc:
                raise MealPlanGenerationError(str(exc)) from exc

            slot_target_kcal = target_kcal_per_day * weight
            slot_target_protein = target_protein_per_day * weight

            style_passage = None
            if embedder is not None and index is not None:
                if recipe.cuisine not in style_cache:
                    style_cache[recipe.cuisine] = _retrieve_style_passage(
                        index, settings.pinecone_recipe_namespace, embedder, recipe.cuisine
                    )
                style_passage = style_cache[recipe.cuisine]

            meal = _generate_meal(
                llm=llm,
                recipe=recipe,
                style_passage=style_passage,
                slot=meal_type,
                day_index=day,
                slot_target_kcal=slot_target_kcal,
                slot_target_protein_g=slot_target_protein,
            )
            day_meals.append(meal)

        # R3 step 6b: post-hoc, per-day judge pass, exactly once per day,
        # after all of this day's slots were generated independently above.
        day_meals = _judge_and_balance_day(llm, day_meals, slot_weights)
        meals.extend(day_meals)

    return MealPlanResult(
        days_count=goal.meal_days,
        computed_tdee_kcal=targets["computed_tdee_kcal"],
        computed_target_kcal=targets["computed_target_kcal"],
        computed_protein_target_g=targets["computed_protein_target_g"],
        target_protein_g_per_day=targets["computed_protein_target_g"],
        meals=meals,
    )
