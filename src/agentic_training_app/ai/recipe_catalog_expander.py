"""LLM-assisted mechanisms to grow and refine `catalogo_recetas_base.yaml`,
rather than only ever hand-editing the YAML file directly:

  - `add_recipes_to_catalog`: adds NEW entries from a list of dish names
    (e.g. "add 'pozole' and 'ramen tonkotsu' to the catalog").
  - `tune_recipes_in_catalog`: revises EXISTING entries with a fitness-
    oriented "nutritionist pass" (e.g. "make these boiled/grilled instead of
    fried, adjust portions") - persisted onto the catalog entry itself, as
    opposed to `meal_planner.py`'s R3 step 3c per-slot LLM adaptation, which
    already nudges toward lighter substitutions but only ephemerally, fresh
    on every meal-plan request, never written back to the catalog.

Both call one Bedrock chat call per recipe to fill in/revise the same fields
`ai-engineer` already curates by hand for every catalog entry (`ingredientes_
base`, `prep_basica`, `macros_referencia`, plus `meal_type`/`cuisine` for new
entries) - the exact same manual-estimation method documented at the top of
the YAML file, just LLM-assisted instead of done by hand. Validated against
`CatalogRecipe` (`recipe_catalog.py`) before ever touching the on-disk file -
an entry that fails validation (even after one corrective retry) is reported
as a per-recipe failure, never silently skipped or fabricated with
placeholder data, mirroring `meal_planner.py`'s "fail loud on structural
problems" convention.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from agentic_training_app.ai.llm import ChatModel, LLMOutputParseError, call_llm_json, get_chat_model
from agentic_training_app.ai.recipe_catalog import (
    CUISINES,
    MEAL_TYPES,
    CatalogRecipe,
    MacrosReferencia,
    RecipeNotFoundError,
    append_recipes,
    load_catalog,
    replace_recipe_block,
)
from agentic_training_app.ai.settings import AISettings, get_settings

MAX_GENERATION_RETRIES = 1


class RecipeGenerationError(ValueError):
    """Raised (per dish) when the LLM never produced a valid `CatalogRecipe`
    for that dish name, even after `MAX_GENERATION_RETRIES` corrective
    retries. Callers should report this per-dish rather than aborting the
    whole batch - one bad dish name/LLM hiccup shouldn't block the others."""


def _build_prompt(dish_name: str, retry_feedback: str | None) -> tuple[str, str]:
    system = (
        "Eres un asistente culinario y de nutrición que redacta entradas para un catálogo de "
        "recetas curado. Responde ÚNICAMENTE con un objeto JSON, sin texto adicional ni bloques "
        "de markdown. Todo el contenido en texto debe estar en español."
    )
    user = (
        f"Redacta una entrada de catálogo para el platillo '{dish_name}'.\n"
        f"'meal_type' debe ser exactamente uno de: {list(MEAL_TYPES)}.\n"
        f"'cuisine' debe ser exactamente uno de: {list(CUISINES)} (el que mejor describa el "
        "origen/estilo del platillo).\n"
        "'ingredientes_base' es una lista de ingredientes principales SIN cantidades (las "
        "cantidades se agregan después, por platillo/porción, en otro paso).\n"
        "'prep_basica' es un resumen breve (1-3 oraciones) de la preparación, no una receta "
        "paso a paso completa.\n"
        "'macros_referencia' son macros ESTIMADAS por porción ({'calories', 'protein_g', "
        "'carbs_g', 'fat_g'}), usando ~4 kcal/g para proteína/carbohidrato y ~9 kcal/g para "
        "grasa, comparado contra rangos típicos para platillos similares, redondeadas a la "
        "unidad de 5 más cercana.\n"
        'Responde como un objeto JSON: {"nombre": "<nombre del platillo en español>", '
        '"meal_type": "<uno de los valores permitidos>", "cuisine": "<uno de los valores '
        'permitidos>", "ingredientes_base": ["<ingrediente>", ...], "prep_basica": "<resumen>", '
        '"macros_referencia": {"calories": <float>, "protein_g": <float>, "carbs_g": <float>, '
        '"fat_g": <float>}}.'
    )
    if retry_feedback:
        user += f"\n\nCorrección requerida respecto al intento anterior: {retry_feedback}"
    return system, user


def _validation_feedback(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return (
            "tu respuesta anterior no cumplió el esquema requerido "
            f"({exc.error_count()} error(es)): {exc}. Responde con TODOS los campos presentes y "
            f"con 'meal_type'/'cuisine' tomados EXACTAMENTE de las listas permitidas."
        )
    if isinstance(exc, ValueError):
        return f"tu respuesta anterior fue inválida: {exc}."
    return (
        "tu respuesta anterior no fue un JSON válido. Responde ÚNICAMENTE con el objeto JSON "
        "exacto solicitado, sin texto adicional ni bloques de markdown."
    )


def generate_recipe_entry(dish_name: str, llm: ChatModel) -> CatalogRecipe:
    """Generates a single validated `CatalogRecipe` for `dish_name`. Retries
    once (bounded, never an open-ended loop - same convention as
    `meal_planner.py`'s corrective retries) on either a JSON parse failure or
    a `CatalogRecipe` validation failure, then raises `RecipeGenerationError`."""

    retry_feedback: str | None = None
    last_error: Exception | None = None
    for attempt in range(1 + MAX_GENERATION_RETRIES):
        system, user = _build_prompt(dish_name, retry_feedback)
        try:
            raw: Any = call_llm_json(llm, system, user)
            if not isinstance(raw, dict):
                raise LLMOutputParseError(f"expected a JSON object, got: {raw!r}")
            # `CatalogRecipe.meal_type`/`cuisine` are plain `str` fields (no
            # enum/Literal constraint - the hand-curated YAML never needed
            # one), so pydantic validation alone would silently accept an
            # out-of-vocabulary value here (e.g. "brunch") that would then
            # never be selected by `select_recipe`/`filter_catalog` (SPEC.md's
            # 4 fixed meal_type/cuisine values) - checked explicitly so it
            # triggers the same corrective-retry path as any other schema
            # violation instead of silently persisting a dead entry.
            if raw.get("meal_type") not in MEAL_TYPES:
                raise ValueError(f"meal_type must be one of {list(MEAL_TYPES)}, got {raw.get('meal_type')!r}")
            if raw.get("cuisine") not in CUISINES:
                raise ValueError(f"cuisine must be one of {list(CUISINES)}, got {raw.get('cuisine')!r}")
            return CatalogRecipe(**raw)
        except (LLMOutputParseError, ValidationError, TypeError, ValueError) as exc:
            last_error = exc
            retry_feedback = _validation_feedback(exc)

    raise RecipeGenerationError(
        f"could not generate a valid catalog entry for dish_name={dish_name!r} after "
        f"{1 + MAX_GENERATION_RETRIES} attempt(s): {last_error}"
    ) from last_error


def add_recipes_to_catalog(
    dish_names: list[str],
    llm: ChatModel | None = None,
    settings: AISettings | None = None,
) -> tuple[list[CatalogRecipe], dict[str, str]]:
    """Generates one `CatalogRecipe` per entry in `dish_names` and appends
    every successfully-generated one to the on-disk catalog in a single
    `append_recipes` write. Returns `(added, failures)` where `failures` maps
    a dish name to its error message - a failure for one dish never prevents
    the others in the same batch from being generated and persisted."""

    settings = settings or get_settings()
    llm = llm or get_chat_model(settings)

    added: list[CatalogRecipe] = []
    failures: dict[str, str] = {}
    for dish_name in dish_names:
        try:
            added.append(generate_recipe_entry(dish_name, llm))
        except RecipeGenerationError as exc:
            failures[dish_name] = str(exc)

    if added:
        append_recipes(added)

    return added, failures


# --- Catalog tuning ("nutritionist pass" on existing entries) ---------------
#
# Distinct from R3 step 3c's per-slot LLM adaptation in `meal_planner.py`:
# that one already nudges each *generated* meal toward lighter substitutions,
# but it's ephemeral - applied fresh on every meal-plan request, never
# written back, so an unhealthy base entry (e.g. "freír" in `prep_basica`)
# keeps needing the same in-the-moment correction forever. This tuning flow
# instead persists a "nutritionist" pass onto the catalog *entry* itself
# (e.g. boiled/grilled instead of fried, less oil/sugar, adjusted portions)
# so every future generation already starts from the improved base.


def _build_tune_prompt(recipe: CatalogRecipe, retry_feedback: str | None) -> tuple[str, str]:
    system = (
        "Eres un nutriólogo que revisa entradas YA EXISTENTES de un catálogo de recetas para "
        "hacerlas más aptas para una dieta fitness. Responde ÚNICAMENTE con un objeto JSON, sin "
        "texto adicional ni bloques de markdown. Todo el contenido en texto debe estar en "
        "español."
    )
    user = (
        f"Receta actual del catálogo: '{recipe.nombre}' ({recipe.cuisine}, {recipe.meal_type}).\n"
        f"Ingredientes base actuales: {recipe.ingredientes_base}\n"
        f"Preparación actual: {recipe.prep_basica}\n"
        f"Macros de referencia actuales por porción: {recipe.macros_referencia.model_dump()}\n\n"
        "Revisa y ajusta ÚNICAMENTE `ingredientes_base`, `prep_basica` y `macros_referencia` "
        "para hacer el platillo más apto para una dieta fitness: preferir métodos de cocción "
        "hervidos/asados/al horno/a la plancha en vez de fritos o capeados, reducir aceites, "
        "azúcares añadidos y grasas donde sea razonable, sustituir ingredientes por versiones "
        "más ligeras cuando exista una opción equivalente reconocible (p. ej. queso panela en "
        "vez de queso amarillo, cortes magros de carne), y ajustar proporciones si conviene. NO "
        "cambies la identidad del platillo (nunca inventes un platillo distinto) y NO incluyas "
        "`nombre`, `meal_type` ni `cuisine` en tu respuesta - esos campos no cambian. Si la "
        "receta ya es razonablemente fitness tal como está, puedes devolver los mismos valores "
        "sin cambios.\n"
        'Responde como un objeto JSON: {"ingredientes_base": ["<ingrediente>", ...], '
        '"prep_basica": "<preparación ajustada>", "macros_referencia": {"calories": <float>, '
        '"protein_g": <float>, "carbs_g": <float>, "fat_g": <float>}}.'
    )
    if retry_feedback:
        user += f"\n\nCorrección requerida respecto al intento anterior: {retry_feedback}"
    return system, user


def _validate_tune_response(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    ingredientes_base = raw.get("ingredientes_base")
    prep_basica = raw.get("prep_basica")
    macros = raw.get("macros_referencia")
    if not isinstance(ingredientes_base, list) or not ingredientes_base:
        return None
    if not all(isinstance(i, str) for i in ingredientes_base):
        return None
    if not isinstance(prep_basica, str) or not prep_basica.strip():
        return None
    if not isinstance(macros, dict):
        return None
    try:
        macros_referencia = MacrosReferencia(**macros)
    except ValidationError:
        return None
    if macros_referencia.calories <= 0:
        return None
    return {
        "ingredientes_base": [str(i) for i in ingredientes_base],
        "prep_basica": prep_basica.strip(),
        "macros_referencia": macros_referencia,
    }


def tune_recipe_entry(recipe: CatalogRecipe, llm: ChatModel) -> CatalogRecipe:
    """Generates a fitness-tuned revision of `recipe`'s `ingredientes_base`/
    `prep_basica`/`macros_referencia`. `nombre`/`meal_type`/`cuisine` are
    always taken from the original `recipe`, never from the LLM response -
    the prompt already asks it not to touch them, but this is the hard
    guarantee (mirrors `meal_planner.py`'s judge-pass safety net: the LLM can
    only ever edit quantities/prep, never a recipe's identity). Retries once
    (bounded) on an invalid/unparseable response, then raises
    `RecipeGenerationError`."""

    retry_feedback: str | None = None
    last_error: Exception | None = None
    for _attempt in range(1 + MAX_GENERATION_RETRIES):
        system, user = _build_tune_prompt(recipe, retry_feedback)
        try:
            raw = call_llm_json(llm, system, user)
        except LLMOutputParseError as exc:
            last_error = exc
            retry_feedback = _validation_feedback(exc)
            continue

        validated = _validate_tune_response(raw)
        if validated is None:
            last_error = ValueError(f"tuned response failed validation: {raw!r}")
            retry_feedback = (
                "tu respuesta anterior no cumplió el esquema requerido - responde con TODOS los "
                'campos presentes: {"ingredientes_base": ["<ingrediente>", ...], "prep_basica": '
                '"<preparación>", "macros_referencia": {"calories": <float>, "protein_g": '
                '<float>, "carbs_g": <float>, "fat_g": <float>}}.'
            )
            continue

        return CatalogRecipe(
            nombre=recipe.nombre,
            meal_type=recipe.meal_type,
            cuisine=recipe.cuisine,
            ingredientes_base=validated["ingredientes_base"],
            prep_basica=validated["prep_basica"],
            macros_referencia=validated["macros_referencia"],
        )

    raise RecipeGenerationError(
        f"could not generate a valid tuned entry for nombre={recipe.nombre!r} after "
        f"{1 + MAX_GENERATION_RETRIES} attempt(s): {last_error}"
    ) from last_error


def tune_recipes_in_catalog(
    nombres: list[str] | None = None,
    llm: ChatModel | None = None,
    settings: AISettings | None = None,
) -> tuple[list[CatalogRecipe], dict[str, str]]:
    """Runs the fitness-tuning pass over either a specific list of existing
    catalog entries (`nombres`) or, if `nombres` is `None`, every entry in
    the catalog. Each successfully-tuned entry is persisted immediately (via
    `replace_recipe_block`) as soon as it's generated - a failure partway
    through a large batch still keeps every already-tuned entry's edits.
    Returns `(tuned, failures)`, `failures` mapping a `nombre` to its error
    (unknown name, or `RecipeGenerationError` after retries) - one bad name
    never blocks the rest of the batch."""

    settings = settings or get_settings()
    llm = llm or get_chat_model(settings)

    catalog = load_catalog()
    failures: dict[str, str] = {}
    if nombres is None:
        targets = list(catalog)
    else:
        by_nombre = {r.nombre: r for r in catalog}
        targets = []
        for nombre in nombres:
            if nombre in by_nombre:
                targets.append(by_nombre[nombre])
            else:
                failures[nombre] = f"no catalog entry named {nombre!r} found"

    tuned: list[CatalogRecipe] = []
    for recipe in targets:
        try:
            tuned_entry = tune_recipe_entry(recipe, llm)
        except RecipeGenerationError as exc:
            failures[recipe.nombre] = str(exc)
            continue
        try:
            replace_recipe_block(recipe.nombre, tuned_entry)
        except RecipeNotFoundError as exc:
            failures[recipe.nombre] = str(exc)
            continue
        tuned.append(tuned_entry)

    return tuned, failures
