"""FastAPI router for growing and tuning the recipe catalog
(`catalogo_recetas_base.yaml`) via ai-engineer's `recipe_catalog_expander`.

Same lazy-import-in-a-dependency-provider pattern as `goals.py`'s
`get_workout_agent_fn`/`get_meal_planner_fn`, for the same two reasons: this
router (and the app) stays importable/testable without Bedrock credentials
configured, and tests can override the dependency with a fake.
"""

from collections.abc import Callable

from fastapi import APIRouter, Depends

from agentic_training_app.api.schemas import (
    RecipeCatalogAddRequest,
    RecipeCatalogAddResponse,
    RecipeCatalogTuneRequest,
    RecipeCatalogTuneResponse,
)
from agentic_training_app.ai.recipe_catalog import CatalogRecipe

router = APIRouter(tags=["recipe-catalog"])


def get_add_recipes_fn() -> Callable[[list[str]], tuple[list[CatalogRecipe], dict[str, str]]]:
    """Resolves to ai-engineer's `add_recipes_to_catalog`. Imported lazily so
    this module doesn't hard-fail to import before Bedrock credentials/deps
    are available. Override via `app.dependency_overrides` in tests."""
    from agentic_training_app.ai.recipe_catalog_expander import add_recipes_to_catalog

    return add_recipes_to_catalog


def get_tune_recipes_fn() -> Callable[
    [list[str] | None], tuple[list[CatalogRecipe], dict[str, str]]
]:
    """Resolves to ai-engineer's `tune_recipes_in_catalog`. Same lazy-import
    reasoning as `get_add_recipes_fn`."""
    from agentic_training_app.ai.recipe_catalog_expander import tune_recipes_in_catalog

    return tune_recipes_in_catalog


@router.post("/recipe-catalog", response_model=RecipeCatalogAddResponse, status_code=201)
def add_recipes(
    payload: RecipeCatalogAddRequest,
    add_recipes_to_catalog: Callable[
        [list[str]], tuple[list[CatalogRecipe], dict[str, str]]
    ] = Depends(get_add_recipes_fn),
) -> RecipeCatalogAddResponse:
    """Generates and appends one catalog entry per requested dish name.
    Always returns 201 even if some (or all) dish names failed to generate -
    `failed` reports those by name/error rather than the whole request
    failing for one bad dish (there is no single all-or-nothing outcome to
    reflect in the status code)."""

    added, failed = add_recipes_to_catalog(payload.dish_names)
    return RecipeCatalogAddResponse(
        added=[recipe.model_dump() for recipe in added],
        failed=failed,
    )


@router.post("/recipe-catalog/tune", response_model=RecipeCatalogTuneResponse, status_code=200)
def tune_recipes(
    payload: RecipeCatalogTuneRequest,
    tune_recipes_in_catalog: Callable[
        [list[str] | None], tuple[list[CatalogRecipe], dict[str, str]]
    ] = Depends(get_tune_recipes_fn),
) -> RecipeCatalogTuneResponse:
    """Runs the fitness-tuning ("nutritionist") pass over either the
    requested `nombres` or, if `all=true`, the entire catalog - see
    `recipe_catalog_expander.tune_recipes_in_catalog`'s docstring. Always
    returns 200 even if some (or all) recipes failed to tune - `failed`
    reports those by `nombre`/error."""

    nombres = None if payload.all else payload.nombres
    tuned, failed = tune_recipes_in_catalog(nombres)
    return RecipeCatalogTuneResponse(
        tuned=[recipe.model_dump() for recipe in tuned],
        failed=failed,
    )
