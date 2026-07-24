"""Pydantic request/response schemas for the `/goals` API surface.

Kept separate from the SQLModel table models (ARCHITECTURE.md Section 6) so
the write shape (`GoalCreate`, strict/`extra="forbid"`) and read shapes
(`GoalRead`/`WorkoutPlanRead`/`MealPlanRead`, permissive/nested) can evolve
independently.
"""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_training_app.models.goal import (
    ActivityLevel,
    EquipmentLevel,
    ExperienceLevel,
    GoalType,
    Sex,
    SessionDuration,
)


# --- Recipe catalog expansion (POST /recipe-catalog) -------------------------


class RecipeCatalogAddRequest(BaseModel):
    """POST /recipe-catalog request body: one or more dish names to generate
    and append to `catalogo_recetas_base.yaml` (SPEC.md's catalog-growth
    mechanism, ai-engineer-generated per name)."""

    model_config = ConfigDict(extra="forbid")

    dish_names: list[str] = Field(min_length=1)


class CatalogRecipeRead(BaseModel):
    """A single generated-and-persisted catalog entry, per
    `recipe_catalog.CatalogRecipe`."""

    nombre: str
    meal_type: str
    cuisine: str
    ingredientes_base: list[str]
    prep_basica: str
    macros_referencia: dict[str, float]


class RecipeCatalogAddResponse(BaseModel):
    """Reports both the successfully-added entries and any per-dish failures
    (e.g. an unparseable/invalid LLM response for one dish name) - a failure
    for one dish never blocks the others in the same request from being
    added."""

    added: list[CatalogRecipeRead]
    failed: dict[str, str]


# --- Recipe catalog tuning (POST /recipe-catalog/tune) -----------------------


class RecipeCatalogTuneRequest(BaseModel):
    """POST /recipe-catalog/tune request body: either a specific list of
    existing catalog entries to tune (`nombres`), or `all=true` to run the
    fitness-tuning pass over the entire catalog. Exactly one of the two must
    be given - `all=true` is a deliberately explicit opt-in (rather than
    `nombres` defaulting to "everything" when omitted) since tuning the whole
    ~50-entry catalog means one Bedrock call per entry."""

    model_config = ConfigDict(extra="forbid")

    nombres: list[str] | None = None
    all: bool = False

    @model_validator(mode="after")
    def _check_exactly_one_target(self) -> "RecipeCatalogTuneRequest":
        if self.all and self.nombres:
            raise ValueError("specify either 'nombres' or 'all', not both")
        if not self.all and not self.nombres:
            raise ValueError("must specify a non-empty 'nombres' list, or 'all': true")
        return self


class RecipeCatalogTuneResponse(BaseModel):
    """Reports both the successfully-tuned entries and any per-recipe
    failures (unknown `nombre`, or an unparseable/invalid LLM response) - a
    failure for one recipe never blocks the others in the same request."""

    tuned: list[CatalogRecipeRead]
    failed: dict[str, str]


class GoalCreate(BaseModel):
    """POST /goals request body. All R1 fields required except
    `deadline`/`timeframe_weeks` (informational only, per SPEC.md R1/
    ARCHITECTURE.md 3.2). `extra="forbid"` so a stray `target_amount` (AC14)
    or any other unknown field causes a clean 422 rather than being silently
    accepted."""

    model_config = ConfigDict(extra="forbid")

    goal_type: GoalType
    deadline: date | None = None
    timeframe_weeks: int | None = None
    days_per_week_available: int = Field(ge=1, le=7)
    session_duration_minutes: SessionDuration
    equipment_available: EquipmentLevel
    experience_level: ExperienceLevel
    meal_days: int = Field(ge=1, le=7)
    wants_snack: bool
    cuisine_preferences: list[str]

    current_weight_kg: float = Field(gt=0)
    height_cm: float = Field(gt=0)
    age: int = Field(gt=0)
    sex: Sex
    activity_level: ActivityLevel


# --- Read schemas -----------------------------------------------------------


class ExerciseRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    nombre: str
    grupo_muscular: str
    patron_movimiento: str
    equipo_minimo: EquipmentLevel
    nivel_minimo: ExperienceLevel


class WorkoutPlanExerciseRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    day_index: int
    order_in_day: int
    sets: int
    reps: str
    rest_seconds: int
    notes: str | None = None
    exercise: ExerciseRead


class EvidenceCitationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    dimension: str
    afirmacion: str
    titulo: str
    autores: str | None = None
    anio: int | None = None
    fuente: str | None = None
    doi: str | None = None


class WorkoutPlanRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    goal_id: int
    created_at: datetime
    days_count: int
    # Scientific-evidence sources backing this plan's reps/rest (and, later,
    # split) decisions. Empty when no curated evidence card matched the Goal.
    evidence_sources: list[EvidenceCitationRead] = []
    exercises: list[WorkoutPlanExerciseRead]


class RecipeRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    pinecone_id: str | None = None
    source_cookbook: str | None = None
    name: str
    cuisine: str
    base_kcal: float
    base_protein_g: float | None = None
    base_carbs_g: float | None = None
    base_fat_g: float | None = None
    nutrition_source: str
    ingredients_summary: str | None = None


class MealRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    day_index: int
    slot: str
    recipe_catalog_nombre: str
    is_generated: bool
    adapted_kcal: float
    adapted_protein_g: float | None = None
    adapted_carbs_g: float | None = None
    adapted_fat_g: float | None = None
    # Per-slot adapted, quantified ingredient list + preparation steps (from
    # the Meal row). `recipe.ingredients_summary` below is the base catalog
    # list; these are this specific serving's concrete values.
    ingredients_summary: str | None = None
    prep_text: str | None = None
    adaptation_notes: str | None = None
    recipe: RecipeRead


class MealPlanRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    goal_id: int
    created_at: datetime
    days_count: int
    target_kcal_per_day: float
    target_protein_g_per_day: float | None = None
    meals: list[MealRead]


class GoalRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    goal_type: GoalType
    deadline: date | None = None
    timeframe_weeks: int | None = None
    days_per_week_available: int
    session_duration_minutes: SessionDuration
    equipment_available: EquipmentLevel
    experience_level: ExperienceLevel
    meal_days: int
    wants_snack: bool
    cuisine_preferences: list[str]
    current_weight_kg: float
    height_cm: float
    age: int
    sex: Sex
    activity_level: ActivityLevel
    computed_tdee_kcal: float | None = None
    computed_target_kcal: float | None = None
    computed_protein_target_g: float | None = None

    workout_plan: WorkoutPlanRead | None = None
    meal_plan: MealPlanRead | None = None
