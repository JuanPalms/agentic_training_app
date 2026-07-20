"""Pydantic request/response schemas for the `/goals` API surface.

Kept separate from the SQLModel table models (ARCHITECTURE.md Section 6) so
the write shape (`GoalCreate`, strict/`extra="forbid"`) and read shapes
(`GoalRead`/`WorkoutPlanRead`/`MealPlanRead`, permissive/nested) can evolve
independently.
"""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field

from agentic_training_app.models.goal import (
    ActivityLevel,
    EquipmentLevel,
    ExperienceLevel,
    GoalType,
    Sex,
    SessionDuration,
)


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


class WorkoutPlanRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    goal_id: int
    created_at: datetime
    days_count: int
    exercises: list[WorkoutPlanExerciseRead]


class RecipeRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    pinecone_id: str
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
    adapted_kcal: float
    adapted_protein_g: float | None = None
    adapted_carbs_g: float | None = None
    adapted_fat_g: float | None = None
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
