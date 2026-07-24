"""Shared interface contract between backend-developer and ai-engineer.

This module is the fixed boundary described in ARCHITECTURE.md: backend-developer
owns persistence (SQLModel tables, FastAPI routes) and calls into ai-engineer's R2
(workout agent) and R3/R5 (meal RAG + ingestion) entry points using only the types
defined here. Neither side should reach into the other's modules directly.

Do not add persistence-only fields (id, user_id, created_at, ...) here - those
belong on backend-developer's SQLModel tables. This module only carries what
crosses the boundary.
"""

from datetime import date
from enum import Enum

from pydantic import BaseModel


class GoalType(str, Enum):
    lose_weight = "lose_weight"
    gain_muscle = "gain_muscle"
    recomposition = "recomposition"


class EquipmentLevel(str, Enum):
    """Ordinal, ascending: casa < gym_basico < gym_completo. Verbatim match to the
    exercise catalog's `equipo_minimo` vocabulary (see catalogo_ejercicios.yaml)."""

    casa = "casa"
    gym_basico = "gym_basico"
    gym_completo = "gym_completo"


class ExperienceLevel(str, Enum):
    """Ordinal, ascending: principiante < intermedio < avanzado. Verbatim match to
    the exercise catalog's `nivel_minimo` vocabulary."""

    principiante = "principiante"
    intermedio = "intermedio"
    avanzado = "avanzado"


class SessionDuration(int, Enum):
    thirty = 30
    sixty = 60
    ninety = 90
    one_twenty = 120


class Sex(str, Enum):
    male = "male"
    female = "female"


class ActivityLevel(str, Enum):
    sedentary = "sedentary"
    light = "light"
    moderate = "moderate"
    active = "active"
    very_active = "very_active"


class GoalData(BaseModel):
    """Input contract: everything ai-engineer's R2/R3 entry points need, mirroring
    the persisted Goal row's fields (ARCHITECTURE.md Section 3.2) minus
    persistence-only fields. `deadline`/`timeframe_weeks` are informational only
    (SPEC.md R1) - ai-engineer must not use them in any calculation."""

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


class WorkoutExerciseResult(BaseModel):
    """One assigned exercise within a WorkoutPlan, as produced by the R2 agent."""

    day_index: int  # 1..days_count
    order_in_day: int
    exercise_nombre: str  # must match an entry's `nombre` in catalogo_ejercicios.yaml verbatim
    sets: int
    reps: str  # a range or scheme (e.g. "8-12", "AMRAP"), not always a plain int
    rest_seconds: int
    notes: str | None = None


class EvidenceCitation(BaseModel):
    """A scientific-evidence source that informed R2's programming decisions
    (rep ranges, rest, weekly split). Surfaced on `WorkoutPlanResult` so the
    plan carries visible backing for *why* its parameters were chosen. Derived
    from the curated `config/evidencia_entrenamiento.yaml` corpus - never
    free-text invented by the LLM."""

    id: str
    dimension: str  # which knob it informed: "reps_rest" | "split"
    afirmacion: str  # the evidence claim, in plain language
    titulo: str
    autores: str | None = None
    anio: int | None = None
    fuente: str | None = None
    doi: str | None = None


class WorkoutPlanResult(BaseModel):
    """Output of `run_workout_agent`. `days_count` must equal
    GoalData.days_per_week_available (AC2). `evidence_sources` lists the
    curated scientific-evidence cards that informed this plan's rep/rest (and,
    later, split) decisions - may be empty if no card matched or the evidence
    corpus was unavailable (best-effort enrichment, never a hard dependency;
    the deterministic `GOAL_TYPE_SCHEME` fallback still applies)."""

    days_count: int
    exercises: list[WorkoutExerciseResult]
    evidence_sources: list[EvidenceCitation] = []


class MealResult(BaseModel):
    """One meal slot within a MealPlan, as produced by R3's catalog-driven
    generation (SPEC.md Draft v8, R3 step 3 / AC19). `recipe_catalog_nombre` is
    the mandatory reference to the `catalogo_recetas_base.yaml` entry this recipe
    was generated/adapted from - the exclusive source of which recipe is served.
    `is_generated` confirms this is LLM-adapted content, not a verbatim catalog
    copy. `pinecone_id`/`source_cookbook` are optional, style-inspiration-only
    references to R5's ingested corpus (R3 step 3b) - their absence must never
    fail AC19; R5 never determines recipe selection or macros."""

    day_index: int  # 1..days_count
    slot: str  # e.g. "breakfast" / "lunch" / "dinner" / "snack"
    recipe_catalog_nombre: str
    is_generated: bool
    pinecone_id: str | None = None
    source_cookbook: str | None = None
    name: str
    cuisine: str
    base_kcal: float
    base_protein_g: float | None = None
    base_carbs_g: float | None = None
    base_fat_g: float | None = None
    nutrition_source: str  # e.g. "llm_estimated" / "nutrition_db_lookup"
    # The concrete, per-slot ADAPTED ingredient list (with quantities). Varies
    # per day/slot even for the same base catalog recipe, so backend-developer
    # persists it on the per-slot `Meal` row, NOT the deduped `Recipe` row.
    ingredients_summary: str | None = None
    # The base catalog recipe's ingredient list (no quantities), stable across
    # every serving of the same recipe - persisted on the shared `Recipe` row.
    base_ingredients_summary: str | None = None
    # Concrete, per-slot preparation steps produced by R3 step 3c (the LLM's
    # `prep_text`, or the catalog's `prep_basica` on the deterministic
    # fallback). Per-slot, so persisted on `Meal`.
    prep_text: str | None = None
    adapted_kcal: float
    adapted_protein_g: float | None = None
    adapted_carbs_g: float | None = None
    adapted_fat_g: float | None = None
    adaptation_notes: str | None = None


class MealPlanResult(BaseModel):
    """Output of `generate_meal_plan`. `days_count` must equal GoalData.meal_days
    (AC10). The three `computed_*`/`target_*` fields are the locked R3 formula
    results (Mifflin-St Jeor + activity multiplier + goal_type adjustment;
    2.0 g/kg protein target uniform across all goal_types) - ai-engineer computes
    these, backend-developer persists them onto Goal/MealPlan for AC8/AC9
    auditability."""

    days_count: int
    computed_tdee_kcal: float
    computed_target_kcal: float
    computed_protein_target_g: float
    target_protein_g_per_day: float
    meals: list[MealResult]
