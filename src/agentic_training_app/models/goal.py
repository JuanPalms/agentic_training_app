"""Goal SQLModel table and its enums, per ARCHITECTURE.md Section 3.2 verbatim.

These enums mirror (by value) the ones in
``agentic_training_app.schemas.contracts`` - that module is the fixed
boundary shared with ai-engineer, kept independent from this persistence
layer's own enum classes so each side can evolve its own module without a
cross-import dependency. Values must stay in lockstep; the API layer
(``agentic_training_app.api.goals``) is responsible for translating between
the two at the ai-engineer call boundary.
"""

from datetime import date, datetime
from enum import Enum
from typing import TYPE_CHECKING

from sqlalchemy import JSON, Column
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from agentic_training_app.models.meal import MealPlan
    from agentic_training_app.models.workout import WorkoutPlan


class GoalType(str, Enum):
    lose_weight = "lose_weight"
    gain_muscle = "gain_muscle"
    recomposition = "recomposition"


class EquipmentLevel(str, Enum):
    """Ordinal, ascending: casa < gym_basico < gym_completo. Verbatim match to
    the exercise catalog's `equipo_minimo` vocabulary."""

    casa = "casa"
    gym_basico = "gym_basico"
    gym_completo = "gym_completo"


class ExperienceLevel(str, Enum):
    """Ordinal, ascending: principiante < intermedio < avanzado. Verbatim
    match to the exercise catalog's `nivel_minimo` vocabulary."""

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


class Goal(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    goal_type: GoalType
    deadline: date | None = None
    timeframe_weeks: int | None = None
    days_per_week_available: int
    session_duration_minutes: SessionDuration
    equipment_available: EquipmentLevel
    experience_level: ExperienceLevel
    meal_days: int
    wants_snack: bool
    cuisine_preferences: list[str] = Field(sa_column=Column(JSON))

    current_weight_kg: float
    height_cm: float
    age: int
    sex: Sex
    activity_level: ActivityLevel

    # Denormalized, computed once at generation time by ai-engineer's R3 logic
    # and copied here by the API layer for auditability (AC8/AC9).
    computed_tdee_kcal: float | None = None
    computed_target_kcal: float | None = None
    computed_protein_target_g: float | None = None

    workout_plan: "WorkoutPlan" = Relationship(
        back_populates="goal", sa_relationship_kwargs={"uselist": False}
    )
    meal_plan: "MealPlan" = Relationship(
        back_populates="goal", sa_relationship_kwargs={"uselist": False}
    )
