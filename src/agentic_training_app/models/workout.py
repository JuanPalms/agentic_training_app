"""WorkoutPlan / WorkoutPlanExercise SQLModel tables, per ARCHITECTURE.md
Section 3.4."""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, Column
from sqlmodel import Field, Relationship, SQLModel

from agentic_training_app.models.exercise import Exercise

if TYPE_CHECKING:
    from agentic_training_app.models.goal import Goal


class WorkoutPlan(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    goal_id: int = Field(foreign_key="goal.id", unique=True)  # 1:1 with Goal
    created_at: datetime = Field(default_factory=datetime.utcnow)
    days_count: int  # == Goal.days_per_week_available, denormalized for AC2
    # Scientific-evidence citations that informed this plan's reps/rest (and,
    # later, weekly split) - a list of EvidenceCitation dicts, stored as JSON
    # (same pattern as Goal.cuisine_preferences). May be empty when no evidence
    # card matched the Goal. Plan-level, since one card applies to the whole
    # plan's (goal_type, experience_level), not per exercise.
    evidence_sources: list[dict] = Field(default_factory=list, sa_column=Column(JSON))

    goal: "Goal" = Relationship(back_populates="workout_plan")
    exercises: list["WorkoutPlanExercise"] = Relationship(
        back_populates="workout_plan"
    )


class WorkoutPlanExercise(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    workout_plan_id: int = Field(foreign_key="workoutplan.id")
    # FK enforces "must exist in catalog" at the DB level (defense in depth),
    # in addition to ai-engineer's own code-level validation step (R2 step 4).
    exercise_id: int = Field(foreign_key="exercise.id")
    day_index: int  # 1..days_count
    order_in_day: int
    sets: int
    reps: str  # a range or scheme (e.g. "8-12", "AMRAP"), not always a plain int
    rest_seconds: int
    notes: str | None = None

    workout_plan: WorkoutPlan = Relationship(back_populates="exercises")
    exercise: Exercise = Relationship()
