"""SQLModel table registry.

Import order matters only in that every table class must be imported
somewhere before ``SQLModel.metadata.create_all()``/mapper configuration
runs, so relationship string targets (e.g. ``Relationship`` fields typed as
``"WorkoutPlan"``) can resolve. Importing this package once (e.g. from
``agentic_training_app.db.init_db``) is sufficient.
"""

from agentic_training_app.models.exercise import Exercise
from agentic_training_app.models.goal import (
    ActivityLevel,
    EquipmentLevel,
    ExperienceLevel,
    Goal,
    GoalType,
    Sex,
    SessionDuration,
)
from agentic_training_app.models.meal import Meal, MealPlan, Recipe
from agentic_training_app.models.user import User
from agentic_training_app.models.workout import WorkoutPlan, WorkoutPlanExercise

__all__ = [
    "ActivityLevel",
    "EquipmentLevel",
    "Exercise",
    "ExperienceLevel",
    "Goal",
    "GoalType",
    "Meal",
    "MealPlan",
    "Recipe",
    "SessionDuration",
    "Sex",
    "User",
    "WorkoutPlan",
    "WorkoutPlanExercise",
]
