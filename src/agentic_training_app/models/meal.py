"""MealPlan / Meal / Recipe SQLModel tables, per ARCHITECTURE.md Section 3.5.

See ARCHITECTURE.md Section 4.2 for why `Recipe` (base, as-retrieved) and
`Meal` (per-goal adaptation) are separate tables.
"""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from agentic_training_app.models.goal import Goal


class MealPlan(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    goal_id: int = Field(foreign_key="goal.id", unique=True)  # 1:1 with Goal
    created_at: datetime = Field(default_factory=datetime.utcnow)
    days_count: int  # == Goal.meal_days, denormalized for AC10
    target_kcal_per_day: float  # copy of Goal.computed_target_kcal
    target_protein_g_per_day: float | None = None

    goal: "Goal" = Relationship(back_populates="meal_plan")
    meals: list["Meal"] = Relationship(back_populates="meal_plan")


class Meal(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    meal_plan_id: int = Field(foreign_key="mealplan.id")
    recipe_id: int = Field(foreign_key="recipe.id")
    day_index: int  # 1..days_count
    slot: str  # e.g. "breakfast" / "lunch" / "dinner" / "snack"
    adapted_kcal: float  # this serving's calories AFTER adaptation
    adapted_protein_g: float | None = None
    adapted_carbs_g: float | None = None
    adapted_fat_g: float | None = None
    adaptation_notes: str | None = None

    meal_plan: MealPlan = Relationship(back_populates="meals")
    recipe: "Recipe" = Relationship()


class Recipe(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    pinecone_id: str = Field(index=True)  # traceability back to R5's corpus entry
    source_cookbook: str | None = None  # traceability back to R5's PDF input (AC19)
    name: str
    cuisine: str
    base_kcal: float  # base/unadapted values as retrieved
    base_protein_g: float | None = None
    base_carbs_g: float | None = None
    base_fat_g: float | None = None
    nutrition_source: str  # provenance, e.g. "llm_estimated" / "nutrition_db_lookup"
    ingredients_summary: str | None = None
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)
