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
    # Mandatory traceability back to catalogo_recetas_base.yaml (SPEC.md Draft
    # v8 R3 step 3a / AC19) - the exclusive source of *which* recipe is
    # served. Never null, unlike Recipe.pinecone_id/source_cookbook below.
    recipe_catalog_nombre: str
    # Explicit confirmation this is LLM-generated/adapted content, not a
    # verbatim catalog copy (AC19). Always required, never inferred.
    is_generated: bool
    adapted_kcal: float  # this serving's calories AFTER adaptation
    adapted_protein_g: float | None = None
    adapted_carbs_g: float | None = None
    adapted_fat_g: float | None = None
    # This slot's concrete ADAPTED ingredient list (with quantities) and its
    # preparation steps. Deliberately on `Meal`, not `Recipe`: the same base
    # catalog recipe served on different days/slots is adapted independently
    # (different quantities, sometimes different lighter substitutions), so
    # these vary per meal. `Recipe` is deduped by (name, cuisine) and would
    # otherwise collapse every serving of a recipe onto one shared, possibly-
    # mismatched ingredient list (the "ingredientes incompletos" bug).
    ingredients_summary: str | None = None
    prep_text: str | None = None
    adaptation_notes: str | None = None

    meal_plan: MealPlan = Relationship(back_populates="meals")
    recipe: "Recipe" = Relationship()


class Recipe(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    # Optional (Draft v8) - style/flavor-inspiration-only traceability back to
    # R5's ingested PDF corpus (R3 step 3b). Its absence must never fail AC19;
    # the mandatory identity/traceability field is Meal.recipe_catalog_nombre
    # above, not this one.
    pinecone_id: str | None = Field(default=None, index=True)
    source_cookbook: str | None = None  # traceability back to R5's PDF input (optional)
    name: str
    cuisine: str
    base_kcal: float  # base/unadapted values as retrieved
    base_protein_g: float | None = None
    base_carbs_g: float | None = None
    base_fat_g: float | None = None
    nutrition_source: str  # provenance, e.g. "llm_estimated" / "nutrition_db_lookup"
    # The BASE catalog recipe's ingredient list (no quantities), stable across
    # every serving of this recipe - safe to share on the deduped Recipe row.
    # The per-slot ADAPTED, quantified list lives on `Meal.ingredients_summary`.
    ingredients_summary: str | None = None
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)
