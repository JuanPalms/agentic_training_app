"""Script manual para probar, end-to-end y contra AWS/Pinecone reales, la
generacion de un WorkoutPlan (R2) y un MealPlan (R3) a partir de un Goal de
ejemplo.

Requisitos previos:
  - Credenciales AWS validas en el entorno (o ~/.aws/credentials) con acceso
    a Bedrock en la region configurada (AI_AWS_REGION).
  - .env en la raiz del repo con AI_PINECONE_API_KEY si quieres que R3 incluya
    la inspiracion de estilo via Pinecone (si falla o no esta, R3 sigue
    funcionando solo con el catalogo).

Uso:
    uv run python scripts/probar_generacion.py
"""

from __future__ import annotations

from agentic_training_app.ai.meal_planner import generate_meal_plan
from agentic_training_app.ai.workout_agent import run_workout_agent
from agentic_training_app.schemas.contracts import (
    ActivityLevel,
    EquipmentLevel,
    ExperienceLevel,
    GoalData,
    GoalType,
    Sex,
    SessionDuration,
)

GOAL_DE_PRUEBA = GoalData(
    goal_type=GoalType.lose_weight,
    days_per_week_available=6,
    session_duration_minutes=SessionDuration.ninety,
    equipment_available=EquipmentLevel.gym_completo,
    experience_level=ExperienceLevel.avanzado,
    meal_days=4,
    wants_snack=False,
    cuisine_preferences=["mexicana", "japonesa_fusion"],
    current_weight_kg=92.0,
    height_cm=168.0,
    age=30,
    sex=Sex.male,
    activity_level=ActivityLevel.moderate,
)


def probar_workout(goal: GoalData) -> None:
    print("\n=== WorkoutPlan (R2) ===")
    plan = run_workout_agent(goal)
    print(f"days_count={plan.days_count}")
    for day in range(1, plan.days_count + 1):
        print(f"\n-- Dia {day} --")
        for ex in plan.exercises:
            if ex.day_index == day:
                print(
                    f"  [{ex.order_in_day}] {ex.exercise_nombre}: "
                    f"{ex.sets}x{ex.reps}, descanso {ex.rest_seconds}s"
                    + (f" ({ex.notes})" if ex.notes else "")
                )


def probar_meal_plan(goal: GoalData) -> None:
    print("\n=== MealPlan (R3) ===")
    plan = generate_meal_plan(goal)
    print(
        f"days_count={plan.days_count} tdee={plan.computed_tdee_kcal:.0f}kcal "
        f"target={plan.computed_target_kcal:.0f}kcal "
        f"protein={plan.computed_protein_target_g:.0f}g"
    )
    for day in range(1, plan.days_count + 1):
        print(f"\n-- Dia {day} --")
        for meal in plan.meals:
            if meal.day_index == day:
                print(
                    f"  {meal.slot}: {meal.name} ({meal.cuisine}) - "
                    f"{meal.adapted_kcal:.0f}kcal / {meal.adapted_protein_g:.0f}g proteina"
                )
                print(f"    Ingredientes: {meal.ingredients_summary}")
                print(f"    Preparacion: {meal.prep_text or '(sin pasos)'}")


if __name__ == "__main__":
    probar_workout(GOAL_DE_PRUEBA)
    probar_meal_plan(GOAL_DE_PRUEBA)
