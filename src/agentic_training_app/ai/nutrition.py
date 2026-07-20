"""Pure-Python R3 formula logic (SPEC.md R3, fully locked): Mifflin-St Jeor BMR
-> TDEE -> goal_type-adjusted caloric target, plus the uniform 2.0 g/kg protein
target. No LLM/Bedrock/Pinecone calls in this module - kept pure so it's cheap
to unit test exhaustively (this is exactly the kind of formula logic the task
asks to validate with pure-Python unit tests).
"""

from agentic_training_app.schemas.contracts import ActivityLevel, GoalType, Sex

# TDEE activity multipliers (standard Mifflin-St Jeor companion table).
ACTIVITY_MULTIPLIERS: dict[str, float] = {
    ActivityLevel.sedentary.value: 1.2,
    ActivityLevel.light.value: 1.375,
    ActivityLevel.moderate.value: 1.55,
    ActivityLevel.active.value: 1.725,
    ActivityLevel.very_active.value: 1.9,
}

# Fixed, locked per-goal_type adjustment applied to TDEE (SPEC.md R3 step 1).
GOAL_TYPE_KCAL_MULTIPLIERS: dict[str, float] = {
    GoalType.lose_weight.value: 0.80,
    GoalType.gain_muscle.value: 1.10,
    GoalType.recomposition.value: 0.90,
}

# Locked, uniform across all three goal_types (SPEC.md R3 step 2 / AC9).
PROTEIN_G_PER_KG = 2.0


def compute_bmr_mifflin_st_jeor(
    weight_kg: float, height_cm: float, age: int, sex: Sex | str
) -> float:
    """Mifflin-St Jeor BMR (kcal/day):
    male:   10*weight + 6.25*height - 5*age + 5
    female: 10*weight + 6.25*height - 5*age - 161
    """

    sex_value = sex.value if isinstance(sex, Sex) else sex
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    if sex_value == Sex.male.value:
        return base + 5
    if sex_value == Sex.female.value:
        return base - 161
    raise ValueError(f"Unsupported sex value for Mifflin-St Jeor formula: {sex_value!r}")


def compute_tdee(bmr_kcal: float, activity_level: ActivityLevel | str) -> float:
    activity_value = activity_level.value if isinstance(activity_level, ActivityLevel) else activity_level
    try:
        multiplier = ACTIVITY_MULTIPLIERS[activity_value]
    except KeyError as exc:
        raise ValueError(f"Unsupported activity_level: {activity_value!r}") from exc
    return bmr_kcal * multiplier


def compute_target_kcal(tdee_kcal: float, goal_type: GoalType | str) -> float:
    goal_value = goal_type.value if isinstance(goal_type, GoalType) else goal_type
    try:
        multiplier = GOAL_TYPE_KCAL_MULTIPLIERS[goal_value]
    except KeyError as exc:
        raise ValueError(f"Unsupported goal_type: {goal_value!r}") from exc
    return tdee_kcal * multiplier


def compute_protein_target_g(current_weight_kg: float) -> float:
    return PROTEIN_G_PER_KG * current_weight_kg


def compute_full_nutrition_targets(
    weight_kg: float,
    height_cm: float,
    age: int,
    sex: Sex | str,
    activity_level: ActivityLevel | str,
    goal_type: GoalType | str,
) -> dict[str, float]:
    """Convenience wrapper returning all of R3's steps 1-2 outputs in one call,
    matching the `computed_*` fields on `MealPlanResult`."""

    bmr = compute_bmr_mifflin_st_jeor(weight_kg, height_cm, age, sex)
    tdee = compute_tdee(bmr, activity_level)
    target_kcal = compute_target_kcal(tdee, goal_type)
    protein_target = compute_protein_target_g(weight_kg)
    return {
        "computed_bmr_kcal": bmr,
        "computed_tdee_kcal": tdee,
        "computed_target_kcal": target_kcal,
        "computed_protein_target_g": protein_target,
    }
