"""Pure-Python unit tests for R3's Mifflin-St Jeor + protein formula logic.
No mocking needed - this module makes no network/LLM/Pinecone calls."""

import pytest

from agentic_training_app.ai.nutrition import (
    compute_bmr_mifflin_st_jeor,
    compute_full_nutrition_targets,
    compute_protein_target_g,
    compute_target_kcal,
    compute_tdee,
)
from agentic_training_app.schemas.contracts import ActivityLevel, GoalType, Sex


def test_bmr_male():
    # 10*80 + 6.25*180 - 5*30 + 5 = 800 + 1125 - 150 + 5 = 1780
    bmr = compute_bmr_mifflin_st_jeor(weight_kg=80, height_cm=180, age=30, sex=Sex.male)
    assert bmr == pytest.approx(1780.0)


def test_bmr_female():
    # 10*60 + 6.25*165 - 5*25 - 161 = 600 + 1031.25 - 125 - 161 = 1345.25
    bmr = compute_bmr_mifflin_st_jeor(weight_kg=60, height_cm=165, age=25, sex=Sex.female)
    assert bmr == pytest.approx(1345.25)


def test_bmr_rejects_invalid_sex():
    with pytest.raises(ValueError):
        compute_bmr_mifflin_st_jeor(weight_kg=70, height_cm=170, age=30, sex="alien")


@pytest.mark.parametrize(
    "activity,multiplier",
    [
        (ActivityLevel.sedentary, 1.2),
        (ActivityLevel.light, 1.375),
        (ActivityLevel.moderate, 1.55),
        (ActivityLevel.active, 1.725),
        (ActivityLevel.very_active, 1.9),
    ],
)
def test_tdee_multipliers(activity, multiplier):
    assert compute_tdee(1000.0, activity) == pytest.approx(1000.0 * multiplier)


@pytest.mark.parametrize(
    "goal_type,multiplier",
    [
        (GoalType.lose_weight, 0.80),
        (GoalType.gain_muscle, 1.10),
        (GoalType.recomposition, 0.90),
    ],
)
def test_target_kcal_goal_type_adjustment(goal_type, multiplier):
    assert compute_target_kcal(2000.0, goal_type) == pytest.approx(2000.0 * multiplier)


def test_protein_target_uniform_across_goal_types():
    # SPEC.md: 2.0 g/kg, identical for all three goal_types - the formula
    # itself doesn't even take goal_type, so this is really testing the constant.
    assert compute_protein_target_g(90) == pytest.approx(180.0)


def test_compute_full_nutrition_targets_end_to_end():
    result = compute_full_nutrition_targets(
        weight_kg=80,
        height_cm=180,
        age=30,
        sex=Sex.male,
        activity_level=ActivityLevel.moderate,
        goal_type=GoalType.lose_weight,
    )
    assert result["computed_bmr_kcal"] == pytest.approx(1780.0)
    tdee = 1780.0 * 1.55
    assert result["computed_tdee_kcal"] == pytest.approx(tdee)
    assert result["computed_target_kcal"] == pytest.approx(tdee * 0.80)
    assert result["computed_protein_target_g"] == pytest.approx(160.0)
