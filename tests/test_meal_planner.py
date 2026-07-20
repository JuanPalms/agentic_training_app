"""Tests for R3's RAG flow. No real Bedrock/Pinecone calls - `embedder` and
`index` are injected as fakes into `generate_meal_plan(goal, embedder=, index=)`.
"""

import pytest

from agentic_training_app.ai.meal_planner import (
    MEAL_SLOTS,
    RecipeCorpusEmptyError,
    generate_meal_plan,
)
from agentic_training_app.schemas.contracts import (
    ActivityLevel,
    EquipmentLevel,
    ExperienceLevel,
    GoalData,
    GoalType,
    Sex,
    SessionDuration,
)


def make_goal(**overrides) -> GoalData:
    defaults = dict(
        goal_type=GoalType.lose_weight,
        days_per_week_available=4,
        session_duration_minutes=SessionDuration.sixty,
        equipment_available=EquipmentLevel.casa,
        experience_level=ExperienceLevel.principiante,
        meal_days=4,
        cuisine_preferences=["mexican", "japanese"],
        current_weight_kg=80,
        height_cm=175,
        age=30,
        sex=Sex.male,
        activity_level=ActivityLevel.moderate,
    )
    defaults.update(overrides)
    return GoalData(**defaults)


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def _recipe_match(recipe_id: str, name: str, cuisine: str, kcal: float, protein: float) -> dict:
    return {
        "id": recipe_id,
        "score": 0.9,
        "metadata": {
            "name": name,
            "cuisine": cuisine,
            "base_kcal": kcal,
            "base_protein_g": protein,
            "base_carbs_g": kcal * 0.5 / 4,
            "base_fat_g": kcal * 0.2 / 9,
            "nutrition_source": "llm_estimated",
            "source_cookbook": "test_cookbook.pdf",
            "ingredients_summary": "rice, beans, chicken",
        },
    }


class FakeIndex:
    """Returns canned matches per cuisine filter; empty for unknown cuisines
    (forcing the unfiltered-fallback path in meal_planner to be exercised)."""

    def __init__(self, pool_by_cuisine: dict[str | None, list[dict]]):
        self.pool_by_cuisine = pool_by_cuisine
        self.queries: list[dict] = []

    def query(self, vector, top_k, namespace, include_metadata, filter=None):
        cuisine = None
        if filter:
            cuisine = filter.get("cuisine", {}).get("$eq")
        self.queries.append({"cuisine": cuisine, "top_k": top_k, "namespace": namespace})
        matches = self.pool_by_cuisine.get(cuisine, [])
        return {"matches": matches}


def _standard_index() -> FakeIndex:
    return FakeIndex(
        {
            "mexican": [
                _recipe_match("mex-1", "Tacos al Pastor", "mexican", 600, 35),
                _recipe_match("mex-2", "Chiles Rellenos", "mexican", 500, 20),
            ],
            "japanese": [
                _recipe_match("jp-1", "Chicken Teriyaki Bowl", "japanese", 550, 40),
                _recipe_match("jp-2", "Miso Salmon", "japanese", 480, 38),
            ],
        }
    )


def test_generate_meal_plan_returns_exactly_meal_days_days():
    goal = make_goal(meal_days=5)
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=_standard_index())
    assert result.days_count == 5
    days_seen = {m.day_index for m in result.meals}
    assert days_seen == set(range(1, 6))


def test_generate_meal_plan_has_three_slots_per_day():
    goal = make_goal(meal_days=2)
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=_standard_index())
    for day in (1, 2):
        slots = {m.slot for m in result.meals if m.day_index == day}
        assert slots == {slot for slot, _ in MEAL_SLOTS}


def test_generate_meal_plan_spans_multiple_cuisines_when_multiple_requested():
    goal = make_goal(meal_days=4, cuisine_preferences=["mexican", "japanese"])
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=_standard_index())
    cuisines_used = {m.cuisine for m in result.meals}
    assert "mexican" in cuisines_used
    assert "japanese" in cuisines_used


def test_generate_meal_plan_computes_nutrition_targets():
    goal = make_goal(goal_type=GoalType.gain_muscle, current_weight_kg=90)
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=_standard_index())
    assert result.computed_protein_target_g == pytest.approx(180.0)  # 2.0 g/kg * 90
    assert result.target_protein_g_per_day == pytest.approx(180.0)
    assert result.computed_target_kcal == pytest.approx(result.computed_tdee_kcal * 1.10)


def test_generate_meal_plan_scales_kcal_toward_daily_target():
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"])
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=_standard_index())
    day_total_kcal = sum(m.adapted_kcal for m in result.meals if m.day_index == 1)
    assert day_total_kcal == pytest.approx(result.computed_target_kcal, rel=0.01)


def test_generate_meal_plan_traceable_to_corpus_metadata():
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"])
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=_standard_index())
    for meal in result.meals:
        assert meal.pinecone_id
        assert meal.source_cookbook == "test_cookbook.pdf"
        assert meal.nutrition_source == "llm_estimated"


def test_repeats_within_plan_are_not_suppressed():
    # Only one recipe available for a cuisine -> every slot/day must reuse it,
    # and that must NOT raise or get filtered out (SPEC.md R3 step 5).
    index = FakeIndex({"mexican": [_recipe_match("mex-1", "Tacos al Pastor", "mexican", 600, 35)]})
    goal = make_goal(meal_days=3, cuisine_preferences=["mexican"])
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=index)
    assert len(result.meals) == 9  # 3 days * 3 slots
    assert all(m.name == "Tacos al Pastor" for m in result.meals)


def test_unfiltered_fallback_when_cuisine_has_no_matches():
    index = FakeIndex({None: [_recipe_match("generic-1", "Grilled Chicken Salad", "unknown", 500, 40)]})
    goal = make_goal(meal_days=1, cuisine_preferences=["italian"])
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=index)
    assert len(result.meals) == 3
    assert all(m.name == "Grilled Chicken Salad" for m in result.meals)


def test_raises_recipe_corpus_empty_error_when_nothing_retrievable():
    index = FakeIndex({})
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"])
    with pytest.raises(RecipeCorpusEmptyError):
        generate_meal_plan(goal, embedder=FakeEmbedder(), index=index)


def test_no_cuisine_preferences_uses_generic_query():
    index = FakeIndex({None: [_recipe_match("generic-1", "Balanced Bowl", "unknown", 500, 30)]})
    goal = make_goal(meal_days=1, cuisine_preferences=[])
    result = generate_meal_plan(goal, embedder=FakeEmbedder(), index=index)
    assert len(result.meals) == 3
