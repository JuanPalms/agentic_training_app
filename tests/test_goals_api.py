"""Tests for POST/GET /goals against a mocked ai-engineer boundary.

The two functions ai-engineer owns (`run_workout_agent`, `generate_meal_plan`)
are faked via FastAPI's `app.dependency_overrides`, targeting
`get_workout_agent_fn`/`get_meal_planner_fn` (see agentic_training_app.api.
goals) - this never imports or requires `agentic_training_app.ai.*` to exist,
and never makes a real Bedrock/Pinecone call.
"""

import pytest

from agentic_training_app.api.goals import get_meal_planner_fn, get_workout_agent_fn
from agentic_training_app.main import app
from agentic_training_app.schemas.contracts import (
    EvidenceCitation,
    MealPlanResult,
    MealResult,
    WorkoutExerciseResult,
    WorkoutPlanResult,
)

VALID_GOAL_PAYLOAD = {
    "goal_type": "lose_weight",
    "timeframe_weeks": 8,
    "days_per_week_available": 4,
    "session_duration_minutes": 60,
    "equipment_available": "gym_basico",
    "experience_level": "intermedio",
    "meal_days": 5,
    "wants_snack": False,
    "cuisine_preferences": ["mexican", "japanese"],
    "current_weight_kg": 80.0,
    "height_cm": 175.0,
    "age": 30,
    "sex": "male",
    "activity_level": "moderate",
}


def make_workout_result(days_count: int = 4) -> WorkoutPlanResult:
    names = [
        "Flexiones de pecho",
        "Remo con mancuerna a un brazo",
        "Sentadilla con peso corporal",
        "Dominadas",
    ]
    exercises = [
        WorkoutExerciseResult(
            day_index=day,
            order_in_day=1,
            exercise_nombre=names[(day - 1) % len(names)],
            sets=3,
            reps="8-12",
            rest_seconds=60,
            notes="control the eccentric",
        )
        for day in range(1, days_count + 1)
    ]
    return WorkoutPlanResult(days_count=days_count, exercises=exercises)


def make_meal_result(days_count: int = 5) -> MealPlanResult:
    cuisines = ["mexican", "japanese"]
    meals = [
        MealResult(
            day_index=day,
            slot="lunch",
            recipe_catalog_nombre=f"Catalog recipe {day}",
            is_generated=True,
            pinecone_id=f"rec-{day}",
            source_cookbook="mexican_and_japanese.pdf",
            name=f"Test recipe {day}",
            cuisine=cuisines[day % len(cuisines)],
            base_kcal=600.0,
            base_protein_g=40.0,
            base_carbs_g=60.0,
            base_fat_g=15.0,
            nutrition_source="llm_estimated",
            ingredients_summary="rice, beans, chicken",
            adapted_kcal=550.0,
            adapted_protein_g=45.0,
            adapted_carbs_g=50.0,
            adapted_fat_g=12.0,
            adaptation_notes="portion scaled down slightly",
        )
        for day in range(1, days_count + 1)
    ]
    return MealPlanResult(
        days_count=days_count,
        computed_tdee_kcal=2500.0,
        computed_target_kcal=2000.0,
        computed_protein_target_g=160.0,
        target_protein_g_per_day=160.0,
        meals=meals,
    )


@pytest.fixture(autouse=True)
def _override_ai_boundary(client):
    """Applies to every test in this module: fakes both ai-engineer entry
    points with sane defaults. Individual tests may re-override further."""
    app.dependency_overrides[get_workout_agent_fn] = lambda: (lambda goal_data: make_workout_result())
    app.dependency_overrides[get_meal_planner_fn] = lambda: (lambda goal_data: make_meal_result())
    yield
    # client fixture's own teardown clears dependency_overrides entirely


def test_create_goal_returns_201_with_nested_plans(client):
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 201
    body = response.json()

    assert body["id"] is not None
    assert body["workout_plan"] is not None
    assert body["meal_plan"] is not None
    assert len(body["workout_plan"]["exercises"]) > 0
    assert len(body["meal_plan"]["meals"]) > 0


def test_create_goal_workout_plan_has_exact_day_count(client):
    payload = {**VALID_GOAL_PAYLOAD, "days_per_week_available": 4}
    app.dependency_overrides[get_workout_agent_fn] = lambda: (
        lambda goal_data: make_workout_result(days_count=4)
    )
    response = client.post("/goals", json=payload)
    assert response.status_code == 201
    body = response.json()
    assert body["workout_plan"]["days_count"] == 4
    day_indices = {e["day_index"] for e in body["workout_plan"]["exercises"]}
    assert day_indices == {1, 2, 3, 4}


def test_create_goal_meal_plan_has_exact_meal_days(client):
    payload = {**VALID_GOAL_PAYLOAD, "meal_days": 3}
    app.dependency_overrides[get_meal_planner_fn] = lambda: (
        lambda goal_data: make_meal_result(days_count=3)
    )
    response = client.post("/goals", json=payload)
    assert response.status_code == 201
    body = response.json()
    assert body["meal_plan"]["days_count"] == 3
    day_indices = {m["day_index"] for m in body["meal_plan"]["meals"]}
    assert day_indices == {1, 2, 3}


def test_create_goal_persists_computed_calorie_and_protein_targets(client):
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    body = response.json()
    assert body["computed_tdee_kcal"] == 2500.0
    assert body["computed_target_kcal"] == 2000.0
    assert body["computed_protein_target_g"] == 160.0
    assert body["meal_plan"]["target_protein_g_per_day"] == 160.0


def test_create_goal_exercise_fields_include_sets_reps_rest(client):
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    body = response.json()
    for entry in body["workout_plan"]["exercises"]:
        assert entry["sets"]
        assert entry["reps"]
        assert entry["rest_seconds"]
        assert entry["exercise"]["nombre"]


def test_create_goal_meal_recipe_traceable_to_source(client):
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    body = response.json()
    for meal in body["meal_plan"]["meals"]:
        assert meal["recipe_catalog_nombre"]
        assert meal["is_generated"] is True
        assert meal["recipe"]["pinecone_id"]
        assert meal["recipe"]["nutrition_source"] == "llm_estimated"


def test_create_goal_rejects_missing_wants_snack(client):
    payload = {k: v for k, v in VALID_GOAL_PAYLOAD.items() if k != "wants_snack"}
    response = client.post("/goals", json=payload)
    assert response.status_code == 422


def test_create_goal_persists_wants_snack_true(client):
    payload = {**VALID_GOAL_PAYLOAD, "wants_snack": True}
    response = client.post("/goals", json=payload)
    assert response.status_code == 201
    assert response.json()["wants_snack"] is True


def test_create_goal_persists_wants_snack_false(client):
    payload = {**VALID_GOAL_PAYLOAD, "wants_snack": False}
    response = client.post("/goals", json=payload)
    assert response.status_code == 201
    assert response.json()["wants_snack"] is False


def test_create_goal_meal_recipe_optional_pinecone_id_does_not_fail(client):
    """AC19: a recipe's pinecone_id/source_cookbook absence must never fail
    traceability - recipe_catalog_nombre/is_generated are the only mandatory
    fields."""
    meal_result = make_meal_result(days_count=1)
    meal_result.meals[0].pinecone_id = None
    meal_result.meals[0].source_cookbook = None
    app.dependency_overrides[get_meal_planner_fn] = lambda: (lambda goal_data: meal_result)

    payload = {**VALID_GOAL_PAYLOAD, "meal_days": 1}
    response = client.post("/goals", json=payload)
    assert response.status_code == 201
    body = response.json()
    meal = body["meal_plan"]["meals"][0]
    assert meal["recipe_catalog_nombre"]
    assert meal["is_generated"] is True
    assert meal["recipe"]["pinecone_id"] is None


def test_create_goal_rejects_target_amount_field(client):
    payload = {**VALID_GOAL_PAYLOAD, "target_amount": 5}
    response = client.post("/goals", json=payload)
    assert response.status_code == 422


def test_create_goal_rejects_meal_days_out_of_range(client):
    for bad_value in (0, 8):
        payload = {**VALID_GOAL_PAYLOAD, "meal_days": bad_value}
        response = client.post("/goals", json=payload)
        assert response.status_code == 422


def test_create_goal_rejects_invalid_session_duration(client):
    payload = {**VALID_GOAL_PAYLOAD, "session_duration_minutes": 45}
    response = client.post("/goals", json=payload)
    assert response.status_code == 422


def test_create_goal_rejects_invalid_goal_type(client):
    payload = {**VALID_GOAL_PAYLOAD, "goal_type": "get_ripped"}
    response = client.post("/goals", json=payload)
    assert response.status_code == 422


def test_create_goal_rejects_missing_required_field(client):
    for missing_field in (
        "days_per_week_available",
        "meal_days",
        "wants_snack",
        "activity_level",
        "session_duration_minutes",
        "equipment_available",
        "experience_level",
    ):
        payload = {k: v for k, v in VALID_GOAL_PAYLOAD.items() if k != missing_field}
        response = client.post("/goals", json=payload)
        assert response.status_code == 422, f"expected 422 when {missing_field} is missing"


def test_create_goal_rejects_invalid_equipment_and_experience(client):
    response = client.post(
        "/goals", json={**VALID_GOAL_PAYLOAD, "equipment_available": "no_such_level"}
    )
    assert response.status_code == 422

    response = client.post(
        "/goals", json={**VALID_GOAL_PAYLOAD, "experience_level": "no_such_level"}
    )
    assert response.status_code == 422


def test_create_goal_unknown_exercise_name_raises_clear_error(client):
    bad_result = WorkoutPlanResult(
        days_count=4,
        exercises=[
            WorkoutExerciseResult(
                day_index=1,
                order_in_day=1,
                exercise_nombre="Not A Real Exercise",
                sets=3,
                reps="8-12",
                rest_seconds=60,
            )
        ],
    )
    app.dependency_overrides[get_workout_agent_fn] = lambda: (lambda goal_data: bad_result)
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 502


def test_create_goal_day_count_mismatch_raises_clear_error(client):
    mismatched_result = make_workout_result(days_count=2)  # payload asks for 4
    app.dependency_overrides[get_workout_agent_fn] = lambda: (lambda goal_data: mismatched_result)
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 502


def test_workout_agent_exception_surfaces_as_502(client):
    def _boom(goal_data):
        raise RuntimeError("bedrock rate limited")

    app.dependency_overrides[get_workout_agent_fn] = lambda: _boom
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 502


def test_meal_planner_exception_surfaces_as_502(client):
    def _boom(goal_data):
        raise RuntimeError("pinecone timeout")

    app.dependency_overrides[get_meal_planner_fn] = lambda: _boom
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 502


def test_recipe_corpus_empty_error_surfaces_specific_message(client):
    from agentic_training_app.ai.meal_planner import RecipeCorpusEmptyError

    def _boom(goal_data):
        raise RecipeCorpusEmptyError("no recipes ingested yet for namespace recipe-corpus")

    app.dependency_overrides[get_meal_planner_fn] = lambda: _boom
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 502
    assert "no recipes ingested yet" in response.json()["detail"]


def test_workout_generation_error_surfaces_specific_message(client):
    from agentic_training_app.ai.workout_agent import WorkoutGenerationError

    def _boom(goal_data):
        raise WorkoutGenerationError("no valid exercises for this equipment/level combination")

    app.dependency_overrides[get_workout_agent_fn] = lambda: _boom
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 502
    assert "no valid exercises" in response.json()["detail"]


def test_get_goal_not_found_returns_404(client):
    response = client.get("/goals/999999")
    assert response.status_code == 404


def test_get_goal_returns_linked_workout_and_meal_plan(client):
    create_response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    goal_id = create_response.json()["id"]

    get_response = client.get(f"/goals/{goal_id}")
    assert get_response.status_code == 200
    body = get_response.json()
    assert body["workout_plan"] is not None
    assert body["meal_plan"] is not None


def test_get_workout_plan_endpoint(client):
    create_response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    goal_id = create_response.json()["id"]

    response = client.get(f"/goals/{goal_id}/workout-plan")
    assert response.status_code == 200
    assert len(response.json()["exercises"]) > 0


def test_get_workout_plan_endpoint_not_found(client):
    response = client.get("/goals/999999/workout-plan")
    assert response.status_code == 404


def test_get_meal_plan_endpoint(client):
    create_response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    goal_id = create_response.json()["id"]

    response = client.get(f"/goals/{goal_id}/meal-plan")
    assert response.status_code == 200
    assert len(response.json()["meals"]) > 0


def test_get_meal_plan_endpoint_not_found(client):
    response = client.get("/goals/999999/meal-plan")
    assert response.status_code == 404


def test_no_auth_required(client):
    # No Authorization header sent anywhere in this suite; a plain GET to a
    # missing goal should 404, not 401/403.
    response = client.get("/goals/1")
    assert response.status_code == 404


def _same_recipe_two_days_plan() -> MealPlanResult:
    """Two meals in one plan that share the same (name, cuisine) - the base
    catalog recipe served twice - but were adapted independently, so they
    carry DIFFERENT per-slot ingredients and prep. Exercises the fix that
    stores the adapted list + prep on the per-slot Meal row rather than the
    deduped Recipe row."""
    base = "pollo, jitomate, cebolla, chipotle, tostadas"
    meals = [
        MealResult(
            day_index=1,
            slot="comida",
            recipe_catalog_nombre="Tinga de pollo",
            is_generated=True,
            name="Tinga de pollo",
            cuisine="mexican",
            base_kcal=450.0,
            nutrition_source="catalog_reference_estimate",
            ingredients_summary="150g pollo, 100g jitomate, 40g cebolla, 15g chipotle, 60g tostadas",
            base_ingredients_summary=base,
            prep_text="Deshebrar el pollo y guisar con jitomate y chipotle (día 1).",
            adapted_kcal=450.0,
        ),
        MealResult(
            day_index=2,
            slot="comida",
            recipe_catalog_nombre="Tinga de pollo",
            is_generated=True,
            name="Tinga de pollo",
            cuisine="mexican",
            base_kcal=450.0,
            nutrition_source="catalog_reference_estimate",
            ingredients_summary="180g pollo, 120g jitomate, 50g cebolla, 20g chipotle, 80g tostadas",
            base_ingredients_summary=base,
            prep_text="Deshebrar el pollo y guisar con jitomate y chipotle (día 2, porción mayor).",
            adapted_kcal=520.0,
        ),
    ]
    return MealPlanResult(
        days_count=2,
        computed_tdee_kcal=2500.0,
        computed_target_kcal=2000.0,
        computed_protein_target_g=160.0,
        target_protein_g_per_day=160.0,
        meals=meals,
    )


def test_meal_read_exposes_per_slot_ingredients_and_prep(client):
    app.dependency_overrides[get_meal_planner_fn] = lambda: (lambda goal_data: _same_recipe_two_days_plan())
    payload = {**VALID_GOAL_PAYLOAD, "meal_days": 2}

    response = client.post("/goals", json=payload)
    assert response.status_code == 201
    meals = sorted(response.json()["meal_plan"]["meals"], key=lambda m: m["day_index"])
    assert len(meals) == 2

    # Bug #2: prep steps now surface per meal, distinct per day.
    assert "día 1" in meals[0]["prep_text"]
    assert "día 2" in meals[1]["prep_text"]

    # Bug #1: each meal keeps its OWN adapted ingredient list - the two
    # servings of the same base recipe are NOT collapsed onto one shared row.
    assert meals[0]["ingredients_summary"] == "150g pollo, 100g jitomate, 40g cebolla, 15g chipotle, 60g tostadas"
    assert meals[1]["ingredients_summary"] == "180g pollo, 120g jitomate, 50g cebolla, 20g chipotle, 80g tostadas"
    assert meals[0]["ingredients_summary"] != meals[1]["ingredients_summary"]

    # The shared Recipe row carries the base (dedup-safe) list, same for both.
    assert meals[0]["recipe"]["ingredients_summary"] == "pollo, jitomate, cebolla, chipotle, tostadas"
    assert meals[1]["recipe"]["ingredients_summary"] == "pollo, jitomate, cebolla, chipotle, tostadas"


def _workout_result_with_evidence() -> WorkoutPlanResult:
    base = make_workout_result()
    base.evidence_sources = [
        EvidenceCitation(
            id="hipertrofia-rango-reps-carga",
            dimension="reps_rest",
            afirmacion="Para hipertrofia, 6-12 reps con carga moderada-alta...",
            titulo="Strength and Hypertrophy Adaptations...",
            autores="Schoenfeld BJ, Grgic J, Ogborn D, Krieger JW",
            anio=2017,
            fuente="Journal of Strength and Conditioning Research",
            doi="10.1519/JSC.0000000000002200",
        )
    ]
    return base


def test_workout_plan_read_exposes_evidence_sources(client):
    app.dependency_overrides[get_workout_agent_fn] = lambda: (lambda goal_data: _workout_result_with_evidence())

    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 201
    sources = response.json()["workout_plan"]["evidence_sources"]
    assert len(sources) == 1
    assert sources[0]["id"] == "hipertrofia-rango-reps-carga"
    assert sources[0]["doi"] == "10.1519/JSC.0000000000002200"
    assert sources[0]["dimension"] == "reps_rest"


def test_workout_plan_evidence_sources_empty_when_none(client):
    # Default make_workout_result() carries no evidence -> API returns [].
    response = client.post("/goals", json=VALID_GOAL_PAYLOAD)
    assert response.status_code == 201
    assert response.json()["workout_plan"]["evidence_sources"] == []
