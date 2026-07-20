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
        assert meal["recipe"]["pinecone_id"]
        assert meal["recipe"]["nutrition_source"] == "llm_estimated"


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
