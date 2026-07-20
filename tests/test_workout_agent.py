"""Tests for R2's LangGraph agent. No real Bedrock calls - a fake chat model
is injected via `run_workout_agent(goal, llm=...)`, per the task's testing
requirement. Covers: the full graph wiring with a "garbage" LLM (proving the
deterministic repair path alone produces a valid plan), a well-formed LLM
response path, hallucinated-exercise repair, the duration->exercise-count
mapping (AC7), and the hard failure mode when no exercise satisfies the Goal."""

import json

import pytest

import agentic_training_app.ai.workout_agent as workout_agent_module
from agentic_training_app.ai.catalog import load_catalog, satisfies_constraints, index_by_nombre
from agentic_training_app.ai.workout_agent import WorkoutGenerationError, run_workout_agent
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
        meal_days=3,
        cuisine_preferences=["mexican"],
        current_weight_kg=80,
        height_cm=175,
        age=30,
        sex=Sex.male,
        activity_level=ActivityLevel.moderate,
    )
    defaults.update(overrides)
    return GoalData(**defaults)


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeModel:
    """Pops one canned response string per `.invoke()` call, in order. Extra
    calls beyond the queue return garbage (forcing the repair fallback)."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self._responses:
            return FakeMessage(self._responses.pop(0))
        return FakeMessage("not valid json")


def _assert_plan_is_valid(result, goal: GoalData):
    catalog_index = index_by_nombre(load_catalog())
    assert result.days_count == goal.days_per_week_available
    days_seen = {e.day_index for e in result.exercises}
    assert days_seen == set(range(1, goal.days_per_week_available + 1))
    for e in result.exercises:
        exercise = catalog_index[e.exercise_nombre]  # KeyError if hallucinated -> test fails
        assert satisfies_constraints(exercise, goal.equipment_available.value, goal.experience_level.value)
        assert e.sets > 0
        assert e.reps
        assert e.rest_seconds > 0


def test_fully_garbage_llm_still_produces_valid_plan():
    goal = make_goal()
    result = run_workout_agent(goal, llm=FakeModel(responses=[]))
    _assert_plan_is_valid(result, goal)


def test_well_formed_llm_responses_are_used_as_is():
    goal = make_goal(
        equipment_available=EquipmentLevel.gym_basico,
        experience_level=ExperienceLevel.intermedio,
        days_per_week_available=2,
        session_duration_minutes=SessionDuration.thirty,
    )
    split_response = json.dumps({"1": ["pecho", "espalda"], "2": ["piernas", "core"]})
    # exercises_per_day for 30 min = 4 (see EXERCISES_PER_DAY_BY_DURATION)
    assign_response = json.dumps(
        {
            "1": [
                {"exercise_nombre": "Press de banca con barra", "grupo_muscular": "pecho"},
                {"exercise_nombre": "Remo con barra", "grupo_muscular": "espalda"},
                {"exercise_nombre": "Press de banca con mancuernas", "grupo_muscular": "pecho"},
                {"exercise_nombre": "Remo en barra T", "grupo_muscular": "espalda"},
            ],
            "2": [
                {"exercise_nombre": "Sentadilla con barra", "grupo_muscular": "piernas"},
                {"exercise_nombre": "Rueda abdominal", "grupo_muscular": "core"},
                {"exercise_nombre": "Sentadilla búlgara", "grupo_muscular": "piernas"},
                {"exercise_nombre": "Russian twist", "grupo_muscular": "core"},
            ],
        }
    )
    sets_reps_response = json.dumps(
        [
            {"index": i, "sets": 3, "reps": "10-12", "rest_seconds": 60, "notes": "steady tempo"}
            for i in range(8)
        ]
    )
    model = FakeModel(responses=[split_response, assign_response, sets_reps_response])
    result = run_workout_agent(goal, llm=model)

    _assert_plan_is_valid(result, goal)
    assert len(result.exercises) == 8  # 2 days * 4 exercises/day (30-min mapping)
    names = {e.exercise_nombre for e in result.exercises}
    assert "Press de banca con barra" in names
    assert "Sentadilla con barra" in names
    assert all(e.reps == "10-12" and e.rest_seconds == 60 for e in result.exercises)


def test_hallucinated_exercise_name_gets_repaired_not_returned():
    goal = make_goal(days_per_week_available=1, session_duration_minutes=SessionDuration.thirty)
    split_response = json.dumps({"1": ["pecho"]})
    assign_response = json.dumps(
        {
            "1": [
                {"exercise_nombre": "Ejercicio Totalmente Inventado", "grupo_muscular": "pecho"},
                {"exercise_nombre": "Flexiones de pecho", "grupo_muscular": "pecho"},
            ]
        }
    )
    model = FakeModel(responses=[split_response, assign_response])  # no sets/reps response -> fallback scheme
    result = run_workout_agent(goal, llm=model)

    _assert_plan_is_valid(result, goal)
    names = [e.exercise_nombre for e in result.exercises]
    assert "Ejercicio Totalmente Inventado" not in names


def test_session_duration_changes_exercise_count():
    short_goal = make_goal(session_duration_minutes=SessionDuration.thirty, days_per_week_available=1)
    long_goal = make_goal(session_duration_minutes=SessionDuration.one_twenty, days_per_week_available=1)

    short_result = run_workout_agent(short_goal, llm=FakeModel(responses=[]))
    long_result = run_workout_agent(long_goal, llm=FakeModel(responses=[]))

    assert len(short_result.exercises) < len(long_result.exercises)
    assert len(short_result.exercises) == 4  # per documented mapping
    assert len(long_result.exercises) == 10  # per documented mapping


def test_no_valid_muscle_group_raises_workout_generation_error(monkeypatch):
    monkeypatch.setattr(workout_agent_module, "load_catalog", lambda: [])
    goal = make_goal()
    with pytest.raises(WorkoutGenerationError):
        run_workout_agent(goal, llm=FakeModel(responses=[]))


def test_one_or_two_day_plans_allow_identical_days():
    goal = make_goal(days_per_week_available=2)
    result = run_workout_agent(goal, llm=FakeModel(responses=[]))
    day1 = {e.exercise_nombre for e in result.exercises if e.day_index == 1}
    day2 = {e.exercise_nombre for e in result.exercises if e.day_index == 2}
    # Not asserting equality (that's merely *permitted*, not required) - just
    # confirming both days are valid and non-empty per the earlier plan-validity check.
    assert day1 and day2
