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
        wants_snack=False,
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


# --- Evidence integration (Phase 1: reps/rest backed by curated science) ----

from agentic_training_app.ai.workout_agent import (  # noqa: E402
    GOAL_TYPE_SCHEME,
    REST_MAX_SECONDS,
    SETS_MAX,
    _effective_scheme_and_evidence,
    assign_sets_reps,
)


def test_effective_scheme_uses_matched_evidence():
    from agentic_training_app.ai.training_evidence import select_evidence
    from agentic_training_app.ai.workout_agent import REST_MAX_SECONDS

    scheme, cards = _effective_scheme_and_evidence("gain_muscle", "intermedio")
    assert cards  # evidence matched
    # Corpus-agnostic: the effective scheme's reps/rest must come from the
    # PRIMARY matched card (first from select_evidence), clamped for rest.
    primary = select_evidence("reps_rest", "gain_muscle", "intermedio")[0]
    assert cards[0].id == primary.id
    p = primary.parametros
    if p.reps_min and p.reps_max:
        assert scheme["reps"] == f"{p.reps_min}-{p.reps_max}"
    if p.rest_seconds:
        assert scheme["rest_seconds"] == min(p.rest_seconds, REST_MAX_SECONDS)
    assert scheme["sets"] == GOAL_TYPE_SCHEME["gain_muscle"]["sets"]  # sets not evidence-driven


def test_effective_scheme_falls_back_when_no_evidence(monkeypatch):
    monkeypatch.setattr(
        "agentic_training_app.ai.workout_agent.select_evidence",
        lambda dimension, goal_type, level: [],
    )
    scheme, cards = _effective_scheme_and_evidence("gain_muscle", "intermedio")
    assert cards == []
    assert scheme == GOAL_TYPE_SCHEME["gain_muscle"]  # untouched prior


def test_effective_scheme_clamps_misauthored_rest(monkeypatch):
    from agentic_training_app.ai.training_evidence import EvidenceCard, EvidenceCita, EvidenceParams

    bad_card = EvidenceCard(
        id="bad",
        dimension="reps_rest",
        goal_types=["gain_muscle"],
        niveles=["intermedio"],
        afirmacion="rest absurdly long",
        parametros=EvidenceParams(reps_min=6, reps_max=12, rest_seconds=9999),
        cita=EvidenceCita(titulo="X"),
    )
    monkeypatch.setattr(
        "agentic_training_app.ai.workout_agent.select_evidence",
        lambda dimension, goal_type, level: [bad_card],
    )
    scheme, _ = _effective_scheme_and_evidence("gain_muscle", "intermedio")
    assert scheme["rest_seconds"] == REST_MAX_SECONDS  # clamped, never 9999


def test_workout_plan_carries_evidence_sources_and_note_tags():
    # Garbage LLM -> deterministic path; evidence still attaches because it's
    # code-level, not LLM-dependent.
    goal = make_goal(goal_type=GoalType.gain_muscle, experience_level=ExperienceLevel.intermedio,
                     equipment_available=EquipmentLevel.gym_completo)
    result = run_workout_agent(goal, llm=FakeModel([]))
    _assert_plan_is_valid(result, goal)

    from agentic_training_app.ai.training_evidence import select_evidence

    assert result.evidence_sources  # non-empty
    source_ids = {c.id for c in result.evidence_sources}
    dims = {c.dimension for c in result.evidence_sources}
    # Both the split (propose_split) and reps_rest (assign_sets_reps) evidence
    # are accumulated onto the plan.
    assert "reps_rest" in dims and "split" in dims
    reps_primary = select_evidence("reps_rest", "gain_muscle", "intermedio")[0]
    split_primary = select_evidence("split", "gain_muscle", "intermedio")[0]
    assert reps_primary.id in source_ids
    assert split_primary.id in source_ids
    # Every surfaced citation has a real title + DOI.
    assert all(c.titulo and c.doi for c in result.evidence_sources)
    # Evidence-driven reps (from the reps_rest primary) reached every exercise
    # via the deterministic fallback path.
    expected_reps = f"{reps_primary.parametros.reps_min}-{reps_primary.parametros.reps_max}"
    assert all(e.reps == expected_reps for e in result.exercises)
    # Each exercise's notes carry a compact citation tag.
    assert all(e.notes and "[Ref:" in e.notes for e in result.exercises)


def test_evidence_sources_dedupe_across_nodes():
    # A card shared by split and reps_rest (same id) would only appear once;
    # more generally, no duplicate ids in evidence_sources.
    goal = make_goal(goal_type=GoalType.gain_muscle, experience_level=ExperienceLevel.intermedio,
                     equipment_available=EquipmentLevel.gym_completo)
    result = run_workout_agent(goal, llm=FakeModel([]))
    ids = [c.id for c in result.evidence_sources]
    assert len(ids) == len(set(ids))  # no duplicates


def test_no_evidence_goal_keeps_locked_scheme_and_empty_sources(monkeypatch):
    monkeypatch.setattr(
        "agentic_training_app.ai.workout_agent.select_evidence",
        lambda dimension, goal_type, level: [],
    )
    goal = make_goal(goal_type=GoalType.gain_muscle, equipment_available=EquipmentLevel.gym_completo)
    result = run_workout_agent(goal, llm=FakeModel([]))
    assert result.evidence_sources == []
    # Falls back to the locked gain_muscle prior ("6-10").
    assert all(e.reps == "6-10" for e in result.exercises)
    assert all(e.notes is None or "[Ref:" not in e.notes for e in result.exercises)


def test_assign_sets_reps_clamps_llm_output_to_bounds():
    goal = make_goal(goal_type=GoalType.gain_muscle, experience_level=ExperienceLevel.intermedio)
    state = {
        "goal": goal,
        "assignments": [
            {"day_index": 1, "order_in_day": 1, "grupo_muscular": "pecho", "exercise_nombre": "X"},
        ],
    }
    # LLM returns absurd sets/rest -> must be clamped to sane bounds.
    llm = FakeModel([json.dumps([{"index": 0, "sets": 99, "reps": "8-12", "rest_seconds": 9999, "notes": "cue"}])])
    out = assign_sets_reps(state, llm)
    entry = out["workout"][0]
    assert entry["sets"] == SETS_MAX
    assert entry["rest_seconds"] == REST_MAX_SECONDS
