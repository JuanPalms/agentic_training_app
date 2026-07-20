"""R2 - WorkoutPlan generation, agentic/multi-step (LangGraph), per SPEC.md R2 /
ARCHITECTURE.md Section 7. Public entry point: `run_workout_agent(goal)`.

Graph structure (see AI_NOTES.md for the full write-up):

    propose_split -> assign_exercises -> assign_sets_reps -> validate_and_finalize -> END

Each of the first three nodes makes one Bedrock call and is followed inline by
a deterministic, code-level repair pass (never another LLM retry loop) so the
graph always terminates with valid output. `validate_and_finalize` is the
required code-level validation step (ARCHITECTURE.md R2 step 4): it re-checks
catalog membership and the equipment/experience ordinal constraint across the
*entire* plan regardless of what the earlier repair passes already fixed, and
raises `WorkoutGenerationError` rather than returning invalid data if,
somehow, a structural invariant still doesn't hold (this should never trigger
in practice given the deterministic fallbacks, but it is the explicit
"fail loudly, don't fabricate" backstop requested for R2/R5 error handling).
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agentic_training_app.ai.catalog import (
    CatalogExercise,
    MUSCLE_GROUPS,
    filter_catalog,
    index_by_nombre,
    load_catalog,
    satisfies_constraints,
)
from agentic_training_app.ai.llm import ChatModel, LLMOutputParseError, call_llm_json, get_chat_model
from agentic_training_app.schemas.contracts import GoalData, WorkoutExerciseResult, WorkoutPlanResult

# --- Session-duration -> exercise-count mapping (SPEC.md R2 / AC7). ---
# Rationale (documented in full in AI_NOTES.md): ~10-15 min/exercise including
# warm-up set(s), working sets and inter-set rest at typical rep ranges, so
# each +30 minutes of session time buys roughly 2 more exercise slots.
EXERCISES_PER_DAY_BY_DURATION: dict[int, int] = {
    30: 4,
    60: 6,
    90: 8,
    120: 10,
}

# --- Sets/reps/rest scheme per goal_type (SPEC.md R2 step 3), used both as the
# instruction given to the LLM and as the deterministic repair fallback. ---
GOAL_TYPE_SCHEME: dict[str, dict] = {
    "lose_weight": {"sets": 3, "reps": "12-15", "rest_seconds": 45},
    "gain_muscle": {"sets": 4, "reps": "6-10", "rest_seconds": 90},
    "recomposition": {"sets": 3, "reps": "8-12", "rest_seconds": 60},
}


class WorkoutGenerationError(RuntimeError):
    """Raised when R2 cannot produce a valid WorkoutPlan even after
    deterministic repair. Backend-developer should treat this as a 5xx -
    it indicates a bug (e.g. a Goal/equipment combination with zero valid
    exercises in any muscle group), not a user input error (invalid Goal
    fields are already rejected by backend-developer's Pydantic validation
    before R2 ever runs)."""


class _State(TypedDict, total=False):
    goal: GoalData
    catalog: list[CatalogExercise]
    available_groups: list[str]
    exercises_per_day: int
    muscle_split: dict[int, list[str]]
    assignments: list[dict]  # day_index, order_in_day, grupo_muscular, exercise_nombre
    workout: list[dict]  # assignments + sets/reps/rest_seconds/notes


def _exercises_per_day(session_duration_minutes: int) -> int:
    return EXERCISES_PER_DAY_BY_DURATION.get(int(session_duration_minutes), 6)


def _available_muscle_groups(catalog: list[CatalogExercise], equipment: str, level: str) -> list[str]:
    """Muscle groups with at least one exercise the Goal is actually allowed to
    use. Some groups (e.g. `pantorrillas`) have zero `casa`-equipment entries -
    they must be excluded from the split entirely for such Goals rather than
    causing a repair step to fail to find a substitute."""

    groups = []
    for g in MUSCLE_GROUPS:
        if filter_catalog(catalog, equipment, level, grupo_muscular=g):
            groups.append(g)
    return groups


def _default_split(available_groups: list[str], days: int) -> dict[int, list[str]]:
    """Deterministic fallback split - always produces exactly `days` non-empty
    entries, using only groups the Goal is actually allowed to use."""

    n = len(available_groups)
    if n == 0:
        raise WorkoutGenerationError(
            "No muscle group has any exercise satisfying this Goal's equipment/experience "
            "level constraints - cannot build a WorkoutPlan."
        )
    split: dict[int, list[str]] = {}
    if days <= 2:
        for d in range(1, days + 1):
            split[d] = list(available_groups)
        return split
    per_day = max(1, round(n / days)) if days <= n else 1
    for d in range(1, days + 1):
        start = (d - 1) % n
        split[d] = [available_groups[(start + k) % n] for k in range(per_day)]
    return split


def _validate_split(raw: Any, days: int, available_groups: list[str]) -> dict[int, list[str]] | None:
    if not isinstance(raw, dict):
        return None
    result: dict[int, list[str]] = {}
    for d in range(1, days + 1):
        value = raw.get(str(d), raw.get(d))
        if not isinstance(value, list) or not value:
            return None
        groups = [g for g in value if g in available_groups]
        if not groups:
            return None
        result[d] = groups
    return result


def propose_split(state: _State, llm: ChatModel) -> _State:
    goal = state["goal"]
    available_groups = state["available_groups"]
    days = goal.days_per_week_available

    system = (
        "You are a strength-training programming assistant. Respond with ONLY a JSON "
        "object, no prose, no markdown fences."
    )
    user = (
        f"Propose a muscle-group split across {days} training day(s) for a goal of type "
        f"'{goal.goal_type.value}'. You may ONLY use these muscle groups (verbatim): "
        f"{available_groups}. Avoid identical days unless there are only 1-2 training days. "
        f'Respond as a JSON object mapping day number (as a string, "1".."{days}") to a '
        f'non-empty list of muscle group strings, e.g. {{"1": ["pecho", "espalda"], "2": [...]}}.'
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError:
        raw = None

    split = _validate_split(raw, days, available_groups)
    if split is None:
        split = _default_split(available_groups, days)

    state["muscle_split"] = split
    return state


def _fallback_exercise_for_group(
    group: str,
    catalog_by_group: dict[str, list[CatalogExercise]],
    used_nombres_today: set[str],
) -> str:
    candidates = catalog_by_group.get(group, [])
    if not candidates:
        raise WorkoutGenerationError(f"No valid exercise available for muscle group '{group}'.")
    unused = [c for c in candidates if c.nombre not in used_nombres_today]
    pick = unused[0] if unused else candidates[0]
    return pick.nombre


def assign_exercises(state: _State, llm: ChatModel) -> _State:
    goal = state["goal"]
    catalog = state["catalog"]
    split = state["muscle_split"]
    exercises_per_day = state["exercises_per_day"]

    catalog_by_group: dict[str, list[CatalogExercise]] = {
        g: filter_catalog(catalog, goal.equipment_available.value, goal.experience_level.value, grupo_muscular=g)
        for g in MUSCLE_GROUPS
    }
    candidates_by_group_names = {g: [c.nombre for c in cs] for g, cs in catalog_by_group.items()}

    system = (
        "You are a strength-training programming assistant. Respond with ONLY a JSON "
        "object, no prose, no markdown fences."
    )
    day_specs = {
        str(day): {"muscle_groups": groups, "exercise_count": exercises_per_day}
        for day, groups in split.items()
    }
    user = (
        f"For each training day below, choose exactly `exercise_count` exercises, picked ONLY "
        f"verbatim from the candidate list of the day's muscle group(s) - never invent a name. "
        f"Distribute exercises across the day's muscle groups reasonably, avoid repeating the "
        f"same exercise twice within one day when enough candidates exist.\n\n"
        f"Days and target counts: {day_specs}\n\n"
        f"Valid candidate exercises per muscle group: {candidates_by_group_names}\n\n"
        f'Respond as a JSON object: {{"1": [{{"exercise_nombre": "...", "grupo_muscular": "..."}}, ...], "2": [...]}}, '
        f"with exactly `exercise_count` items per day."
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError:
        raw = None

    assignments: list[dict] = []
    for day, groups in split.items():
        day_items: list[dict] = []
        raw_day = None
        if isinstance(raw, dict):
            raw_day = raw.get(str(day), raw.get(day))
        used_today: set[str] = set()
        if isinstance(raw_day, list):
            for item in raw_day:
                if len(day_items) >= exercises_per_day:
                    break
                if not isinstance(item, dict):
                    continue
                nombre = item.get("exercise_nombre")
                group = item.get("grupo_muscular") if item.get("grupo_muscular") in groups else groups[0]
                candidates = catalog_by_group.get(group, [])
                is_valid = isinstance(nombre, str) and any(c.nombre == nombre for c in candidates)
                if is_valid:
                    day_items.append({"grupo_muscular": group, "exercise_nombre": nombre})
                    used_today.add(nombre)
        # Repair: pad/replace up to exercises_per_day, cycling across the day's groups.
        gi = 0
        while len(day_items) < exercises_per_day:
            group = groups[gi % len(groups)]
            nombre = _fallback_exercise_for_group(group, catalog_by_group, used_today)
            day_items.append({"grupo_muscular": group, "exercise_nombre": nombre})
            used_today.add(nombre)
            gi += 1
        for order, item in enumerate(day_items, start=1):
            assignments.append(
                {
                    "day_index": day,
                    "order_in_day": order,
                    "grupo_muscular": item["grupo_muscular"],
                    "exercise_nombre": item["exercise_nombre"],
                }
            )

    state["assignments"] = assignments
    return state


def assign_sets_reps(state: _State, llm: ChatModel) -> _State:
    goal = state["goal"]
    assignments = state["assignments"]
    scheme = GOAL_TYPE_SCHEME[goal.goal_type.value]

    system = (
        "You are a strength-training programming assistant. Respond with ONLY a JSON array, "
        "no prose, no markdown fences."
    )
    flat = [
        {
            "index": i,
            "day_index": a["day_index"],
            "exercise_nombre": a["exercise_nombre"],
            "grupo_muscular": a["grupo_muscular"],
        }
        for i, a in enumerate(assignments)
    ]
    user = (
        f"Goal type: '{goal.goal_type.value}'. Baseline scheme for this goal type: {scheme}. "
        f"For each exercise below, assign sets (int), reps (string, may be a range like '8-12' "
        f"or a scheme like 'AMRAP'), rest_seconds (int), and an optional short `notes` string "
        f"(tempo/cue), consistent with the baseline scheme (some variation across exercises is "
        f"fine, e.g. isolation work can use higher reps/shorter rest than compound lifts).\n\n"
        f"Exercises: {flat}\n\n"
        f'Respond as a JSON array of objects, one per exercise, in the same order, each like: '
        f'{{"index": <int>, "sets": <int>, "reps": "<string>", "rest_seconds": <int>, "notes": "<string or null>"}}.'
    )
    try:
        raw = call_llm_json(llm, system, user)
    except LLMOutputParseError:
        raw = None

    by_index: dict[int, dict] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("index"), int):
                by_index[item["index"]] = item

    workout: list[dict] = []
    for i, a in enumerate(assignments):
        entry = by_index.get(i, {})
        sets = entry.get("sets")
        reps = entry.get("reps")
        rest_seconds = entry.get("rest_seconds")
        notes = entry.get("notes")
        if not isinstance(sets, int) or sets <= 0:
            sets = scheme["sets"]
        if not isinstance(reps, str) or not reps.strip():
            reps = scheme["reps"]
        if not isinstance(rest_seconds, int) or rest_seconds <= 0:
            rest_seconds = scheme["rest_seconds"]
        if not isinstance(notes, str) or not notes.strip():
            notes = None
        workout.append({**a, "sets": sets, "reps": reps, "rest_seconds": rest_seconds, "notes": notes})

    state["workout"] = workout
    return state


def validate_and_finalize(state: _State) -> WorkoutPlanResult:
    goal = state["goal"]
    catalog_index = index_by_nombre(state["catalog"])
    workout = state["workout"]
    days = goal.days_per_week_available

    by_day: dict[int, list[dict]] = {d: [] for d in range(1, days + 1)}
    for item in workout:
        by_day.setdefault(item["day_index"], []).append(item)

    errors: list[str] = []
    for d in range(1, days + 1):
        if not by_day.get(d):
            errors.append(f"day {d} has no exercises")

    for item in workout:
        exercise = catalog_index.get(item["exercise_nombre"])
        if exercise is None:
            errors.append(f"exercise '{item['exercise_nombre']}' not found in catalog")
            continue
        if not satisfies_constraints(exercise, goal.equipment_available.value, goal.experience_level.value):
            errors.append(
                f"exercise '{item['exercise_nombre']}' violates equipment/level constraint "
                f"for this Goal"
            )
        if not (isinstance(item.get("sets"), int) and item["sets"] > 0):
            errors.append(f"exercise '{item['exercise_nombre']}' missing valid sets")
        if not (isinstance(item.get("reps"), str) and item["reps"].strip()):
            errors.append(f"exercise '{item['exercise_nombre']}' missing valid reps")
        if not (isinstance(item.get("rest_seconds"), int) and item["rest_seconds"] > 0):
            errors.append(f"exercise '{item['exercise_nombre']}' missing valid rest_seconds")

    if errors:
        # Should not happen given the deterministic repairs in earlier nodes -
        # fail loudly rather than silently returning a plan that violates R2's
        # hard constraints (AC3/AC5).
        raise WorkoutGenerationError(
            "WorkoutPlan failed final code-level validation: " + "; ".join(errors)
        )

    exercises = [
        WorkoutExerciseResult(
            day_index=item["day_index"],
            order_in_day=item["order_in_day"],
            exercise_nombre=item["exercise_nombre"],
            sets=item["sets"],
            reps=item["reps"],
            rest_seconds=item["rest_seconds"],
            notes=item.get("notes"),
        )
        for item in workout
    ]
    return WorkoutPlanResult(days_count=days, exercises=exercises)


def build_graph(llm: ChatModel):
    graph = StateGraph(_State)
    graph.add_node("propose_split", lambda s: propose_split(s, llm))
    graph.add_node("assign_exercises", lambda s: assign_exercises(s, llm))
    graph.add_node("assign_sets_reps", lambda s: assign_sets_reps(s, llm))
    graph.set_entry_point("propose_split")
    graph.add_edge("propose_split", "assign_exercises")
    graph.add_edge("assign_exercises", "assign_sets_reps")
    graph.add_edge("assign_sets_reps", END)
    return graph.compile()


def run_workout_agent(goal: GoalData, llm: ChatModel | None = None) -> WorkoutPlanResult:
    """R2 entry point per contracts.py. `llm` is an optional injection point
    (defaults to a real Bedrock ChatBedrock instance) so tests can pass a fake
    chat model without touching AWS credentials."""

    llm = llm or get_chat_model()
    catalog = load_catalog()
    available_groups = _available_muscle_groups(
        catalog, goal.equipment_available.value, goal.experience_level.value
    )
    if not available_groups:
        raise WorkoutGenerationError(
            "This Goal's equipment/experience level combination has zero valid exercises "
            "in every muscle group - cannot generate a WorkoutPlan."
        )

    initial_state: _State = {
        "goal": goal,
        "catalog": catalog,
        "available_groups": available_groups,
        "exercises_per_day": _exercises_per_day(goal.session_duration_minutes.value),
    }

    graph = build_graph(llm)
    final_state = graph.invoke(initial_state)
    return validate_and_finalize(final_state)
