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
from agentic_training_app.ai.training_evidence import EvidenceCard, select_evidence
from agentic_training_app.schemas.contracts import (
    EvidenceCitation,
    GoalData,
    WorkoutExerciseResult,
    WorkoutPlanResult,
)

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

# --- Sets/reps/rest scheme per goal_type (SPEC.md R2 step 3). This is the
# PRIOR and the deterministic repair fallback. As of the evidence-integration
# work, a matching card from the curated training-science corpus
# (`training_evidence.py`) may override the reps/rest of this prior within the
# physiological bounds below; if no card matches (or the corpus is absent),
# this scheme is used verbatim, exactly as before - best-effort enrichment,
# never a hard dependency. `sets` is never evidence-overridden here (the corpus
# carries rep-range/rest recommendations, not per-exercise set counts). ---
GOAL_TYPE_SCHEME: dict[str, dict] = {
    "lose_weight": {"sets": 3, "reps": "12-15", "rest_seconds": 45},
    "gain_muscle": {"sets": 4, "reps": "6-10", "rest_seconds": 90},
    "recomposition": {"sets": 3, "reps": "8-12", "rest_seconds": 60},
}

# Physiological validation bounds - the "within limits" guardrail for the
# evidence-informed adjustment (the user-chosen "adjust within bounds" model).
# Any reps/rest/sets that would fall outside these is clamped or replaced by
# the effective-scheme fallback, so nonsensical values can never reach the
# user regardless of what the LLM or a mis-authored evidence card produces.
REST_MIN_SECONDS = 15
REST_MAX_SECONDS = 300
SETS_MIN = 1
SETS_MAX = 6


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
    evidence_citations: list[EvidenceCitation]  # reps/rest (and later split) backing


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

    # Phase 2: bias the split toward current training-science evidence
    # (`split` dimension) - chiefly the ~2x/week per-muscle frequency finding.
    # Best-effort: no card / no corpus => the prompt/`_default_split` behave
    # exactly as before. Citations are accumulated onto the plan (deduped with
    # the reps_rest citations added later by `assign_sets_reps`).
    split_cards = select_evidence("split", goal.goal_type.value, goal.experience_level.value)
    _add_citations(state, split_cards)
    if split_cards:
        evidence_block = (
            " Follow current training-science evidence when distributing the groups: "
            + " ".join(f'"{c.afirmacion}"' for c in split_cards)
            + " In particular, when the number of training days allows, distribute each major "
            "muscle group across about two sessions per week rather than only once."
        )
    else:
        evidence_block = ""

    system = (
        "You are a strength-training programming assistant. Respond with ONLY a JSON "
        "object, no prose, no markdown fences."
    )
    user = (
        f"Propose a muscle-group split across {days} training day(s) for a goal of type "
        f"'{goal.goal_type.value}'. You may ONLY use these muscle groups (verbatim): "
        f"{available_groups}. Avoid identical days unless there are only 1-2 training days.{evidence_block} "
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


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _card_to_citation(card: EvidenceCard) -> EvidenceCitation:
    """Converts a matched `EvidenceCard` into the `EvidenceCitation` surfaced
    on `WorkoutPlanResult.evidence_sources`. Shared by `propose_split` (split
    dimension) and `assign_sets_reps` (reps_rest dimension)."""

    return EvidenceCitation(
        id=card.id,
        dimension=card.dimension,
        afirmacion=card.afirmacion,
        titulo=card.cita.titulo,
        autores=card.cita.autores,
        anio=card.cita.anio,
        fuente=card.cita.fuente,
        doi=card.cita.doi,
    )


def _add_citations(state: _State, cards: list[EvidenceCard]) -> None:
    """Accumulates citations from `cards` onto `state['evidence_citations']`
    across graph nodes (propose_split then assign_sets_reps both contribute),
    deduped by card id so the same source isn't listed twice."""

    existing = state.setdefault("evidence_citations", [])
    seen = {c.id for c in existing}
    for card in cards:
        if card.id not in seen:
            existing.append(_card_to_citation(card))
            seen.add(card.id)


def _short_cite(card: EvidenceCard) -> str:
    """A compact human-readable citation tag for an exercise's `notes` (e.g.
    "Schoenfeld et al. 2017"), derived from the card's citation."""

    autores = card.cita.autores or card.cita.titulo
    first = autores.split(",")[0].strip()
    if "," in autores or " y " in autores.lower() or "et al" in autores.lower():
        first = f"{first} et al."
    anio = f" {card.cita.anio}" if card.cita.anio else ""
    return f"{first}{anio}"


def _effective_scheme_and_evidence(
    goal_type: str, experience_level: str
) -> tuple[dict, list[EvidenceCard]]:
    """Builds the effective sets/reps/rest prior for this Goal by starting from
    the locked `GOAL_TYPE_SCHEME` and overriding reps/rest with the PRIMARY
    matching evidence card (the first `select_evidence` returns), if any. The
    rest override is clamped to the physiological bounds so a mis-authored card
    can't push it out of range. Returns `(effective_scheme, matched_cards)`;
    `matched_cards` is empty when no card applies, in which case the scheme is
    the untouched `GOAL_TYPE_SCHEME` (the pre-evidence behavior)."""

    scheme = dict(GOAL_TYPE_SCHEME[goal_type])
    cards = select_evidence("reps_rest", goal_type, experience_level)
    if cards:
        params = cards[0].parametros
        if params.reps_min and params.reps_max:
            scheme["reps"] = f"{params.reps_min}-{params.reps_max}"
        if params.rest_seconds:
            scheme["rest_seconds"] = _clamp(params.rest_seconds, REST_MIN_SECONDS, REST_MAX_SECONDS)
    return scheme, cards


def assign_sets_reps(state: _State, llm: ChatModel) -> _State:
    goal = state["goal"]
    assignments = state["assignments"]
    scheme, cards = _effective_scheme_and_evidence(
        goal.goal_type.value, goal.experience_level.value
    )

    # Accumulate the matched reps_rest evidence onto the plan-level citations
    # (propose_split may have already added split citations), plus a compact
    # tag for per-exercise notes. Empty when no card matched (best-effort).
    _add_citations(state, cards)
    cite_tag = f" [Ref: {_short_cite(cards[0])}]" if cards else ""

    # The evidence block passed to the LLM: the effective prior plus, when
    # available, the primary card's plain-language claim so the model adjusts
    # within the evidence rather than improvising.
    if cards:
        evidence_block = (
            f" This scheme is informed by current training-science evidence: "
            f"\"{cards[0].afirmacion}\" Keep reps and rest consistent with it."
        )
    else:
        evidence_block = ""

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
        f"Goal type: '{goal.goal_type.value}'. Baseline scheme for this goal type: {scheme}.{evidence_block} "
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
        # Fall back to the effective (evidence-informed) scheme for any field
        # the LLM omitted/mangled, then clamp to physiological bounds so the
        # "adjust within limits" guarantee holds regardless of LLM output.
        if not isinstance(sets, int) or sets <= 0:
            sets = scheme["sets"]
        sets = _clamp(sets, SETS_MIN, SETS_MAX)
        if not isinstance(reps, str) or not reps.strip():
            reps = scheme["reps"]
        if not isinstance(rest_seconds, int) or rest_seconds <= 0:
            rest_seconds = scheme["rest_seconds"]
        rest_seconds = _clamp(rest_seconds, REST_MIN_SECONDS, REST_MAX_SECONDS)
        if not isinstance(notes, str) or not notes.strip():
            notes = None
        # Attach the compact evidence tag so the backing is visible right next
        # to each exercise (the full citations live on the plan-level
        # `evidence_sources`).
        if cite_tag:
            notes = (notes + cite_tag) if notes else cite_tag.strip()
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
    return WorkoutPlanResult(
        days_count=days,
        exercises=exercises,
        evidence_sources=state.get("evidence_citations", []),
    )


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
