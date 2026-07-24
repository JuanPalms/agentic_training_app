"""FastAPI router for the Goal/WorkoutPlan/MealPlan API surface (R1/R4).

Calls into ai-engineer's R2 (`run_workout_agent`) and R3 (`generate_meal_plan`)
entry points, defined in ``agentic_training_app.schemas.contracts`` and
implemented in ``agentic_training_app.ai.workout_agent`` /
``agentic_training_app.ai.meal_planner`` respectively. Those two ai-engineer
modules are imported lazily, inside FastAPI dependency-provider functions
(``get_workout_agent_fn`` / ``get_meal_planner_fn``) rather than at module
import time, so:

  1. this router (and therefore the whole app) can be imported/tested even
     before those modules exist or without Bedrock/Pinecone credentials
     configured, and
  2. tests can swap in fakes via ``app.dependency_overrides`` without ever
     triggering the real import.
"""

import logging
import time
import uuid
from collections.abc import Callable

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from agentic_training_app.api.schemas import (
    GoalCreate,
    GoalRead,
    MealPlanRead,
    WorkoutPlanRead,
)
from agentic_training_app.db import get_session
from agentic_training_app.models import (
    Exercise,
    Goal,
    Meal,
    MealPlan,
    Recipe,
    User,
    WorkoutPlan,
    WorkoutPlanExercise,
)
from agentic_training_app.schemas import contracts

logger = logging.getLogger("agentic_training_app.api.goals")

router = APIRouter(tags=["goals"])


# --- ai-engineer boundary: lazy-imported dependency providers --------------


def get_workout_agent_fn() -> Callable[[contracts.GoalData], contracts.WorkoutPlanResult]:
    """Resolves to ai-engineer's ``run_workout_agent`` (R2). Imported lazily
    so this module doesn't hard-fail to import before that module exists.
    Override via ``app.dependency_overrides`` in tests."""
    from agentic_training_app.ai.workout_agent import run_workout_agent

    return run_workout_agent


def get_meal_planner_fn() -> Callable[[contracts.GoalData], contracts.MealPlanResult]:
    """Resolves to ai-engineer's ``generate_meal_plan`` (R3). Same lazy-import
    reasoning as ``get_workout_agent_fn``."""
    from agentic_training_app.ai.meal_planner import generate_meal_plan

    return generate_meal_plan


def _is_workout_generation_error(exc: Exception) -> bool:
    """True for ai-engineer's own, well-understood R2 failure mode
    (`WorkoutGenerationError`) - safe to surface `str(exc)` to the client for
    these, per AI_NOTES.md's recommendation. Any other exception (Bedrock
    outage, etc.) keeps the generic message so internals aren't leaked."""
    from agentic_training_app.ai.workout_agent import WorkoutGenerationError

    return isinstance(exc, WorkoutGenerationError)


def _is_meal_plan_generation_error(exc: Exception) -> bool:
    """Same reasoning as `_is_workout_generation_error`, for R3/R5's
    `MealPlanGenerationError` (covers `RecipeCorpusEmptyError`)."""
    from agentic_training_app.ai.meal_planner import MealPlanGenerationError

    return isinstance(exc, MealPlanGenerationError)


# --- helpers ----------------------------------------------------------------


def _get_or_create_user(session: Session) -> User:
    """Single implicit user for MVP (no auth, ARCHITECTURE.md Section 2)."""
    user = session.exec(select(User)).first()
    if user is None:
        user = User()
        session.add(user)
        session.commit()
        session.refresh(user)
    return user


def _to_goal_data(goal: Goal) -> contracts.GoalData:
    """Builds the ai-engineer-facing GoalData from a persisted Goal row.
    Translates backend-developer's own enum classes to contracts' enum
    classes by value (both mirror the same fixed vocabularies)."""
    return contracts.GoalData(
        goal_type=contracts.GoalType(goal.goal_type.value),
        deadline=goal.deadline,
        timeframe_weeks=goal.timeframe_weeks,
        days_per_week_available=goal.days_per_week_available,
        session_duration_minutes=contracts.SessionDuration(goal.session_duration_minutes.value),
        equipment_available=contracts.EquipmentLevel(goal.equipment_available.value),
        experience_level=contracts.ExperienceLevel(goal.experience_level.value),
        meal_days=goal.meal_days,
        wants_snack=goal.wants_snack,
        cuisine_preferences=list(goal.cuisine_preferences),
        current_weight_kg=goal.current_weight_kg,
        height_cm=goal.height_cm,
        age=goal.age,
        sex=contracts.Sex(goal.sex.value),
        activity_level=contracts.ActivityLevel(goal.activity_level.value),
    )


def _persist_workout_plan(
    session: Session, goal: Goal, result: contracts.WorkoutPlanResult, run_id: str
) -> WorkoutPlan:
    if result.days_count != goal.days_per_week_available:
        logger.error(
            "workout_agent.days_mismatch",
            extra={
                "run_id": run_id,
                "goal_id": goal.id,
                "expected_days": goal.days_per_week_available,
                "actual_days": result.days_count,
            },
        )
        raise HTTPException(
            status_code=502,
            detail=(
                f"Workout agent returned {result.days_count} days, expected "
                f"{goal.days_per_week_available}"
            ),
        )

    workout_plan = WorkoutPlan(
        goal_id=goal.id,
        days_count=result.days_count,
        evidence_sources=[c.model_dump() for c in result.evidence_sources],
    )
    session.add(workout_plan)
    session.commit()
    session.refresh(workout_plan)

    for entry in result.exercises:
        exercise_row = session.exec(
            select(Exercise).where(Exercise.nombre == entry.exercise_nombre)
        ).first()
        if exercise_row is None:
            # Per AC3/the FK-as-defense-in-depth design (ARCHITECTURE.md 3.4):
            # a returned exercise_nombre not in the catalog is a real bug in
            # the agent's output, not something to silently drop.
            logger.error(
                "workout_agent.unknown_exercise",
                extra={
                    "run_id": run_id,
                    "goal_id": goal.id,
                    "exercise_nombre": entry.exercise_nombre,
                },
            )
            session.rollback()
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Workout agent referenced unknown exercise "
                    f"{entry.exercise_nombre!r} not present in the catalog"
                ),
            )
        session.add(
            WorkoutPlanExercise(
                workout_plan_id=workout_plan.id,
                exercise_id=exercise_row.id,
                day_index=entry.day_index,
                order_in_day=entry.order_in_day,
                sets=entry.sets,
                reps=entry.reps,
                rest_seconds=entry.rest_seconds,
                notes=entry.notes,
            )
        )

    session.commit()
    return workout_plan


def _persist_meal_plan(
    session: Session, goal: Goal, result: contracts.MealPlanResult, run_id: str
) -> MealPlan:
    if result.days_count != goal.meal_days:
        logger.error(
            "meal_planner.days_mismatch",
            extra={
                "run_id": run_id,
                "goal_id": goal.id,
                "expected_days": goal.meal_days,
                "actual_days": result.days_count,
            },
        )
        raise HTTPException(
            status_code=502,
            detail=(
                f"Meal planner returned {result.days_count} days, expected "
                f"{goal.meal_days}"
            ),
        )

    goal.computed_tdee_kcal = result.computed_tdee_kcal
    goal.computed_target_kcal = result.computed_target_kcal
    goal.computed_protein_target_g = result.computed_protein_target_g
    session.add(goal)

    meal_plan = MealPlan(
        goal_id=goal.id,
        days_count=result.days_count,
        target_kcal_per_day=result.computed_target_kcal,
        target_protein_g_per_day=result.target_protein_g_per_day,
    )
    session.add(meal_plan)
    session.commit()
    session.refresh(meal_plan)

    for entry in result.meals:
        # Dedup by (name, cuisine) rather than pinecone_id (ARCHITECTURE.md
        # 4.2 - either dedup or always-insert is acceptable; dedup avoids
        # re-storing identical base recipe data every time the same recipe is
        # served again). pinecone_id is now optional (Draft v8, contracts.py)
        # so it can no longer serve as a reliable dedup key - multiple
        # distinct recipes could all have `pinecone_id=None`, and matching on
        # `Recipe.pinecone_id == None` would incorrectly collapse them into a
        # single row via SQL's `IS NULL` semantics.
        recipe_row = session.exec(
            select(Recipe)
            .where(Recipe.name == entry.name)
            .where(Recipe.cuisine == entry.cuisine)
        ).first()
        if recipe_row is None:
            recipe_row = Recipe(
                pinecone_id=entry.pinecone_id,
                source_cookbook=entry.source_cookbook,
                name=entry.name,
                cuisine=entry.cuisine,
                base_kcal=entry.base_kcal,
                base_protein_g=entry.base_protein_g,
                base_carbs_g=entry.base_carbs_g,
                base_fat_g=entry.base_fat_g,
                nutrition_source=entry.nutrition_source,
                # Base (dedup-safe) ingredient list on the shared Recipe row;
                # the per-slot adapted list goes on the Meal row below.
                ingredients_summary=entry.base_ingredients_summary,
            )
            session.add(recipe_row)
            session.commit()
            session.refresh(recipe_row)

        session.add(
            Meal(
                meal_plan_id=meal_plan.id,
                recipe_id=recipe_row.id,
                day_index=entry.day_index,
                slot=entry.slot,
                recipe_catalog_nombre=entry.recipe_catalog_nombre,
                is_generated=entry.is_generated,
                adapted_kcal=entry.adapted_kcal,
                adapted_protein_g=entry.adapted_protein_g,
                adapted_carbs_g=entry.adapted_carbs_g,
                adapted_fat_g=entry.adapted_fat_g,
                # Per-slot adapted ingredient list + prep steps (see Meal model).
                ingredients_summary=entry.ingredients_summary,
                prep_text=entry.prep_text,
                adaptation_notes=entry.adaptation_notes,
            )
        )

    session.commit()
    return meal_plan


def _workout_plan_to_read(session: Session, workout_plan: WorkoutPlan) -> WorkoutPlanRead:
    rows = session.exec(
        select(WorkoutPlanExercise, Exercise)
        .where(WorkoutPlanExercise.workout_plan_id == workout_plan.id)
        .where(WorkoutPlanExercise.exercise_id == Exercise.id)
        .order_by(WorkoutPlanExercise.day_index, WorkoutPlanExercise.order_in_day)
    ).all()
    return WorkoutPlanRead(
        id=workout_plan.id,
        goal_id=workout_plan.goal_id,
        created_at=workout_plan.created_at,
        days_count=workout_plan.days_count,
        evidence_sources=workout_plan.evidence_sources or [],
        exercises=[
            {
                "day_index": wpe.day_index,
                "order_in_day": wpe.order_in_day,
                "sets": wpe.sets,
                "reps": wpe.reps,
                "rest_seconds": wpe.rest_seconds,
                "notes": wpe.notes,
                "exercise": ex,
            }
            for wpe, ex in rows
        ],
    )


def _meal_plan_to_read(session: Session, meal_plan: MealPlan) -> MealPlanRead:
    rows = session.exec(
        select(Meal, Recipe)
        .where(Meal.meal_plan_id == meal_plan.id)
        .where(Meal.recipe_id == Recipe.id)
        .order_by(Meal.day_index, Meal.slot)
    ).all()
    return MealPlanRead(
        id=meal_plan.id,
        goal_id=meal_plan.goal_id,
        created_at=meal_plan.created_at,
        days_count=meal_plan.days_count,
        target_kcal_per_day=meal_plan.target_kcal_per_day,
        target_protein_g_per_day=meal_plan.target_protein_g_per_day,
        meals=[
            {
                "day_index": meal.day_index,
                "slot": meal.slot,
                "recipe_catalog_nombre": meal.recipe_catalog_nombre,
                "is_generated": meal.is_generated,
                "adapted_kcal": meal.adapted_kcal,
                "adapted_protein_g": meal.adapted_protein_g,
                "adapted_carbs_g": meal.adapted_carbs_g,
                "adapted_fat_g": meal.adapted_fat_g,
                "ingredients_summary": meal.ingredients_summary,
                "prep_text": meal.prep_text,
                "adaptation_notes": meal.adaptation_notes,
                "recipe": recipe,
            }
            for meal, recipe in rows
        ],
    )


def _goal_to_read(session: Session, goal: Goal) -> GoalRead:
    workout_plan = session.exec(
        select(WorkoutPlan).where(WorkoutPlan.goal_id == goal.id)
    ).first()
    meal_plan = session.exec(select(MealPlan).where(MealPlan.goal_id == goal.id)).first()

    return GoalRead(
        id=goal.id,
        created_at=goal.created_at,
        goal_type=goal.goal_type,
        deadline=goal.deadline,
        timeframe_weeks=goal.timeframe_weeks,
        days_per_week_available=goal.days_per_week_available,
        session_duration_minutes=goal.session_duration_minutes,
        equipment_available=goal.equipment_available,
        experience_level=goal.experience_level,
        meal_days=goal.meal_days,
        wants_snack=goal.wants_snack,
        cuisine_preferences=goal.cuisine_preferences,
        current_weight_kg=goal.current_weight_kg,
        height_cm=goal.height_cm,
        age=goal.age,
        sex=goal.sex,
        activity_level=goal.activity_level,
        computed_tdee_kcal=goal.computed_tdee_kcal,
        computed_target_kcal=goal.computed_target_kcal,
        computed_protein_target_g=goal.computed_protein_target_g,
        workout_plan=_workout_plan_to_read(session, workout_plan) if workout_plan else None,
        meal_plan=_meal_plan_to_read(session, meal_plan) if meal_plan else None,
    )


# --- routes -------------------------------------------------------------


@router.post("/goals", response_model=GoalRead, status_code=201)
def create_goal(
    payload: GoalCreate,
    session: Session = Depends(get_session),
    run_workout_agent: Callable[[contracts.GoalData], contracts.WorkoutPlanResult] = Depends(
        get_workout_agent_fn
    ),
    generate_meal_plan: Callable[[contracts.GoalData], contracts.MealPlanResult] = Depends(
        get_meal_planner_fn
    ),
) -> GoalRead:
    """Persists a Goal, then blocks synchronously for R2 (workout agent) and
    R3 (meal RAG) generation before returning both plans in one response
    (SPEC.md R1's confirmed synchronous-generation tradeoff)."""
    run_id = uuid.uuid4().hex

    user = _get_or_create_user(session)

    goal = Goal(user_id=user.id, **payload.model_dump())
    session.add(goal)
    session.commit()
    session.refresh(goal)

    logger.info(
        "goal_create.start",
        extra={"run_id": run_id, "goal_id": goal.id, "goal_type": goal.goal_type},
    )

    goal_data = _to_goal_data(goal)

    t0 = time.monotonic()
    logger.info("workout_agent.start", extra={"run_id": run_id, "goal_id": goal.id})
    try:
        workout_result = run_workout_agent(goal_data)
    except Exception as exc:
        logger.exception(
            "workout_agent.failed",
            extra={"run_id": run_id, "goal_id": goal.id, "elapsed_s": time.monotonic() - t0},
        )
        detail = (
            f"Workout plan generation failed: {exc}"
            if _is_workout_generation_error(exc)
            else "Workout plan generation failed"
        )
        raise HTTPException(status_code=502, detail=detail) from None
    logger.info(
        "workout_agent.end",
        extra={"run_id": run_id, "goal_id": goal.id, "elapsed_s": time.monotonic() - t0},
    )

    t1 = time.monotonic()
    logger.info("meal_planner.start", extra={"run_id": run_id, "goal_id": goal.id})
    try:
        meal_result = generate_meal_plan(goal_data)
    except Exception as exc:
        logger.exception(
            "meal_planner.failed",
            extra={"run_id": run_id, "goal_id": goal.id, "elapsed_s": time.monotonic() - t1},
        )
        detail = (
            f"Meal plan generation failed: {exc}"
            if _is_meal_plan_generation_error(exc)
            else "Meal plan generation failed"
        )
        raise HTTPException(status_code=502, detail=detail) from None
    logger.info(
        "meal_planner.end",
        extra={"run_id": run_id, "goal_id": goal.id, "elapsed_s": time.monotonic() - t1},
    )

    _persist_workout_plan(session, goal, workout_result, run_id)
    _persist_meal_plan(session, goal, meal_result, run_id)

    session.refresh(goal)
    logger.info(
        "goal_create.end",
        extra={"run_id": run_id, "goal_id": goal.id, "elapsed_s": time.monotonic() - t0},
    )
    return _goal_to_read(session, goal)


@router.get("/goals/{goal_id}", response_model=GoalRead)
def get_goal(goal_id: int, session: Session = Depends(get_session)) -> GoalRead:
    goal = session.get(Goal, goal_id)
    if goal is None:
        raise HTTPException(status_code=404, detail="Goal not found")
    return _goal_to_read(session, goal)


@router.get("/goals/{goal_id}/workout-plan", response_model=WorkoutPlanRead)
def get_workout_plan(goal_id: int, session: Session = Depends(get_session)) -> WorkoutPlanRead:
    goal = session.get(Goal, goal_id)
    if goal is None:
        raise HTTPException(status_code=404, detail="Goal not found")
    workout_plan = session.exec(
        select(WorkoutPlan).where(WorkoutPlan.goal_id == goal_id)
    ).first()
    if workout_plan is None:
        raise HTTPException(status_code=404, detail="Workout plan not found")
    return _workout_plan_to_read(session, workout_plan)


@router.get("/goals/{goal_id}/meal-plan", response_model=MealPlanRead)
def get_meal_plan(goal_id: int, session: Session = Depends(get_session)) -> MealPlanRead:
    goal = session.get(Goal, goal_id)
    if goal is None:
        raise HTTPException(status_code=404, detail="Goal not found")
    meal_plan = session.exec(select(MealPlan).where(MealPlan.goal_id == goal_id)).first()
    if meal_plan is None:
        raise HTTPException(status_code=404, detail="Meal plan not found")
    return _meal_plan_to_read(session, meal_plan)
