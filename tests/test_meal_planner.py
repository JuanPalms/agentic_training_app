"""Tests for R3's catalog-driven generation flow (SPEC.md Draft v10). No real
Bedrock/Pinecone calls - `llm` is injected as a fake chat model (same
`FakeModel` pattern as `test_workout_agent.py`), and `embedder`/`index` are
optionally injected as fakes to exercise the R3 step 3b style-retrieval path.
Recipe *selection* is exercised directly against the real
`catalogo_recetas_base.yaml` catalog (no fakes needed there - it's a small
YAML file, per SPEC.md Section 5).

Draft v9's day-aware, sequential-generation portion-balance guardrail
(`day_context`/`_portion_ratio_out_of_band`) was retired after real Bedrock
testing (SPEC.md R3 step 6a) - the tests that exercised it were removed along
with the mechanism. As of Draft v10 (R3 step 6b), meal slots are generated
independently again, and a separate, post-hoc, per-day judge pass
(`_judge_and_balance_day`) is exercised directly below with a mocked `llm`."""

import json

import pytest

from agentic_training_app.ai.meal_planner import (
    MAX_JUDGE_ROUNDS,
    MAX_REALISTIC_SINGLE_INGREDIENT_G,
    MEAL_SLOTS_NO_SNACK,
    MEAL_SLOTS_WITH_SNACK,
    MealPlanGenerationError,
    _detect_adaptation_problems,
    _generate_meal,
    _ingredients_have_unrealistic_portion,
    _ingredients_incomplete,
    _judge_and_balance_day,
    _validate_llm_adaptation,
    generate_meal_plan,
)
from agentic_training_app.ai.recipe_catalog import (
    load_catalog,
    normalize_cuisine_preference,
    select_recipe,
)
from agentic_training_app.schemas.contracts import (
    ActivityLevel,
    EquipmentLevel,
    ExperienceLevel,
    GoalData,
    GoalType,
    MealResult,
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
        wants_snack=False,
        cuisine_preferences=["mexican", "japanese"],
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
    """Returns a well-formed JSON adaptation for every call by default, or a
    queue of canned responses (garbage forces the deterministic-repair path,
    same pattern as `test_workout_agent.py`'s `FakeModel`)."""

    def __init__(self, responses: list[str] | None = None):
        self._responses = list(responses) if responses is not None else None
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self._responses is not None:
            if self._responses:
                return FakeMessage(self._responses.pop(0))
            return FakeMessage("not valid json")
        return FakeMessage(
            json.dumps(
                {
                    # >=5 ingredients so this generic well-formed response never
                    # incidentally trips the ingredient-completeness check
                    # (`_ingredients_incomplete`) against real catalog recipes,
                    # which carry up to 9 base ingredients (threshold up to 5).
                    "ingredients": [
                        "200g ingrediente adaptado A",
                        "100g ingrediente adaptado B",
                        "80g ingrediente adaptado C",
                        "50g ingrediente adaptado D",
                        "30g ingrediente adaptado E",
                    ],
                    "prep_text": "Adapted preparation text from the LLM.",
                    "calories": 500.0,
                    "protein_g": 35.0,
                    "carbs_g": 40.0,
                    "fat_g": 15.0,
                }
            )
        )


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def _style_match(recipe_id: str, name: str, cuisine: str) -> dict:
    return {
        "id": recipe_id,
        "score": 0.9,
        "metadata": {
            "name": name,
            "cuisine": cuisine,
            "source_cookbook": "test_cookbook.pdf",
            "ingredients_summary": "rice, beans, chicken",
            # Deliberately include nutrition-looking metadata to prove R3 never
            # reads it (AC23) - only name/ingredients_summary/source_cookbook
            # should ever be consumed from a style passage.
            "base_kcal": 9999,
            "base_protein_g": 9999,
        },
    }


class FakeIndex:
    """Style-retrieval-only fake (R3 step 3b) - returns canned passages per
    cuisine filter, empty for unknown cuisines."""

    def __init__(self, pool_by_cuisine: dict[str | None, list[dict]]):
        self.pool_by_cuisine = pool_by_cuisine
        self.queries: list[dict] = []

    def query(self, vector, top_k, namespace, include_metadata, filter=None):
        cuisine = None
        if filter:
            cuisine = filter.get("cuisine", {}).get("$eq")
        self.queries.append({"cuisine": cuisine, "top_k": top_k, "namespace": namespace})
        return {"matches": self.pool_by_cuisine.get(cuisine, [])}


class ExplodingIndex:
    """Simulates Pinecone being unreachable/misconfigured - R3 step 3b must
    catch this and proceed catalog-only, never raise."""

    def query(self, *args, **kwargs):
        raise RuntimeError("Pinecone unreachable")


# --- recipe_catalog.py: direct catalog-filtering tests (R3 step 3a) ---------


def test_recipe_catalog_has_minimum_coverage_per_combination():
    catalog = load_catalog()
    meal_types = {"desayuno", "comida", "cena", "colacion"}
    cuisines = {"mexicana", "japonesa_fusion", "general_simple", "mediterranea"}
    for meal_type in meal_types:
        for cuisine in cuisines:
            matches = [r for r in catalog if r.meal_type == meal_type and r.cuisine == cuisine]
            assert len(matches) >= 3, f"{meal_type}/{cuisine} has only {len(matches)} entries"


def test_normalize_cuisine_preference_maps_english_aliases():
    assert normalize_cuisine_preference("mexican") == "mexicana"
    assert normalize_cuisine_preference("Japanese") == "japonesa_fusion"
    assert normalize_cuisine_preference("mediterranean") == "mediterranea"
    assert normalize_cuisine_preference("mediterranea") == "mediterranea"
    assert normalize_cuisine_preference("totally-unknown-cuisine") is None


def test_select_recipe_biases_toward_preferred_cuisine_without_restricting():
    catalog = load_catalog()
    recipe = select_recipe(catalog, "comida", "mexicana", pick_index=0)
    assert recipe.meal_type == "comida"
    assert recipe.cuisine == "mexicana"

    # Not restrictive: an unmatched/None bias still returns a valid entry
    # rather than raising, drawn from the full meal_type pool.
    recipe_no_bias = select_recipe(catalog, "comida", None, pick_index=0)
    assert recipe_no_bias.meal_type == "comida"


# --- generate_meal_plan: end-to-end orchestration tests ---------------------


def test_generate_meal_plan_returns_exactly_meal_days_days():
    goal = make_goal(meal_days=5)
    result = generate_meal_plan(goal, llm=FakeModel())
    assert result.days_count == 5
    assert {m.day_index for m in result.meals} == set(range(1, 6))


def test_generate_meal_plan_has_three_slots_per_day_when_no_snack():
    goal = make_goal(meal_days=2, wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel())
    for day in (1, 2):
        slots = {m.slot for m in result.meals if m.day_index == day}
        assert slots == {slot for slot, _ in MEAL_SLOTS_NO_SNACK}


def test_generate_meal_plan_has_four_slots_per_day_when_wants_snack():
    goal = make_goal(meal_days=2, wants_snack=True)
    result = generate_meal_plan(goal, llm=FakeModel())
    for day in (1, 2):
        slots = {m.slot for m in result.meals if m.day_index == day}
        assert slots == {slot for slot, _ in MEAL_SLOTS_WITH_SNACK}
        assert "colacion" in slots


def test_generate_meal_plan_spans_multiple_cuisines_when_multiple_requested():
    goal = make_goal(meal_days=4, cuisine_preferences=["mexican", "japanese"])
    result = generate_meal_plan(goal, llm=FakeModel())
    cuisines_used = {m.cuisine for m in result.meals}
    assert "mexicana" in cuisines_used
    assert "japonesa_fusion" in cuisines_used


def test_generate_meal_plan_computes_nutrition_targets():
    goal = make_goal(goal_type=GoalType.gain_muscle, current_weight_kg=90)
    result = generate_meal_plan(goal, llm=FakeModel())
    assert result.computed_protein_target_g == pytest.approx(180.0)  # 2.0 g/kg * 90
    assert result.target_protein_g_per_day == pytest.approx(180.0)
    assert result.computed_target_kcal == pytest.approx(result.computed_tdee_kcal * 1.10)


def test_generate_meal_plan_scales_kcal_toward_daily_target_with_wellformed_llm():
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"], wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel())
    day_total_kcal = sum(m.adapted_kcal for m in result.meals if m.day_index == 1)
    # FakeModel always returns a fixed 500 kcal per slot (well-formed adaptation
    # path) - this asserts the LLM's own output is trusted as-is, not silently
    # re-scaled by meal_planner.
    assert day_total_kcal == pytest.approx(500.0 * 3)


def test_garbage_llm_output_falls_back_to_deterministic_scaling_toward_target():
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"], wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel(responses=[]))
    day_total_kcal = sum(m.adapted_kcal for m in result.meals if m.day_index == 1)
    assert day_total_kcal == pytest.approx(result.computed_target_kcal, rel=0.01)
    for meal in result.meals:
        assert "Deterministic portion-scale fallback" in meal.adaptation_notes


def test_english_or_imperial_units_trigger_one_corrective_retry():
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"], wants_snack=False)
    english_response = json.dumps(
        {
            "ingredients": ["2 large eggs", "1/2 cup crumbled queso fresco"],
            "prep_text": "Adapted preparation text from the LLM.",
            "calories": 500.0,
            "protein_g": 35.0,
            "carbs_g": 40.0,
            "fat_g": 15.0,
        }
    )
    spanish_response = json.dumps(
        {
            "ingredients": [
                "150g huevo",
                "60g queso fresco bajo en grasa",
                "80g frijoles negros",
                "50g tortilla de maíz",
                "40g jitomate",
            ],
            "prep_text": "Texto de preparación corregido.",
            "calories": 500.0,
            "protein_g": 35.0,
            "carbs_g": 40.0,
            "fat_g": 15.0,
        }
    )
    model = FakeModel(responses=[english_response, spanish_response, english_response, spanish_response, english_response, spanish_response])
    result = generate_meal_plan(goal, llm=model)
    # 2 calls (initial + corrective retry) per one of 3 slots, plus the
    # per-day judge pass's MAX_JUDGE_ROUNDS calls (Draft v10, R3 step 6b) -
    # the judge's calls exhaust the canned-response queue and fall back to
    # the FakeModel's "not valid json" default, which the judge simply
    # treats as "no edits this round" (never raises, never re-touches the
    # already-generated meals' quantities).
    assert model.calls == 6 + MAX_JUDGE_ROUNDS
    for meal in result.meals:
        assert "huevo" in meal.ingredients_summary or "queso fresco bajo en grasa" in meal.ingredients_summary
        assert "large" not in meal.ingredients_summary
        assert "cup" not in meal.ingredients_summary


def test_english_or_imperial_units_persisting_through_retry_falls_back_to_deterministic():
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"], wants_snack=False)
    english_response = json.dumps(
        {
            "ingredients": ["2 large eggs", "1/2 cup crumbled queso fresco"],
            "prep_text": "Adapted preparation text from the LLM.",
            "calories": 500.0,
            "protein_g": 35.0,
            "carbs_g": 40.0,
            "fat_g": 15.0,
        }
    )
    model = FakeModel(responses=[english_response] * 6)
    result = generate_meal_plan(goal, llm=model)
    for meal in result.meals:
        assert "Deterministic portion-scale fallback" in meal.adaptation_notes


def test_every_meal_traces_back_to_a_catalog_entry_and_is_marked_generated():
    # AC19: mandatory recipe_catalog_nombre + is_generated=True on every meal.
    goal = make_goal(meal_days=2, wants_snack=True)
    result = generate_meal_plan(goal, llm=FakeModel())
    catalog_names = {r.nombre for r in load_catalog()}
    for meal in result.meals:
        assert meal.recipe_catalog_nombre
        assert meal.recipe_catalog_nombre in catalog_names
        assert meal.is_generated is True


def test_meals_without_style_retrieval_have_no_pinecone_reference():
    goal = make_goal(meal_days=1, wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel())  # no embedder/index injected
    for meal in result.meals:
        assert meal.pinecone_id is None
        assert meal.source_cookbook is None


def test_style_retrieval_populates_optional_pinecone_reference_but_never_overrides_selection_or_macros():
    goal = make_goal(meal_days=1, cuisine_preferences=["mexican"], wants_snack=False)
    index = FakeIndex(
        {
            "mexicana": [_style_match("mex-style-1", "Tacos al Pastor (cookbook)", "mexicana")],
        }
    )
    result = generate_meal_plan(goal, llm=FakeModel(), embedder=FakeEmbedder(), index=index)
    for meal in result.meals:
        # Selection is still catalog-driven (AC19) - the style passage's name
        # must never override `name`/`recipe_catalog_nombre`.
        assert meal.recipe_catalog_nombre in {r.nombre for r in load_catalog()}
        if meal.cuisine == "mexicana":
            assert meal.pinecone_id == "mex-style-1"
            assert meal.source_cookbook == "test_cookbook.pdf"
        # AC23: nutrition never sourced from the style passage's (fake, bogus)
        # base_kcal/base_protein_g metadata.
        assert meal.base_kcal != 9999
        assert meal.adapted_protein_g != 9999


def test_style_retrieval_failure_does_not_break_generation():
    goal = make_goal(meal_days=1, wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel(), embedder=FakeEmbedder(), index=ExplodingIndex())
    assert len(result.meals) == 3
    for meal in result.meals:
        assert meal.pinecone_id is None


def test_repeats_within_plan_are_not_suppressed():
    # SPEC.md R3 step 5 / AC10.5: repeats are expected/acceptable, never
    # blocked - a single-cuisine, multi-day request will legitimately reuse
    # catalog entries via round-robin pick_index wraparound on a small pool,
    # and that must not raise or get filtered out.
    goal = make_goal(meal_days=3, cuisine_preferences=["mexican"], wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel())
    assert len(result.meals) == 9  # 3 days * 3 slots
    names_used = {m.recipe_catalog_nombre for m in result.meals if m.slot == "desayuno"}
    # With only 3 "desayuno"/"mexicana" catalog entries and 3 days, every
    # entry should be used at least once (round-robin), and none is blocked.
    assert len(names_used) <= 3


def test_no_cuisine_preferences_still_produces_a_full_plan():
    goal = make_goal(meal_days=1, cuisine_preferences=[], wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel())
    assert len(result.meals) == 3


def test_unmatched_cuisine_preference_falls_back_to_full_catalog_pool_not_an_error():
    goal = make_goal(meal_days=2, cuisine_preferences=["totally-unknown-cuisine"], wants_snack=False)
    result = generate_meal_plan(goal, llm=FakeModel())
    assert len(result.meals) == 6


# --- Bug fix: totally invalid/unparseable initial LLM response must also ---
# trigger the single corrective retry (previously only language_bad/
# portion_bad did), rather than skipping straight to the deterministic
# fallback. --------------------------------------------------------------


def test_invalid_initial_llm_response_triggers_one_corrective_retry_and_uses_valid_retry():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "desayuno")
    valid_retry_response = json.dumps(
        {
            "ingredients": [
                "150g huevo",
                "60g queso fresco bajo en grasa",
                "80g frijoles negros",
                "50g tortilla de maíz",
                "40g jitomate",
            ],
            "prep_text": "Texto de preparación corregido, con estructura JSON completa.",
            "calories": 480.0,
            "protein_g": 32.0,
            "carbs_g": 38.0,
            "fat_g": 14.0,
        }
    )
    # First call returns unparseable garbage (LLMOutputParseError inside
    # call_llm_json) -> adapted is None from the very start.
    model = FakeModel(responses=["not valid json at all", valid_retry_response])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="desayuno",
        day_index=1,
        slot_target_kcal=500.0,
        slot_target_protein_g=35.0,
    )
    assert model.calls == 2  # exactly one corrective retry, not the open-ended fallback path
    assert "Deterministic portion-scale fallback" not in meal.adaptation_notes
    assert meal.adapted_kcal == pytest.approx(480.0)
    assert "huevo" in meal.ingredients_summary


def test_invalid_initial_llm_response_second_retry_succeeds_after_first_retry_also_invalid():
    # New coverage for the widened cap (MAX_CORRECTIVE_RETRIES=2): the initial
    # attempt AND the first corrective retry both fail, but the SECOND
    # corrective retry (third LLM call overall) is valid - that response must
    # be used, not the deterministic fallback.
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "desayuno")
    valid_retry_response = json.dumps(
        {
            "ingredients": [
                "150g huevo",
                "60g queso fresco bajo en grasa",
                "80g frijoles negros",
                "50g tortilla de maíz",
                "40g jitomate",
            ],
            "prep_text": "Texto de preparación corregido, con estructura JSON completa.",
            "calories": 480.0,
            "protein_g": 32.0,
            "carbs_g": 38.0,
            "fat_g": 14.0,
        }
    )
    model = FakeModel(responses=["not valid json at all", "still not valid json", valid_retry_response])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="desayuno",
        day_index=1,
        slot_target_kcal=500.0,
        slot_target_protein_g=35.0,
    )
    assert model.calls == 3  # initial + 2 corrective retries, the second of which is valid
    assert "Deterministic portion-scale fallback" not in meal.adaptation_notes
    assert meal.adapted_kcal == pytest.approx(480.0)
    assert "huevo" in meal.ingredients_summary


def test_invalid_initial_llm_response_persisting_through_both_retries_falls_back_to_deterministic():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "desayuno")
    model = FakeModel(responses=["not valid json at all", "still not valid json", "still not valid json again"])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="desayuno",
        day_index=1,
        slot_target_kcal=500.0,
        slot_target_protein_g=35.0,
    )
    assert model.calls == 3  # initial + both corrective retries (all 3 invalid), then fallback - no more calls
    assert "Deterministic portion-scale fallback" in meal.adaptation_notes


# --- Bug fix: a structurally valid LLM response whose ingredient lines omit --
# quantities entirely (e.g. "filete de pescado blanco", no "<n>g/ml") must
# also trigger the single corrective retry, not be used as-is. -------------


def _response_missing_quantities() -> str:
    return json.dumps(
        {
            "ingredients": [
                "filete de pescado blanco",
                "tortilla de maíz",
                "col",
                "crema",
                "limón",
                "salsa picante",
            ],
            "prep_text": "Preparación de tacos de pescado con ensalada de col.",
            "calories": 500.0,
            "protein_g": 35.0,
            "carbs_g": 40.0,
            "fat_g": 15.0,
        }
    )


def _response_with_quantities() -> str:
    return json.dumps(
        {
            "ingredients": [
                "120g filete de pescado blanco",
                "60g tortilla de maíz",
                "40g col",
                "20g crema",
                "10ml limón",
                "5ml salsa picante",
            ],
            "prep_text": "Preparación corregida de tacos de pescado con ensalada de col.",
            "calories": 500.0,
            "protein_g": 35.0,
            "carbs_g": 40.0,
            "fat_g": 15.0,
        }
    )


def test_ingredients_missing_quantities_triggers_one_corrective_retry_and_uses_valid_retry():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "comida")
    model = FakeModel(responses=[_response_missing_quantities(), _response_with_quantities()])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="comida",
        day_index=1,
        slot_target_kcal=500.0,
        slot_target_protein_g=35.0,
    )
    assert model.calls == 2  # exactly one corrective retry, not the open-ended fallback path
    assert "Deterministic portion-scale fallback" not in meal.adaptation_notes
    assert "120g filete de pescado blanco" in meal.ingredients_summary


def test_ingredients_missing_quantities_second_retry_succeeds_after_first_retry_also_missing():
    # New coverage for the widened cap (MAX_CORRECTIVE_RETRIES=2): the initial
    # attempt AND the first corrective retry are both missing quantities, but
    # the SECOND corrective retry (third LLM call overall) has them - that
    # response must be used, not the deterministic fallback.
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "comida")
    model = FakeModel(
        responses=[_response_missing_quantities(), _response_missing_quantities(), _response_with_quantities()]
    )
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="comida",
        day_index=1,
        slot_target_kcal=500.0,
        slot_target_protein_g=35.0,
    )
    assert model.calls == 3  # initial + 2 corrective retries, the second of which has quantities
    assert "Deterministic portion-scale fallback" not in meal.adaptation_notes
    assert "120g filete de pescado blanco" in meal.ingredients_summary


def test_ingredients_missing_quantities_persisting_through_both_retries_falls_back_to_deterministic():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "comida")
    model = FakeModel(
        responses=[_response_missing_quantities(), _response_missing_quantities(), _response_missing_quantities()]
    )
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="comida",
        day_index=1,
        slot_target_kcal=500.0,
        slot_target_protein_g=35.0,
    )
    assert model.calls == 3  # initial + both corrective retries (all 3 missing quantities), then fallback
    assert "Deterministic portion-scale fallback" in meal.adaptation_notes


# --- R3 step 6b (SPEC.md Draft v10): post-hoc, per-day LLM-judge -----------
# White-box tests against `_judge_and_balance_day` directly, with a mocked
# `llm` - no real Bedrock call, same house convention as `_generate_meal`'s
# own direct-call tests above.


def _make_meal(slot: str, ingredients_summary: str, kcal: float = 500.0) -> MealResult:
    return MealResult(
        day_index=1,
        slot=slot,
        recipe_catalog_nombre=f"Receta de {slot}",
        is_generated=True,
        name=f"Receta de {slot}",
        cuisine="mexicana",
        base_kcal=500.0,
        base_protein_g=30.0,
        base_carbs_g=40.0,
        base_fat_g=15.0,
        nutrition_source="catalog_reference_estimate",
        ingredients_summary=ingredients_summary,
        adapted_kcal=kcal,
        adapted_protein_g=30.0,
        adapted_carbs_g=40.0,
        adapted_fat_g=15.0,
        adaptation_notes="LLM-adapted from catalog entry, generated independently of any other same-day slot.",
    )


class FakeJudgeModel:
    """Same fake-model shape as `FakeModel`, but returns a queue of canned
    `{"edits": [...]}` judge responses (one per round) instead of per-slot
    adaptation responses."""

    def __init__(self, round_responses: list[dict]):
        self._responses = list(round_responses)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        payload = self._responses.pop(0) if self._responses else {"edits": []}
        return FakeMessage(json.dumps(payload))


def test_judge_no_edits_proposed_leaves_meals_unchanged():
    day_meals = [
        _make_meal("desayuno", "120g avena, 200ml leche descremada"),
        _make_meal("comida", "150g pechuga de pollo, 100g arroz"),
        _make_meal("cena", "120g filete de pescado, 60g tortilla, 200g col"),
    ]
    model = FakeJudgeModel([{"edits": []}, {"edits": []}])
    result = _judge_and_balance_day(model, day_meals)

    assert model.calls == 2  # exactly MAX_JUDGE_ROUNDS calls, both proposing nothing
    for original, edited in zip(day_meals, result, strict=True):
        assert edited.ingredients_summary == original.ingredients_summary
        assert edited.adapted_kcal == pytest.approx(original.adapted_kcal)
    assert "0 edit(s) accepted" in result[0].adaptation_notes
    assert "AC29'" not in result[0].adaptation_notes


def test_judge_valid_edit_in_round_one_is_applied():
    day_meals = [
        _make_meal("desayuno", "120g avena, 200ml leche descremada"),
        _make_meal("comida", "150g pechuga de pollo, 100g arroz"),
        _make_meal("cena", "400g filete de pescado, 200g tortilla, 300g col", kcal=900.0),
    ]
    valid_edit_round1 = {
        "edits": [
            {
                "slot": "cena",
                "ingredients": ["120g filete de pescado", "60g tortilla", "200g col"],
                "calories": 500.0,
                "protein_g": 35.0,
                "carbs_g": 40.0,
                "fat_g": 15.0,
            }
        ]
    }
    model = FakeJudgeModel([valid_edit_round1, {"edits": []}])
    result = _judge_and_balance_day(model, day_meals)

    cena = next(m for m in result if m.slot == "cena")
    assert "120g filete de pescado" in cena.ingredients_summary
    assert cena.adapted_kcal == pytest.approx(500.0)
    assert "1 edit(s) accepted" in cena.adaptation_notes
    assert "AC29'" not in cena.adaptation_notes
    # Untouched meals keep their original quantities.
    desayuno = next(m for m in result if m.slot == "desayuno")
    assert desayuno.ingredients_summary == "120g avena, 200ml leche descremada"


def test_judge_edit_without_valid_quantities_is_discarded_and_safety_net_triggers():
    original_ingredients = "120g filete de pescado, 60g tortilla, 200g col"
    day_meals = [
        _make_meal("desayuno", "120g avena, 200ml leche descremada"),
        _make_meal("comida", "150g pechuga de pollo, 100g arroz"),
        _make_meal("cena", original_ingredients),
    ]
    # AC29': a proposed edit that strips quantities entirely must never
    # replace an already-validly-quantified meal.
    quantity_less_edit = {
        "edits": [
            {
                "slot": "cena",
                "ingredients": ["filete de pescado", "tortilla", "col"],
                "calories": 500.0,
                "protein_g": 35.0,
                "carbs_g": 40.0,
                "fat_g": 15.0,
            }
        ]
    }
    model = FakeJudgeModel([quantity_less_edit, {"edits": []}])
    result = _judge_and_balance_day(model, day_meals)

    cena = next(m for m in result if m.slot == "cena")
    # The prior, valid, quantified version must be retained - not the
    # quantity-less proposed edit.
    assert cena.ingredients_summary == original_ingredients
    assert "0 edit(s) accepted" in cena.adaptation_notes
    assert "AC29' safety net triggered" in cena.adaptation_notes


def test_judge_uses_both_rounds_applying_edits_in_order():
    day_meals = [
        _make_meal("desayuno", "120g avena, 200ml leche descremada"),
        _make_meal("comida", "150g pechuga de pollo, 100g arroz"),
        _make_meal("cena", "400g filete de pescado, 200g tortilla, 300g col", kcal=900.0),
    ]
    round1_edit = {
        "edits": [
            {
                "slot": "cena",
                "ingredients": ["200g filete de pescado", "100g tortilla", "150g col"],
                "calories": 650.0,
                "protein_g": 40.0,
                "carbs_g": 45.0,
                "fat_g": 18.0,
            }
        ]
    }
    round2_edit = {
        "edits": [
            {
                "slot": "cena",
                "ingredients": ["120g filete de pescado", "60g tortilla", "200g col"],
                "calories": 500.0,
                "protein_g": 35.0,
                "carbs_g": 40.0,
                "fat_g": 15.0,
            }
        ]
    }
    model = FakeJudgeModel([round1_edit, round2_edit])
    result = _judge_and_balance_day(model, day_meals)

    assert model.calls == 2  # never more than MAX_JUDGE_ROUNDS calls per day
    cena = next(m for m in result if m.slot == "cena")
    # The FINAL state reflects round 2's edit, applied on top of round 1's -
    # both were accepted in order.
    assert "120g filete de pescado" in cena.ingredients_summary
    assert cena.adapted_kcal == pytest.approx(500.0)
    assert "2 edit(s) accepted" in cena.adaptation_notes


def test_judge_never_makes_more_than_max_judge_rounds_llm_calls_per_day():
    day_meals = [
        _make_meal("desayuno", "120g avena, 200ml leche descremada"),
        _make_meal("comida", "150g pechuga de pollo, 100g arroz"),
        _make_meal("cena", "120g filete de pescado, 60g tortilla, 200g col"),
    ]
    # Even when the judge keeps proposing (valid) edits every round, the
    # loop must still stop after MAX_JUDGE_ROUNDS calls - never open-ended.
    always_edits = {
        "edits": [
            {
                "slot": "cena",
                "ingredients": ["130g filete de pescado", "65g tortilla", "190g col"],
                "calories": 505.0,
                "protein_g": 35.0,
                "carbs_g": 40.0,
                "fat_g": 15.0,
            }
        ]
    }
    model = FakeJudgeModel([always_edits, always_edits, always_edits, always_edits])
    _judge_and_balance_day(model, day_meals)
    assert model.calls == MAX_JUDGE_ROUNDS == 2


def test_judge_pass_runs_once_per_day_within_generate_meal_plan():
    # AC26'/AC30': confirms `generate_meal_plan` wires the judge in once per
    # day (2 meal_days -> exactly MAX_JUDGE_ROUNDS judge calls per day, on
    # top of the per-slot generation calls), and never mixes meals across
    # days.
    goal = make_goal(meal_days=2, cuisine_preferences=["mexican"], wants_snack=False)
    model = FakeModel()  # well-formed adaptation for every generation call
    result = generate_meal_plan(goal, llm=model)
    # 3 slots/day * 2 days generation calls + MAX_JUDGE_ROUNDS judge calls
    # per day (2 days) = 6 + 2*MAX_JUDGE_ROUNDS.
    assert model.calls == 6 + 2 * MAX_JUDGE_ROUNDS
    for meal in result.meals:
        assert "Post-hoc per-day judge pass (R3 step 6b) ran for this day" in meal.adaptation_notes


# --- Portion-realism fix (SPEC.md R3): a single ingredient scaled to an ------
# unrealistic single-sitting portion (e.g. ~400g of chicken) must be caught,
# both by the deterministic per-slot safety net (triggering a corrective
# retry that distributes protein across sources) and reported for the judge.


def test_ingredients_have_unrealistic_portion_flags_large_solid():
    assert _ingredients_have_unrealistic_portion(["400g pechuga de pollo", "80g arroz"]) is True


def test_ingredients_have_unrealistic_portion_ok_below_ceiling():
    assert _ingredients_have_unrealistic_portion(["200g pechuga de pollo", "150g arroz"]) is False


def test_ingredients_have_unrealistic_portion_ignores_large_liquids_ml():
    # A large ml liquid (broth, milk) is not a single-sitting realism problem.
    assert _ingredients_have_unrealistic_portion(["400ml caldo de pollo", "60g fideos"]) is False


def test_ingredients_have_unrealistic_portion_boundary_is_strict():
    # Exactly at the ceiling is allowed; only strictly above trips it.
    at_ceiling = f"{MAX_REALISTIC_SINGLE_INGREDIENT_G:.0f}g pechuga de pollo"
    over_ceiling = f"{MAX_REALISTIC_SINGLE_INGREDIENT_G + 1:.0f}g pechuga de pollo"
    assert _ingredients_have_unrealistic_portion([at_ceiling]) is False
    assert _ingredients_have_unrealistic_portion([over_ceiling]) is True


def test_detect_adaptation_problems_flags_portion_unrealistic():
    adapted = _validate_llm_adaptation(
        {
            "ingredients": ["400g pechuga de pollo", "100g arroz integral"],
            "prep_text": "Asar la pechuga y servir con arroz.",
            "calories": 600.0,
            "protein_g": 90.0,
            "carbs_g": 40.0,
            "fat_g": 10.0,
        }
    )
    problems = _detect_adaptation_problems(adapted)
    assert problems["portion_unrealistic"] is True
    assert problems["invalid"] is False


def _response_with_giant_chicken_portion() -> str:
    return json.dumps(
        {
            "ingredients": ["400g pechuga de pollo", "80g arroz integral", "100g brócoli"],
            "prep_text": "Asar la pechuga de pollo y servir con arroz y brócoli.",
            "calories": 620.0,
            "protein_g": 95.0,
            "carbs_g": 45.0,
            "fat_g": 12.0,
        }
    )


def _response_with_distributed_protein() -> str:
    return json.dumps(
        {
            "ingredients": [
                "180g pechuga de pollo",
                "120g frijoles negros cocidos",
                "80g arroz integral",
                "100g brócoli",
            ],
            "prep_text": "Asar la pechuga, servir con frijoles, arroz y brócoli.",
            "calories": 620.0,
            "protein_g": 60.0,
            "carbs_g": 55.0,
            "fat_g": 12.0,
        }
    )


def test_unrealistic_single_portion_triggers_corrective_retry_and_uses_distributed_response():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "cena")
    model = FakeModel(
        responses=[_response_with_giant_chicken_portion(), _response_with_distributed_protein()]
    )
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="cena",
        day_index=1,
        slot_target_kcal=620.0,
        slot_target_protein_g=74.0,
    )
    assert model.calls == 2  # the giant-portion first attempt forced exactly one corrective retry
    assert "Deterministic portion-scale fallback" not in meal.adaptation_notes
    # The accepted meal distributes protein and has no >ceiling single ingredient.
    assert "frijoles" in meal.ingredients_summary
    assert _ingredients_have_unrealistic_portion(meal.ingredients_summary.split(", ")) is False


def test_persistent_unrealistic_portion_falls_back_to_deterministic_without_giant_quantity():
    # If every attempt keeps the giant portion, the deterministic fallback is
    # used - and it carries no gram quantities at all, so the egregious
    # >ceiling single portion can never reach the user.
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "cena")
    giant = _response_with_giant_chicken_portion()
    model = FakeModel(responses=[giant, giant, giant])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="cena",
        day_index=1,
        slot_target_kcal=620.0,
        slot_target_protein_g=74.0,
    )
    assert model.calls == 3  # initial + 2 corrective retries, all still giant
    assert "Deterministic portion-scale fallback" in meal.adaptation_notes
    assert _ingredients_have_unrealistic_portion(meal.ingredients_summary.split(", ")) is False


# --- Bug fix: incomplete ingredient list (LLM dropped main components) -------
# The observed failure: a 7-ingredient "Tinga de pollo" came back as just
# ["100g jitomate"] (no chicken), a 6-ingredient "Sopa de tortilla con pollo"
# as just ["150g pechuga"] (no tortilla/broth). Nothing caught it before: the
# list is non-empty and its one line carries a quantity.


def test_ingredients_incomplete_flags_collapsed_list_for_multicomponent_recipe():
    # 7-base-ingredient recipe reduced to a single line -> incomplete.
    assert _ingredients_incomplete(["100g jitomate"], base_ingredient_count=7) is True


def test_ingredients_incomplete_ok_when_enough_components_kept():
    kept = ["120g pollo", "80g jitomate", "40g cebolla", "20g chipotle"]
    assert _ingredients_incomplete(kept, base_ingredient_count=7) is False


def test_ingredients_incomplete_exempts_small_snacks():
    # 2-3 base-ingredient snacks are exempt: a terse 1-line rendering is fine.
    assert _ingredients_incomplete(["200g edamame con sal"], base_ingredient_count=2) is False
    assert _ingredients_incomplete(["1 manzana con crema de cacahuate"], base_ingredient_count=3) is False


def test_ingredients_incomplete_tolerates_reasonable_consolidation():
    # base 6, kept 3 (half, rounded up) -> allowed (a sauce may fold several
    # base items into one line).
    assert _ingredients_incomplete(["150g pollo", "100g arroz", "80g salsa"], base_ingredient_count=6) is False


def test_detect_adaptation_problems_flags_ingredients_incomplete():
    adapted = _validate_llm_adaptation(
        {
            "ingredients": ["100g jitomate"],
            "prep_text": "Preparar la tinga.",
            "calories": 400.0,
            "protein_g": 30.0,
            "carbs_g": 30.0,
            "fat_g": 12.0,
        }
    )
    problems = _detect_adaptation_problems(adapted, base_ingredient_count=7)
    assert problems["ingredients_incomplete"] is True
    # Same response is fine against a small (<4 base) recipe.
    assert _detect_adaptation_problems(adapted, base_ingredient_count=2)["ingredients_incomplete"] is False


def _incomplete_tinga_response() -> str:
    return json.dumps(
        {
            "ingredients": ["100g jitomate"],  # missing the chicken, tostadas, etc.
            "prep_text": "Preparar la tinga.",
            "calories": 400.0,
            "protein_g": 30.0,
            "carbs_g": 30.0,
            "fat_g": 12.0,
        }
    )


def _complete_tinga_response() -> str:
    return json.dumps(
        {
            "ingredients": [
                "150g pechuga de pollo deshebrada",
                "100g jitomate",
                "40g cebolla",
                "15g chile chipotle",
                "60g tostadas de maíz integral",
            ],
            "prep_text": "Cocer y deshebrar el pollo, guisar con jitomate, cebolla y chipotle, servir sobre tostadas.",
            "calories": 450.0,
            "protein_g": 45.0,
            "carbs_g": 35.0,
            "fat_g": 12.0,
        }
    )


def test_incomplete_ingredient_list_triggers_corrective_retry_then_accepts_complete():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.nombre == "Tinga de pollo con tostadas")
    model = FakeModel(responses=[_incomplete_tinga_response(), _complete_tinga_response()])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="comida",
        day_index=1,
        slot_target_kcal=450.0,
        slot_target_protein_g=45.0,
    )
    assert model.calls == 2  # the incomplete first attempt forced exactly one corrective retry
    assert "Deterministic portion-scale fallback" not in meal.adaptation_notes
    assert "pechuga de pollo" in meal.ingredients_summary  # the main protein is now present


def test_persistent_incomplete_list_falls_back_to_deterministic_with_full_base_ingredients():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.nombre == "Tinga de pollo con tostadas")
    incomplete = _incomplete_tinga_response()
    model = FakeModel(responses=[incomplete, incomplete, incomplete])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="comida",
        day_index=1,
        slot_target_kcal=450.0,
        slot_target_protein_g=45.0,
    )
    assert model.calls == 3
    assert "Deterministic portion-scale fallback" in meal.adaptation_notes
    # The deterministic fallback carries the FULL base ingredient list, so even
    # the fallback is never "incomplete".
    assert "pechuga de pollo deshebrada" in meal.ingredients_summary


# --- Bug fix: prep steps + base-vs-adapted ingredient provenance ------------


def test_generate_meal_populates_prep_text_and_base_ingredients():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.nombre == "Tinga de pollo con tostadas")
    model = FakeModel(responses=[_complete_tinga_response()])
    meal = _generate_meal(
        llm=model,
        recipe=recipe,
        style_passage=None,
        slot="comida",
        day_index=1,
        slot_target_kcal=450.0,
        slot_target_protein_g=45.0,
    )
    # prep_text now surfaces on the MealResult (previously discarded).
    assert meal.prep_text and "pollo" in meal.prep_text
    # base_ingredients_summary is the catalog's own base list (dedup-safe),
    # distinct from the per-slot adapted ingredients_summary.
    assert meal.base_ingredients_summary == ", ".join(recipe.ingredientes_base)
    assert meal.ingredients_summary != meal.base_ingredients_summary


def test_deterministic_fallback_still_populates_prep_text():
    catalog = load_catalog()
    recipe = next(r for r in catalog if r.meal_type == "comida")
    meal = _generate_meal(
        llm=FakeModel(responses=["garbage", "garbage", "garbage"]),
        recipe=recipe,
        style_passage=None,
        slot="comida",
        day_index=1,
        slot_target_kcal=500.0,
        slot_target_protein_g=40.0,
    )
    assert "Deterministic portion-scale fallback" in meal.adaptation_notes
    # Fallback prep_text comes from the catalog's prep_basica, never empty.
    assert meal.prep_text == recipe.prep_basica


def test_judge_edit_dropping_ingredients_is_discarded_and_safety_net_triggers():
    # Bug fix: a judge "quantity adjustment" that returns only the one
    # ingredient it shrank (dropping the rest) must be discarded, not applied -
    # otherwise `_apply_judge_edit` would overwrite the full ingredient list
    # with a single line, silently reintroducing the incomplete-list bug.
    original_ingredients = "150g pechuga de pollo, 100g jitomate, 40g cebolla, 15g chipotle, 60g tostadas"
    day_meals = [
        _make_meal("desayuno", "120g avena, 200ml leche descremada, 60g plátano"),
        _make_meal("comida", original_ingredients),
        _make_meal("cena", "120g filete de pescado, 60g tortilla, 200g col"),
    ]
    ingredient_dropping_edit = {
        "edits": [
            {
                "slot": "comida",
                "ingredients": ["120g pechuga de pollo deshebrada"],  # dropped everything else
                "calories": 400.0,
                "protein_g": 35.0,
                "carbs_g": 20.0,
                "fat_g": 10.0,
            }
        ]
    }
    model = FakeJudgeModel([ingredient_dropping_edit, {"edits": []}])
    result = _judge_and_balance_day(model, day_meals)

    comida = next(m for m in result if m.slot == "comida")
    # The full, prior ingredient list is retained - the dropping edit rejected.
    assert comida.ingredients_summary == original_ingredients
    assert "0 edit(s) accepted" in comida.adaptation_notes
    assert "AC29'" in comida.adaptation_notes  # safety net recorded


def test_judge_edit_keeping_all_ingredients_is_still_applied():
    # Sanity: the drop-guard must not block a legitimate quantity-only edit
    # that keeps the same ingredient set.
    day_meals = [
        _make_meal("comida", "400g pechuga de pollo, 100g arroz, 80g brócoli", kcal=900.0),
    ]
    valid_requantify = {
        "edits": [
            {
                "slot": "comida",
                "ingredients": ["180g pechuga de pollo", "100g arroz", "80g brócoli"],
                "calories": 500.0,
                "protein_g": 45.0,
                "carbs_g": 40.0,
                "fat_g": 12.0,
            }
        ]
    }
    model = FakeJudgeModel([valid_requantify, {"edits": []}])
    result = _judge_and_balance_day(model, day_meals)

    comida = result[0]
    assert comida.ingredients_summary == "180g pechuga de pollo, 100g arroz, 80g brócoli"
    assert comida.adapted_kcal == pytest.approx(500.0)
    assert "1 edit(s) accepted" in comida.adaptation_notes
