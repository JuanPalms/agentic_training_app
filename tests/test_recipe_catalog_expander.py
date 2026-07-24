"""Tests for the LLM-assisted recipe-catalog-growth mechanism
(`recipe_catalog_expander.py` + `recipe_catalog.append_recipes`). `llm` is
injected as a fake chat model (same `FakeModel` pattern as
`test_meal_planner.py`/`test_workout_agent.py`) - no real Bedrock call, and
`append_recipes` is always exercised against a `tmp_path` copy of the catalog,
never the real `catalogo_recetas_base.yaml`."""

import json

import pytest

from agentic_training_app.ai.recipe_catalog import (
    DEFAULT_CATALOG_PATH,
    CatalogRecipe,
    MacrosReferencia,
    append_recipes,
    load_catalog,
    replace_recipe_block,
)
from agentic_training_app.ai.recipe_catalog_expander import (
    MAX_GENERATION_RETRIES,
    RecipeGenerationError,
    add_recipes_to_catalog,
    generate_recipe_entry,
    tune_recipe_entry,
    tune_recipes_in_catalog,
)

VALID_RESPONSE = {
    "nombre": "Pozole verde de pollo",
    "meal_type": "comida",
    "cuisine": "mexicana",
    "ingredientes_base": ["pollo", "tomatillo", "pepitas de calabaza", "maíz cacahuazintle"],
    "prep_basica": "Cocinar el pollo, licuar la salsa verde con pepitas y tomatillo, combinar con el maíz.",
    "macros_referencia": {"calories": 480, "protein_g": 35, "carbs_g": 45, "fat_g": 15},
}


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeModel:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self._responses:
            return FakeMessage(self._responses.pop(0))
        return FakeMessage(json.dumps(VALID_RESPONSE))


def test_generate_recipe_entry_returns_valid_catalog_recipe():
    llm = FakeModel([json.dumps(VALID_RESPONSE)])
    entry = generate_recipe_entry("pozole verde", llm)
    assert isinstance(entry, CatalogRecipe)
    assert entry.nombre == "Pozole verde de pollo"
    assert entry.meal_type == "comida"
    assert entry.cuisine == "mexicana"
    assert llm.calls == 1


def test_generate_recipe_entry_retries_once_on_invalid_json_then_succeeds():
    llm = FakeModel(["not valid json", json.dumps(VALID_RESPONSE)])
    entry = generate_recipe_entry("pozole verde", llm)
    assert entry.nombre == "Pozole verde de pollo"
    assert llm.calls == 2


def test_generate_recipe_entry_retries_once_on_schema_violation_then_succeeds():
    bad = dict(VALID_RESPONSE, meal_type="brunch")  # not in MEAL_TYPES
    llm = FakeModel([json.dumps(bad), json.dumps(VALID_RESPONSE)])
    entry = generate_recipe_entry("pozole verde", llm)
    assert entry.meal_type == "comida"
    assert llm.calls == 2


def test_generate_recipe_entry_raises_after_exhausting_retries():
    llm = FakeModel(["still not json", "still not json", "still not json"])
    with pytest.raises(RecipeGenerationError):
        generate_recipe_entry("pozole verde", llm)
    assert llm.calls == 1 + MAX_GENERATION_RETRIES


def test_append_recipes_preserves_existing_entries_and_is_loadable(tmp_path):
    path = tmp_path / "catalogo_recetas_base.yaml"
    path.write_text(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    before = load_catalog(path)
    new_entry = CatalogRecipe(**VALID_RESPONSE)
    append_recipes([new_entry], path)
    after = load_catalog(path)

    assert len(after) == len(before) + 1
    assert after[-1].nombre == "Pozole verde de pollo"
    assert after[: len(before)] == before


def test_add_recipes_to_catalog_persists_only_successful_entries(tmp_path, monkeypatch):
    path = tmp_path / "catalogo_recetas_base.yaml"
    path.write_text(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(
        "agentic_training_app.ai.recipe_catalog_expander.append_recipes",
        lambda entries, _catalog_path=path: append_recipes(entries, path=_catalog_path),
    )

    class MultiDishFakeModel:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            # First dish succeeds every attempt; second dish never parses.
            if self.calls == 1:
                return FakeMessage(json.dumps(VALID_RESPONSE))
            return FakeMessage("garbage")

    added, failed = add_recipes_to_catalog(["pozole verde", "platillo inventado"], llm=MultiDishFakeModel())

    assert len(added) == 1
    assert added[0].nombre == "Pozole verde de pollo"
    assert "platillo inventado" in failed

    after = load_catalog(path)
    assert after[-1].nombre == "Pozole verde de pollo"


TUNE_RESPONSE = {
    "ingredientes_base": ["pollo hervido", "tomatillo", "pepitas de calabaza (menos aceite)"],
    "prep_basica": "Hervir el pollo en vez de freírlo; licuar la salsa verde con pepitas y tomatillo.",
    "macros_referencia": {"calories": 420, "protein_g": 35, "carbs_g": 40, "fat_g": 10},
}


def make_original_recipe() -> CatalogRecipe:
    return CatalogRecipe(
        nombre="Pollo frito con arroz",
        meal_type="comida",
        cuisine="mexicana",
        ingredientes_base=["pollo frito", "arroz", "aceite"],
        prep_basica="Freír el pollo en abundante aceite y servir con arroz.",
        macros_referencia=MacrosReferencia(calories=700, protein_g=30, carbs_g=60, fat_g=35),
    )


def test_tune_recipe_entry_preserves_identity_and_applies_llm_edits():
    original = make_original_recipe()
    llm = FakeModel([json.dumps(TUNE_RESPONSE)])
    tuned = tune_recipe_entry(original, llm)

    assert tuned.nombre == original.nombre
    assert tuned.meal_type == original.meal_type
    assert tuned.cuisine == original.cuisine
    assert tuned.ingredientes_base == TUNE_RESPONSE["ingredientes_base"]
    assert tuned.prep_basica == TUNE_RESPONSE["prep_basica"]
    assert tuned.macros_referencia.calories == 420.0


def test_tune_recipe_entry_ignores_identity_fields_if_llm_includes_them():
    original = make_original_recipe()
    sneaky_response = dict(TUNE_RESPONSE, nombre="Otro platillo", meal_type="cena", cuisine="japonesa_fusion")
    llm = FakeModel([json.dumps(sneaky_response)])
    tuned = tune_recipe_entry(original, llm)

    assert tuned.nombre == original.nombre
    assert tuned.meal_type == original.meal_type
    assert tuned.cuisine == original.cuisine


def test_tune_recipe_entry_retries_once_on_invalid_json_then_succeeds():
    original = make_original_recipe()
    llm = FakeModel(["not valid json", json.dumps(TUNE_RESPONSE)])
    tuned = tune_recipe_entry(original, llm)
    assert tuned.prep_basica == TUNE_RESPONSE["prep_basica"]
    assert llm.calls == 2


def test_tune_recipe_entry_raises_after_exhausting_retries():
    original = make_original_recipe()
    llm = FakeModel(["still not json", "still not json", "still not json"])
    with pytest.raises(RecipeGenerationError):
        tune_recipe_entry(original, llm)
    assert llm.calls == 1 + MAX_GENERATION_RETRIES


def test_replace_recipe_block_updates_in_place_without_changing_count(tmp_path):
    path = tmp_path / "catalogo_recetas_base.yaml"
    path.write_text(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    before = load_catalog(path)
    target = before[5]
    new_entry = CatalogRecipe(
        nombre=target.nombre,
        meal_type=target.meal_type,
        cuisine=target.cuisine,
        ingredientes_base=["TUNED"],
        prep_basica="Versión tuneada.",
        macros_referencia=MacrosReferencia(calories=111, protein_g=11, carbs_g=11, fat_g=11),
    )
    replace_recipe_block(target.nombre, new_entry, path)
    after = load_catalog(path)

    assert len(after) == len(before)
    tuned = next(r for r in after if r.nombre == target.nombre)
    assert tuned.ingredientes_base == ["TUNED"]
    # Every other entry (including the last one in the file) is untouched.
    others_before = [r for r in before if r.nombre != target.nombre]
    others_after = [r for r in after if r.nombre != target.nombre]
    assert others_before == others_after


def test_tune_recipes_in_catalog_persists_edits_and_reports_unknown_names(tmp_path, monkeypatch):
    path = tmp_path / "catalogo_recetas_base.yaml"
    path.write_text(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(
        "agentic_training_app.ai.recipe_catalog_expander.load_catalog",
        lambda: load_catalog(path),
    )
    monkeypatch.setattr(
        "agentic_training_app.ai.recipe_catalog_expander.replace_recipe_block",
        lambda nombre, entry, _catalog_path=path: replace_recipe_block(nombre, entry, path=_catalog_path),
    )

    catalog = load_catalog(path)
    target_nombre = catalog[3].nombre
    llm = FakeModel([json.dumps(TUNE_RESPONSE)])

    tuned, failed = tune_recipes_in_catalog([target_nombre, "no existe este platillo"], llm=llm)

    assert len(tuned) == 1
    assert tuned[0].nombre == target_nombre
    assert "no existe este platillo" in failed

    after = load_catalog(path)
    assert next(r for r in after if r.nombre == target_nombre).prep_basica == TUNE_RESPONSE["prep_basica"]
