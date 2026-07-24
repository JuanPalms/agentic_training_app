"""Tests for POST /recipe-catalog and POST /recipe-catalog/tune against a
mocked ai-engineer boundary.

`add_recipes_to_catalog`/`tune_recipes_in_catalog` (ai-engineer's) are faked
via FastAPI's `app.dependency_overrides`, targeting `get_add_recipes_fn`/
`get_tune_recipes_fn` (see `agentic_training_app.api.recipe_catalog`) - this
never triggers a real Bedrock call or touches the real catalog YAML file.
"""

from agentic_training_app.ai.recipe_catalog import CatalogRecipe, MacrosReferencia
from agentic_training_app.api.recipe_catalog import get_add_recipes_fn, get_tune_recipes_fn
from agentic_training_app.main import app


def make_recipe(nombre: str = "Pozole verde de pollo") -> CatalogRecipe:
    return CatalogRecipe(
        nombre=nombre,
        meal_type="comida",
        cuisine="mexicana",
        ingredientes_base=["pollo", "tomatillo"],
        prep_basica="Cocinar y combinar.",
        macros_referencia=MacrosReferencia(calories=480, protein_g=35, carbs_g=45, fat_g=15),
    )


def test_add_recipes_returns_added_and_failed(client):
    def fake_add(dish_names):
        return [make_recipe()], {"platillo inventado": "could not parse LLM response"}

    app.dependency_overrides[get_add_recipes_fn] = lambda: fake_add
    try:
        response = client.post(
            "/recipe-catalog", json={"dish_names": ["pozole verde", "platillo inventado"]}
        )
    finally:
        app.dependency_overrides.pop(get_add_recipes_fn, None)

    assert response.status_code == 201
    body = response.json()
    assert len(body["added"]) == 1
    assert body["added"][0]["nombre"] == "Pozole verde de pollo"
    assert body["failed"] == {"platillo inventado": "could not parse LLM response"}


def test_add_recipes_rejects_empty_dish_names(client):
    response = client.post("/recipe-catalog", json={"dish_names": []})
    assert response.status_code == 422


def test_add_recipes_rejects_unknown_fields(client):
    response = client.post(
        "/recipe-catalog", json={"dish_names": ["pozole"], "extra_field": "nope"}
    )
    assert response.status_code == 422


def test_tune_recipes_by_nombre_returns_tuned_and_failed(client):
    def fake_tune(nombres):
        assert nombres == ["Pollo frito con arroz"]
        return [make_recipe("Pollo frito con arroz")], {"no existe": "no catalog entry named 'no existe' found"}

    app.dependency_overrides[get_tune_recipes_fn] = lambda: fake_tune
    try:
        response = client.post("/recipe-catalog/tune", json={"nombres": ["Pollo frito con arroz"]})
    finally:
        app.dependency_overrides.pop(get_tune_recipes_fn, None)

    assert response.status_code == 200
    body = response.json()
    assert len(body["tuned"]) == 1
    assert body["tuned"][0]["nombre"] == "Pollo frito con arroz"
    assert "no existe" in body["failed"]


def test_tune_recipes_all_true_passes_none(client):
    def fake_tune(nombres):
        assert nombres is None
        return [make_recipe()], {}

    app.dependency_overrides[get_tune_recipes_fn] = lambda: fake_tune
    try:
        response = client.post("/recipe-catalog/tune", json={"all": True})
    finally:
        app.dependency_overrides.pop(get_tune_recipes_fn, None)

    assert response.status_code == 200
    assert len(response.json()["tuned"]) == 1


def test_tune_recipes_rejects_neither_nombres_nor_all(client):
    response = client.post("/recipe-catalog/tune", json={})
    assert response.status_code == 422


def test_tune_recipes_rejects_both_nombres_and_all(client):
    response = client.post(
        "/recipe-catalog/tune", json={"nombres": ["x"], "all": True}
    )
    assert response.status_code == 422
