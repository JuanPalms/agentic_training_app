"""Tests for R5's ingestion pipeline. No real pypdf/Bedrock/Pinecone I/O -
PDF extraction is monkeypatched, and the LLM/embedder/index are fakes."""

import json
from pathlib import Path

import pytest

from agentic_training_app.ingestion import ingest_cookbooks as ingestion


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeModel:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)

    def invoke(self, messages):
        if self._responses:
            return FakeMessage(self._responses.pop(0))
        return FakeMessage("[]")


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeIndex:
    def __init__(self):
        self.upserted: list[dict] = []

    def upsert(self, vectors, namespace):
        self.upserted.extend({"namespace": namespace, **v} for v in vectors)


def test_list_cookbook_pdfs_missing_dir_returns_empty(tmp_path):
    missing = tmp_path / "does_not_exist"
    assert ingestion.list_cookbook_pdfs(missing) == []


def test_list_cookbook_pdfs_empty_dir_returns_empty(tmp_path):
    empty_dir = tmp_path / "cookbooks"
    empty_dir.mkdir()
    assert ingestion.list_cookbook_pdfs(empty_dir) == []


def test_list_cookbook_pdfs_finds_pdfs(tmp_path):
    cookbooks_dir = tmp_path / "cookbooks"
    cookbooks_dir.mkdir()
    (cookbooks_dir / "a.pdf").write_bytes(b"%PDF-1.4 fake")
    (cookbooks_dir / "notes.txt").write_text("ignore me")
    pdfs = ingestion.list_cookbook_pdfs(cookbooks_dir)
    assert [p.name for p in pdfs] == ["a.pdf"]


def test_recipe_identity_is_stable_and_order_independent_of_case():
    id1 = ingestion.recipe_identity("book.pdf", "Tacos Al Pastor")
    id2 = ingestion.recipe_identity("book.pdf", "  tacos al pastor  ")
    assert id1 == id2


def test_recipe_identity_differs_by_cookbook_or_name():
    base = ingestion.recipe_identity("book.pdf", "Tacos")
    other_book = ingestion.recipe_identity("other.pdf", "Tacos")
    other_name = ingestion.recipe_identity("book.pdf", "Burritos")
    assert base != other_book
    assert base != other_name


def test_segment_recipes_parses_valid_json_array():
    response = json.dumps(
        [
            {
                "name": "Tacos al Pastor",
                "cuisine": "mexican",
                "ingredients": ["pork", "pineapple", "tortillas"],
                "preparation": "Marinate and grill.",
            }
        ]
    )
    model = FakeModel(responses=[response])
    recipes = ingestion.segment_recipes(model, "some raw pdf text")
    assert len(recipes) == 1
    assert recipes[0]["name"] == "Tacos al Pastor"
    assert recipes[0]["cuisine"] == "mexican"


def test_segment_recipes_returns_empty_on_unparseable_output():
    model = FakeModel(responses=["not json"])
    recipes = ingestion.segment_recipes(model, "some raw pdf text")
    assert recipes == []


def test_segment_recipes_skips_incomplete_entries():
    response = json.dumps([{"name": "No ingredients recipe", "cuisine": "italian", "ingredients": []}])
    model = FakeModel(responses=[response])
    recipes = ingestion.segment_recipes(model, "text")
    assert recipes == []


def test_estimate_nutrition_parses_valid_json():
    response = json.dumps(
        {"servings_assumed": 4, "calories": 550.0, "protein_g": 30.0, "carbs_g": 60.0, "fat_g": 15.0}
    )
    model = FakeModel(responses=[response])
    recipe = {"name": "Tacos", "ingredients": ["pork"], "preparation": "grill"}
    nutrition = ingestion.estimate_nutrition(model, recipe)
    assert nutrition["calories"] == 550.0
    assert nutrition["protein_g"] == 30.0


def test_estimate_nutrition_falls_back_to_zero_on_unparseable_output():
    model = FakeModel(responses=["garbage"])
    recipe = {"name": "Tacos", "ingredients": ["pork"], "preparation": "grill"}
    nutrition = ingestion.estimate_nutrition(model, recipe)
    assert nutrition["calories"] == 0.0
    assert nutrition["protein_g"] is None


def test_ingest_cookbook_pdf_upserts_by_stable_id(monkeypatch, tmp_path):
    fake_pdf = tmp_path / "libro.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(ingestion, "extract_text_from_pdf", lambda path: "raw cookbook text")

    segment_response = json.dumps(
        [
            {
                "name": "Tacos al Pastor",
                "cuisine": "mexican",
                "ingredients": ["pork", "pineapple"],
                "preparation": "grill",
            }
        ]
    )
    nutrition_response = json.dumps(
        {"servings_assumed": 4, "calories": 500.0, "protein_g": 25.0, "carbs_g": 40.0, "fat_g": 20.0}
    )
    model = FakeModel(responses=[segment_response, nutrition_response])
    embedder = FakeEmbedder()
    index = FakeIndex()

    count = ingestion.ingest_cookbook_pdf(fake_pdf, model, embedder, index, namespace="recipe-corpus")

    assert count == 1
    assert len(index.upserted) == 1
    vector = index.upserted[0]
    expected_id = ingestion.recipe_identity("libro.pdf", "Tacos al Pastor")
    assert vector["id"] == expected_id
    assert vector["metadata"]["nutrition_source"] == "llm_estimated"
    assert vector["metadata"]["source_cookbook"] == "libro.pdf"
    assert vector["metadata"]["base_kcal"] == 500.0


def test_ingest_cookbook_pdf_rerun_upserts_same_id_not_a_duplicate(monkeypatch, tmp_path):
    """Re-running ingestion on the same cookbook must reuse the same vector id
    (Pinecone upsert-by-id semantics make this idempotent) rather than
    creating a second entry for the same recipe."""

    fake_pdf = tmp_path / "libro.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(ingestion, "extract_text_from_pdf", lambda path: "raw cookbook text")

    segment_response = json.dumps(
        [
            {
                "name": "Tacos al Pastor",
                "cuisine": "mexican",
                "ingredients": ["pork", "pineapple"],
                "preparation": "grill",
            }
        ]
    )
    nutrition_response = json.dumps(
        {"servings_assumed": 4, "calories": 500.0, "protein_g": 25.0, "carbs_g": 40.0, "fat_g": 20.0}
    )
    embedder = FakeEmbedder()
    index = FakeIndex()

    ingestion.ingest_cookbook_pdf(
        fake_pdf, FakeModel(responses=[segment_response, nutrition_response]), embedder, index, "recipe-corpus"
    )
    ingestion.ingest_cookbook_pdf(
        fake_pdf, FakeModel(responses=[segment_response, nutrition_response]), embedder, index, "recipe-corpus"
    )

    ids_upserted = [v["id"] for v in index.upserted]
    assert len(ids_upserted) == 2  # two upsert calls...
    assert len(set(ids_upserted)) == 1  # ...but the same id both times (Pinecone would overwrite, not duplicate)


def test_ingest_cookbook_pdf_skips_pdf_with_no_extractable_text(monkeypatch, tmp_path):
    fake_pdf = tmp_path / "scanned.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(ingestion, "extract_text_from_pdf", lambda path: "")
    index = FakeIndex()
    count = ingestion.ingest_cookbook_pdf(fake_pdf, FakeModel([]), FakeEmbedder(), index, "recipe-corpus")
    assert count == 0
    assert index.upserted == []
