"""Tests for the training-science ingestion + evidence-card-builder pipelines.
No real Bedrock/Pinecone: LLM, embedder and Pinecone index are all faked. The
central guarantee under test is CITATION INTEGRITY - a generated card's
citation always comes from an ingested statement's metadata, never invented,
and cards referencing a non-existent statement are dropped."""

import json

from agentic_training_app.ai.evidence_builder import (
    build_evidence_cards,
    synthesize_cards,
    write_candidate_yaml,
)
from agentic_training_app.ingestion.ingest_training_science import (
    extract_statements,
    load_sidecar_citation,
    statement_identity,
)


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return FakeMessage(self._responses.pop(0) if self._responses else "[]")


class FakeEmbedder:
    def embed_query(self, text):
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeIndex:
    def __init__(self, matches):
        self._matches = matches
        self.upserts = []

    def upsert(self, vectors, namespace):
        self.upserts.extend(vectors)

    def query(self, vector, top_k, namespace, include_metadata, filter=None):
        return {"matches": self._matches}


# --- ingestion helpers ------------------------------------------------------


def test_load_sidecar_citation_reads_yaml(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    sidecar = tmp_path / "paper.pdf.meta.yaml"
    sidecar.write_text(
        "titulo: Un meta-analisis\nautores: Perez J, Lopez M\nanio: 2023\ndoi: 10.1000/xyz\n",
        encoding="utf-8",
    )
    citation = load_sidecar_citation(pdf)
    assert citation == {"titulo": "Un meta-analisis", "autores": "Perez J, Lopez M", "anio": 2023, "doi": "10.1000/xyz"}


def test_load_sidecar_citation_absent_returns_none(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    assert load_sidecar_citation(pdf) is None


def test_extract_statements_keeps_only_valid_dimension_entries():
    llm = FakeLLM([
        json.dumps([
            {"dimension": "reps_rest", "afirmacion": "6-12 reps para hipertrofia", "reps_min": 6, "reps_max": 12},
            {"dimension": "bogus", "afirmacion": "irrelevante"},
            {"dimension": "split", "afirmacion": "cada grupo 2x/semana"},
            {"afirmacion": "sin dimension"},
        ])
    ])
    out = extract_statements(llm, "some chunk")
    dims = [s["dimension"] for s in out]
    assert dims == ["reps_rest", "split"]


def test_statement_identity_is_stable_and_normalized():
    a = statement_identity("doc.pdf", "reps_rest", "6-12  Reps  ")
    b = statement_identity("doc.pdf", "reps_rest", "6-12 reps")
    assert a == b  # case/whitespace-insensitive


# --- card builder / citation integrity --------------------------------------


def _statement(idx_afirm, verified=True, **cita):
    md = {
        "dimension": "reps_rest",
        "afirmacion": idx_afirm,
        "aplica_a": "trained",
        "reps_min": 6,
        "reps_max": 12,
        "rest_seconds": 90,
        "citation_verified": verified,
    }
    for k, v in cita.items():
        md[f"cita_{k}"] = v
    return md


def test_synthesize_cards_attaches_citation_from_statement_metadata():
    statements = [
        _statement("6-12 reps con descanso 90s para entrenados", titulo="Paper A", autores="Autor X", anio=2022, doi="10.1/a"),
    ]
    llm = FakeLLM([
        json.dumps([
            {"source_index": 0, "afirmacion": "Usar 6-12 reps y ~90s de descanso.", "reps_min": 6, "reps_max": 12, "rest_seconds": 90}
        ])
    ])
    cards = synthesize_cards(llm, "reps_rest", "gain_muscle", statements)
    assert len(cards) == 1
    card = cards[0]
    # Citation comes verbatim from the statement metadata, not the LLM.
    assert card["cita"] == {"titulo": "Paper A", "autores": "Autor X", "anio": 2022, "doi": "10.1/a"}
    assert card["goal_types"] == ["gain_muscle"]
    assert card["niveles"] == ["intermedio", "avanzado"]  # from aplica_a="trained"
    assert card["parametros"] == {"reps_min": 6, "reps_max": 12, "rest_seconds": 90}
    assert card["citation_verified"] is True


def test_synthesize_cards_drops_card_referencing_nonexistent_statement():
    statements = [_statement("una afirmacion", titulo="Paper A")]
    # LLM hallucinates source_index=5 (out of range) -> card must be dropped.
    llm = FakeLLM([json.dumps([{"source_index": 5, "afirmacion": "algo", "reps_min": 8, "reps_max": 12}])])
    cards = synthesize_cards(llm, "reps_rest", "gain_muscle", statements)
    assert cards == []


def test_synthesize_cards_propagates_unverified_flag():
    statements = [_statement("afirm", verified=False, titulo="Paper sin sidecar")]
    llm = FakeLLM([json.dumps([{"source_index": 0, "afirmacion": "rec", "reps_min": 6, "reps_max": 10, "rest_seconds": 120}])])
    cards = synthesize_cards(llm, "reps_rest", "gain_muscle", statements)
    assert cards[0]["citation_verified"] is False


def test_build_evidence_cards_end_to_end_with_fakes():
    match = {"id": "s1", "score": 0.9, "metadata": _statement("6-12 reps", titulo="Paper A", doi="10.1/a")}
    index = FakeIndex(matches=[match])
    embedder = FakeEmbedder()
    # One synthesize response reused for every (dimension, goal_type) query.
    llm = FakeLLM([
        json.dumps([{"source_index": 0, "afirmacion": "rec", "reps_min": 6, "reps_max": 12, "rest_seconds": 90}])
        for _ in range(3)
    ])
    cards = build_evidence_cards(
        dimensions=("reps_rest",),
        goal_types=("lose_weight", "gain_muscle", "recomposition"),
        llm=llm,
        embedder=embedder,
        index=index,
    )
    assert len(cards) == 3
    assert {c["goal_types"][0] for c in cards} == {"lose_weight", "gain_muscle", "recomposition"}
    assert all(c["cita"]["titulo"] == "Paper A" for c in cards)


def test_write_candidate_yaml_roundtrips(tmp_path):
    import yaml

    cards = [{"id": "x", "dimension": "reps_rest", "goal_types": ["gain_muscle"], "niveles": ["intermedio"],
              "afirmacion": "rec", "parametros": {"reps_min": 6, "reps_max": 12, "rest_seconds": 90},
              "cita": {"titulo": "Paper A"}, "citation_verified": False}]
    path = write_candidate_yaml(cards, tmp_path / "cand.yaml")
    with path.open(encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    assert loaded["fichas"][0]["id"] == "x"
    assert loaded["fichas"][0]["cita"]["titulo"] == "Paper A"
