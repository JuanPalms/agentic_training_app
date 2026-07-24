"""Tests for the curated training-science evidence corpus loader/selector
(`training_evidence.py`). Exercised directly against the real
`config/evidencia_entrenamiento.yaml` (a small curated YAML, like the recipe
and exercise catalogs - no fakes needed) plus a missing-file case."""

from pathlib import Path

from agentic_training_app.ai.training_evidence import (
    EvidenceCard,
    load_evidence,
    select_evidence,
)


def test_load_evidence_returns_cards():
    cards = load_evidence()
    assert cards
    assert all(isinstance(c, EvidenceCard) for c in cards)
    # Every reps_rest card carries at least one usable parameter (a rep range
    # and/or a rest value) plus a citation title. Corpus-agnostic: some cards
    # legitimately provide only reps (e.g. a rep-range finding) or only rest.
    for c in (c for c in cards if c.dimension == "reps_rest"):
        has_reps = bool(c.parametros.reps_min and c.parametros.reps_max)
        has_rest = bool(c.parametros.rest_seconds)
        assert has_reps or has_rest, f"{c.id} carries no usable parameter"
        assert c.cita.titulo


def test_select_evidence_matches_dimension_goal_and_level():
    # Corpus-agnostic: don't pin to specific card ids (the corpus is
    # regenerated from the KB). Assert the filter contract instead.
    cards = select_evidence("reps_rest", "gain_muscle", "intermedio")
    assert cards
    for c in cards:
        assert c.dimension == "reps_rest"
        assert "gain_muscle" in c.goal_types
        assert "intermedio" in c.niveles


def test_select_evidence_respects_level_applicability(tmp_path):
    # Tests the level-filtering mechanism against a controlled corpus (not the
    # live file, whose card applicability changes as it's regenerated).
    path = tmp_path / "ev.yaml"
    path.write_text(
        "fichas:\n"
        "  - id: all-levels\n"
        "    dimension: reps_rest\n"
        "    goal_types: [gain_muscle]\n"
        "    niveles: [principiante, intermedio, avanzado]\n"
        "    afirmacion: aplica a todos\n"
        "    parametros: {reps_min: 8, reps_max: 12, rest_seconds: 90}\n"
        "    cita: {titulo: T1}\n"
        "  - id: trained-only\n"
        "    dimension: reps_rest\n"
        "    goal_types: [gain_muscle]\n"
        "    niveles: [intermedio, avanzado]\n"
        "    afirmacion: solo entrenados\n"
        "    parametros: {reps_min: 6, reps_max: 10, rest_seconds: 150}\n"
        "    cita: {titulo: T2}\n",
        encoding="utf-8",
    )
    beginner_ids = {c.id for c in select_evidence("reps_rest", "gain_muscle", "principiante", path=path)}
    trained_ids = {c.id for c in select_evidence("reps_rest", "gain_muscle", "avanzado", path=path)}
    assert beginner_ids == {"all-levels"}  # trained-only excluded for beginners
    assert trained_ids == {"all-levels", "trained-only"}


def test_select_evidence_empty_for_unknown_dimension():
    # An unrecognized dimension matches nothing -> empty, no error.
    assert select_evidence("nonexistent-dimension", "gain_muscle", "intermedio") == []


def test_select_evidence_covers_both_dimensions():
    # Phase 1 (reps_rest) + Phase 2 (split) are both populated for every goal.
    for gt in ("lose_weight", "gain_muscle", "recomposition"):
        assert select_evidence("reps_rest", gt, "intermedio")
        assert select_evidence("split", gt, "intermedio")


def test_load_evidence_missing_file_returns_empty(tmp_path):
    missing = tmp_path / "nope.yaml"
    assert load_evidence(missing) == []
