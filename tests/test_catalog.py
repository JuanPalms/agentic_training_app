"""Unit tests for the ordinal equipment/experience-level filtering logic
against the real catalogo_ejercicios.yaml (no mocking - this is a local file
read, not a network call)."""

from agentic_training_app.ai.catalog import (
    CatalogExercise,
    equipment_satisfies,
    filter_catalog,
    level_satisfies,
    load_catalog,
    satisfies_constraints,
)


def test_load_catalog_has_63_exercises():
    catalog = load_catalog()
    assert len(catalog) == 63


def test_load_catalog_returns_catalog_exercise_instances():
    catalog = load_catalog()
    assert all(isinstance(e, CatalogExercise) for e in catalog)


def test_equipment_ordinal_ordering():
    assert equipment_satisfies("casa", "casa") is True
    assert equipment_satisfies("casa", "gym_basico") is True
    assert equipment_satisfies("casa", "gym_completo") is True
    assert equipment_satisfies("gym_basico", "casa") is False
    assert equipment_satisfies("gym_completo", "gym_basico") is False
    assert equipment_satisfies("gym_completo", "gym_completo") is True


def test_level_ordinal_ordering():
    assert level_satisfies("principiante", "principiante") is True
    assert level_satisfies("principiante", "avanzado") is True
    assert level_satisfies("intermedio", "principiante") is False
    assert level_satisfies("avanzado", "intermedio") is False


def test_satisfies_constraints_requires_both():
    exercise = CatalogExercise(
        nombre="Press de banca con barra",
        grupo_muscular="pecho",
        patron_movimiento="empuje_horizontal",
        equipo_minimo="gym_basico",
        nivel_minimo="principiante",
    )
    # gym_basico equipment ok, but principiante-only user still satisfies (principiante <= principiante)
    assert satisfies_constraints(exercise, "gym_basico", "principiante") is True
    # casa equipment insufficient (gym_basico > casa)
    assert satisfies_constraints(exercise, "casa", "avanzado") is False


def test_filter_catalog_excludes_above_equipment_and_level():
    catalog = load_catalog()
    filtered = filter_catalog(catalog, equipment_available="casa", experience_level="principiante")
    assert len(filtered) > 0
    for e in filtered:
        assert equipment_satisfies(e.equipo_minimo, "casa")
        assert level_satisfies(e.nivel_minimo, "principiante")
    # A gym_completo/avanzado-only exercise must not appear for a casa/principiante goal.
    names = {e.nombre for e in filtered}
    assert "Sentadilla Hack" not in names  # gym_completo/intermedio
    assert "Peso muerto con barra" not in names  # gym_basico/avanzado


def test_filter_catalog_by_muscle_group():
    catalog = load_catalog()
    filtered = filter_catalog(
        catalog, equipment_available="gym_completo", experience_level="avanzado", grupo_muscular="pantorrillas"
    )
    assert all(e.grupo_muscular == "pantorrillas" for e in filtered)
    assert len(filtered) == 2


def test_casa_equipment_has_no_pantorrillas_exercises():
    # Documented catalog characteristic (see AI_NOTES.md): both `pantorrillas`
    # entries require at least gym_basico, so a `casa` Goal must exclude this
    # muscle group from the split entirely rather than fail to find a substitute.
    catalog = load_catalog()
    filtered = filter_catalog(catalog, equipment_available="casa", experience_level="avanzado", grupo_muscular="pantorrillas")
    assert filtered == []
