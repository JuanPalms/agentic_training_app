"""Tests for the exercise catalog -> SQLite sync routine."""

from sqlmodel import select

from agentic_training_app.catalog_sync import load_catalog
from agentic_training_app.models import Exercise
from agentic_training_app.catalog_sync import sync_catalog


def test_load_catalog_has_63_exercises():
    entries = load_catalog()
    assert len(entries) == 63


def test_load_catalog_entries_have_required_fields():
    entries = load_catalog()
    for entry in entries:
        assert entry["nombre"]
        assert entry["grupo_muscular"] in {
            "pecho",
            "espalda",
            "piernas",
            "hombros",
            "brazos",
            "core",
            "gluteos",
            "pantorrillas",
        }
        assert entry["equipo_minimo"] in {"casa", "gym_basico", "gym_completo"}
        assert entry["nivel_minimo"] in {"principiante", "intermedio", "avanzado"}


def test_sync_catalog_populates_exercise_table(session):
    count = session.exec(select(Exercise)).all()
    assert len(count) == 63


def test_sync_catalog_is_idempotent(session, engine):
    # conftest's `engine` fixture already ran sync_catalog once. Run again
    # against the same engine and confirm no duplicates are created.
    from sqlmodel import Session as SQLModelSession

    with SQLModelSession(engine) as second_session:
        synced = sync_catalog(second_session)
        assert synced == 63

    rows = session.exec(select(Exercise)).all()
    assert len(rows) == 63
    names = [row.nombre for row in rows]
    assert len(names) == len(set(names))


def test_sync_catalog_upserts_by_nombre_not_duplicate_on_value_change(session, engine):
    from sqlmodel import Session as SQLModelSession

    row = session.exec(select(Exercise)).first()
    original_grupo = row.grupo_muscular

    # Mutate a mirrored row directly (simulating drift) and confirm re-sync
    # overwrites it back to the YAML's value rather than inserting a new row.
    row.grupo_muscular = "changed_for_test"
    session.add(row)
    session.commit()

    with SQLModelSession(engine) as second_session:
        sync_catalog(second_session)

    refreshed = session.exec(select(Exercise).where(Exercise.nombre == row.nombre)).first()
    assert refreshed.grupo_muscular == original_grupo
    rows = session.exec(select(Exercise)).all()
    assert len(rows) == 63
