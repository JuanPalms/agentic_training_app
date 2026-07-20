"""Exercise catalog sync routine, per ARCHITECTURE.md Section 4.1.

Reads ``config/catalogo_ejercicios.yaml`` (the source of truth - never
mutated by this module) and upserts rows into the `Exercise` table by
`nombre`. Idempotent: safe to run on every app startup or repeatedly via
``scripts/sync_catalog.py``.
"""

import logging
from pathlib import Path
from typing import Any

import yaml
from sqlmodel import Session, select

from agentic_training_app.models import Exercise

logger = logging.getLogger("agentic_training_app.catalog_sync")

DEFAULT_CATALOG_PATH = (
    Path(__file__).resolve().parent / "config" / "catalogo_ejercicios.yaml"
)

_REQUIRED_FIELDS = ("nombre", "grupo_muscular", "patron_movimiento", "equipo_minimo", "nivel_minimo")


def load_catalog(path: Path = DEFAULT_CATALOG_PATH) -> list[dict[str, Any]]:
    """Parse the YAML catalog into a list of raw exercise dicts."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    entries = data.get("ejercicios", [])
    for i, entry in enumerate(entries):
        missing = [field for field in _REQUIRED_FIELDS if field not in entry]
        if missing:
            raise ValueError(
                f"catalogo_ejercicios.yaml entry #{i} is missing required field(s): {missing}"
            )
    return entries


def sync_catalog(session: Session, path: Path = DEFAULT_CATALOG_PATH) -> int:
    """Upsert every catalog entry into the `Exercise` table, by `nombre`.

    Returns the number of entries processed. Idempotent - re-running with an
    unchanged YAML file is a no-op in effect (updates existing rows in place
    rather than duplicating them).
    """
    entries = load_catalog(path)

    for entry in entries:
        nombre = entry["nombre"]
        existing = session.exec(select(Exercise).where(Exercise.nombre == nombre)).first()
        if existing is None:
            existing = Exercise(nombre=nombre)
            session.add(existing)

        existing.grupo_muscular = entry["grupo_muscular"]
        existing.patron_movimiento = entry["patron_movimiento"]
        existing.equipo_minimo = entry["equipo_minimo"]
        existing.nivel_minimo = entry["nivel_minimo"]

    session.commit()
    logger.info(
        "catalog_sync.complete",
        extra={"run_id": None, "entries_synced": len(entries)},
    )
    return len(entries)
