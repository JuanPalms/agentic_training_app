"""Loads and queries the real MVP exercise catalog
(`config/catalogo_ejercicios.yaml`) directly, per ARCHITECTURE.md Section 4.1
("ai-engineer's agent still receives catalog content as context ... by
querying the Exercise table or the YAML directly, whichever is more ergonomic
inside the LangGraph node") and the task instructions explicitly allowing
ai-engineer to read the YAML directly rather than going through
backend-developer's SQLite mirror.

Also owns the ordinal comparison logic for the R2 hard constraint:
`exercise.equipo_minimo <= Goal.equipment_available` AND
`exercise.nivel_minimo <= Goal.experience_level`.
"""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

from agentic_training_app.schemas.contracts import EquipmentLevel, ExperienceLevel

# Ordinal orderings, verbatim per the YAML file's header comments (SPEC.md R2 /
# ARCHITECTURE.md Section 2). Lower index == less demanding == satisfies more goals.
EQUIPMENT_ORDER: dict[str, int] = {
    EquipmentLevel.casa.value: 0,
    EquipmentLevel.gym_basico.value: 1,
    EquipmentLevel.gym_completo.value: 2,
}
LEVEL_ORDER: dict[str, int] = {
    ExperienceLevel.principiante.value: 0,
    ExperienceLevel.intermedio.value: 1,
    ExperienceLevel.avanzado.value: 2,
}

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[1] / "config" / "catalogo_ejercicios.yaml"

MUSCLE_GROUPS = (
    "pecho",
    "espalda",
    "piernas",
    "hombros",
    "brazos",
    "core",
    "gluteos",
    "pantorrillas",
)


class CatalogExercise(BaseModel):
    nombre: str
    grupo_muscular: str
    patron_movimiento: str
    equipo_minimo: str
    nivel_minimo: str


def equipment_satisfies(exercise_equipo_minimo: str, goal_equipment_available: str) -> bool:
    """True if exercise.equipo_minimo <= goal.equipment_available (ordinal)."""

    return EQUIPMENT_ORDER[exercise_equipo_minimo] <= EQUIPMENT_ORDER[goal_equipment_available]


def level_satisfies(exercise_nivel_minimo: str, goal_experience_level: str) -> bool:
    """True if exercise.nivel_minimo <= goal.experience_level (ordinal)."""

    return LEVEL_ORDER[exercise_nivel_minimo] <= LEVEL_ORDER[goal_experience_level]


def satisfies_constraints(
    exercise: CatalogExercise, equipment_available: str, experience_level: str
) -> bool:
    return equipment_satisfies(exercise.equipo_minimo, equipment_available) and level_satisfies(
        exercise.nivel_minimo, experience_level
    )


@lru_cache(maxsize=4)
def _load_catalog_cached(path_str: str) -> tuple[CatalogExercise, ...]:
    path = Path(path_str)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    entries = raw.get("ejercicios", []) if raw else []
    return tuple(CatalogExercise(**entry) for entry in entries)


def load_catalog(path: Path | None = None) -> list[CatalogExercise]:
    """Loads the full 63-exercise catalog. Cached by path so repeated LangGraph
    node calls within a single request/process don't re-parse the YAML."""

    resolved = path or DEFAULT_CATALOG_PATH
    return list(_load_catalog_cached(str(resolved)))


def filter_catalog(
    catalog: list[CatalogExercise],
    equipment_available: str,
    experience_level: str,
    grupo_muscular: str | None = None,
) -> list[CatalogExercise]:
    """Returns only exercises the Goal is actually allowed to use (ordinal
    constraint), optionally further narrowed to one muscle group."""

    return [
        e
        for e in catalog
        if satisfies_constraints(e, equipment_available, experience_level)
        and (grupo_muscular is None or e.grupo_muscular == grupo_muscular)
    ]


def index_by_nombre(catalog: list[CatalogExercise]) -> dict[str, CatalogExercise]:
    return {e.nombre: e for e in catalog}
