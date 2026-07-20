"""Exercise SQLModel table - a mirror of catalogo_ejercicios.yaml.

Per ARCHITECTURE.md Section 4.1: the YAML file remains the source of truth.
This table is a derived, queryable mirror populated by an idempotent
upsert-by-`nombre` sync routine (see ``agentic_training_app.catalog_sync``),
never hand-edited directly.
"""

from sqlmodel import Field, SQLModel

from agentic_training_app.models.goal import EquipmentLevel, ExperienceLevel


class Exercise(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    nombre: str = Field(unique=True, index=True)
    grupo_muscular: str  # one of 8 fixed values, validated at load time
    patron_movimiento: str  # one of 8 fixed values
    equipo_minimo: EquipmentLevel
    nivel_minimo: ExperienceLevel
