"""SQLite engine/session setup (SQLModel).

Written so a later migration to a hosted database only requires swapping the
engine URL (and, if moving off SQLite, dropping ``check_same_thread``) - no
model or query rewrite.
"""

from collections.abc import Generator

from sqlmodel import Session, SQLModel, create_engine

from agentic_training_app.config.settings import settings

# check_same_thread=False is a SQLite-only concession (FastAPI may hand a
# request to a different thread than the one that created the connection);
# it is a no-op/unneeded on a hosted DB later.
engine = create_engine(
    f"sqlite:///{settings.db_path}",
    connect_args={"check_same_thread": False},
)


def init_db() -> None:
    """Create all tables that don't exist yet. Idempotent."""
    # Import models for their side effect of registering with SQLModel's
    # metadata/registry before create_all runs.
    import agentic_training_app.models  # noqa: F401

    SQLModel.metadata.create_all(engine)


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLModel session."""
    with Session(engine) as session:
        yield session
