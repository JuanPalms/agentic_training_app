"""Shared pytest fixtures.

Tests use an isolated in-memory SQLite engine (never the real
``fit_coach.db`` file) via FastAPI's dependency-override mechanism, and never
trigger the real ``agentic_training_app.ai.*`` imports - see
``tests/test_goals_api.py`` for how the ai-engineer boundary is faked.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from agentic_training_app.catalog_sync import sync_catalog
from agentic_training_app.db import get_session
from agentic_training_app.main import app


@pytest.fixture(name="engine")
def engine_fixture():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        sync_catalog(session)
    yield engine


@pytest.fixture(name="session")
def session_fixture(engine):
    with Session(engine) as session:
        yield session


@pytest.fixture(name="client")
def client_fixture(engine):
    def get_session_override():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = get_session_override
    # Intentionally NOT used as a context manager: that would run the app's
    # lifespan (init_db()/sync_catalog() against the *real* db.engine/file),
    # which we don't want or need here since get_session is already
    # overridden to use the isolated in-memory `engine` fixture above.
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()
