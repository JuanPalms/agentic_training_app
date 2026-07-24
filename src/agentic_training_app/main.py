"""FastAPI app instance: wires routers + startup-time catalog sync."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlmodel import Session

from agentic_training_app.api.goals import router as goals_router
from agentic_training_app.api.recipe_catalog import router as recipe_catalog_router
from agentic_training_app.catalog_sync import sync_catalog
from agentic_training_app.config.settings import settings
from agentic_training_app.db import engine, init_db
from agentic_training_app.logging_config import configure_logging

configure_logging(settings.log_level)
logger = logging.getLogger("agentic_training_app.main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    init_db()
    with Session(engine) as session:
        synced = sync_catalog(session)
    logger.info(
        "startup.catalog_synced",
        extra={"run_id": None, "entries_synced": synced},
    )
    yield


app = FastAPI(
    title="fit_coach",
    description=(
        "Goal-driven workout + diet generation MVP. POST /goals blocks "
        "synchronously for workout-agent + meal-RAG generation "
        f"(plausibly tens of seconds; see request_timeout_seconds="
        f"{settings.request_timeout_seconds} for the documented client-side "
        "timeout expectation)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(goals_router)
app.include_router(recipe_catalog_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
