#!/usr/bin/env python
"""Standalone entry point for syncing the exercise catalog into SQLite.

Usage: uv run python scripts/sync_catalog.py

Also runs automatically on FastAPI app startup (see
``agentic_training_app.main``); this script exists so the catalog can be
(re)synced without booting the whole API, e.g. right after editing
catalogo_ejercicios.yaml.
"""

from sqlmodel import Session

from agentic_training_app.catalog_sync import sync_catalog
from agentic_training_app.db import engine, init_db


def main() -> None:
    init_db()
    with Session(engine) as session:
        count = sync_catalog(session)
    print(f"Synced {count} exercises from catalogo_ejercicios.yaml into {engine.url}")


if __name__ == "__main__":
    main()
