def main() -> None:
    """Entry point for `uv run agentic-training-app`: serves the FastAPI app."""
    import uvicorn

    from agentic_training_app.config.settings import settings

    uvicorn.run(
        "agentic_training_app.main:app",
        host=settings.api_host,
        port=settings.api_port,
    )
