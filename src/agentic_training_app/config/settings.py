"""App/DB configuration via pydantic-settings.

Owned by backend-developer. Deliberately excludes any Bedrock/Pinecone
credentials or config - ai-engineer owns those in their own settings module.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Backend-developer's app configuration.

    All values are overridable via environment variables prefixed
    ``FIT_COACH_`` (e.g. ``FIT_COACH_DB_PATH=./data/fit_coach.db``) or a
    ``.env`` file in the project root.
    """

    db_path: str = "fit_coach.db"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    # SPEC.md Section 5 / ARCHITECTURE.md Section 1: R2+R3 run synchronously
    # inside POST /goals and can plausibly take tens of seconds. This value is
    # documented for whoever configures a reverse proxy or an HTTP client
    # (e.g. Postman) in front of/against this API - uvicorn itself has no
    # default request timeout, so this is informational rather than wired
    # into a hard server-side cutoff for MVP.
    request_timeout_seconds: int = 120

    model_config = SettingsConfigDict(
        env_prefix="FIT_COACH_",
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
