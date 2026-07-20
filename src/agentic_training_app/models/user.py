"""User SQLModel table, per ARCHITECTURE.md Section 3.1.

No auth fields for MVP - single implicit row, treated as the sole tenant.
No user-scoping query logic exists yet (deliberately, per SPEC.md Section 5 /
ARCHITECTURE.md Section 2).
"""

from datetime import datetime

from sqlmodel import Field, SQLModel


class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)
