"""transcript retention: a turn's text can be scrubbed, with a purged-at marker

Phase 5 slice 4 (plans/261119-k7q2-fashion-cs-chatbot/
phase-05-guardrails-exceptions.md):

- ``turns.text`` becomes nullable; ``turns.text_purged_at`` records when the
  retention job scrubbed it. The row, its seq and ids stay: the next seq and the
  duplicate check depend on them.
- a check keeps the two in step: text is null exactly when it was purged.
- a partial index on ``created_at`` over the turns not yet purged serves the job.

Additive: no row is changed by the upgrade.

Revision ID: 0013
Revises: 0012
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "turns", sa.Column("text_purged_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.alter_column("turns", "text", existing_type=sa.Text(), nullable=True)
    op.create_check_constraint(
        op.f("ck_turns_text_purged"),
        "turns",
        "(text IS NULL) = (text_purged_at IS NOT NULL)",
    )
    op.create_index(
        "ix_turns_unpurged_created_at",
        "turns",
        ["created_at"],
        postgresql_where=sa.text("text_purged_at IS NULL"),
    )


def downgrade() -> None:
    # A purged turn has no text to restore: it gets an empty one, never a guess.
    op.drop_index("ix_turns_unpurged_created_at", table_name="turns")
    op.drop_constraint(op.f("ck_turns_text_purged"), "turns", type_="check")
    op.execute("UPDATE turns SET text = '' WHERE text IS NULL")
    op.alter_column("turns", "text", existing_type=sa.Text(), nullable=False)
    op.drop_column("turns", "text_purged_at")
