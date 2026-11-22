"""staff close a handoff ticket

Phase 6 slice 2 (plans/261119-k7q2-fashion-cs-chatbot/phase-06-channels.md):
``handoff_tickets.closed_at`` and ``closed_by``, and a check that the status is
``open`` or ``closed``. A closed ticket ends its conversation's transcript hold.

Additive: every existing ticket is ``open``.

Revision ID: 0017
Revises: 0016
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("handoff_tickets", sa.Column("closed_at", sa.DateTime(timezone=True)))
    op.add_column("handoff_tickets", sa.Column("closed_by", sa.String(64)))
    op.create_check_constraint(
        op.f("ck_handoff_tickets_status"),
        "handoff_tickets",
        "status IN ('open', 'closed')",
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_handoff_tickets_status"), "handoff_tickets", type_="check"
    )
    op.drop_column("handoff_tickets", "closed_by")
    op.drop_column("handoff_tickets", "closed_at")
