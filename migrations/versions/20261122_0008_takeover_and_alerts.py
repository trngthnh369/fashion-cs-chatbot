"""staff takeover with who and why, explicit release; handoff alerts with priority

Phase 5 slice 1 (plans/261119-k7q2-fashion-cs-chatbot/
phase-05-guardrails-exceptions.md):
a takeover records its source (``handoff`` or ``staff``) and who took it, and is
cleared only by an explicit release; a new handoff ticket raises a
``handoff_opened`` staff alert carrying the ticket's priority, which staff
acknowledge.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures'"
)
HANDOFF_ALERT = "'handoff_opened'"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    op.add_column(
        "conversations", sa.Column("takeover_source", sa.String(16), nullable=True)
    )
    op.add_column(
        "conversations", sa.Column("takeover_by", sa.String(64), nullable=True)
    )
    op.add_column(
        "conversations",
        sa.Column("released_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "conversations", sa.Column("released_by", sa.String(64), nullable=True)
    )
    # Every takeover before this revision came from the handoff tool.
    op.execute("UPDATE conversations SET takeover_source = 'handoff' WHERE takeover")
    op.create_check_constraint(
        op.f("ck_conversations_takeover_source"),
        "conversations",
        "takeover_source IS NULL OR takeover_source IN ('handoff', 'staff')",
    )
    op.add_column(
        "staff_alerts",
        sa.Column("priority", sa.String(8), server_default="normal", nullable=False),
    )
    op.add_column("staff_alerts", sa.Column("ticket_id", sa.String(32), nullable=True))
    op.add_column(
        "staff_alerts",
        sa.Column("acked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column("staff_alerts", sa.Column("acked_by", sa.String(64), nullable=True))
    op.create_check_constraint(
        op.f("ck_staff_alerts_priority"),
        "staff_alerts",
        "priority IN ('low', 'normal', 'high')",
    )
    op.create_check_constraint(
        op.f("ck_staff_alerts_status"), "staff_alerts", "status IN ('open', 'acked')"
    )
    _alert_kinds(f"{ALERT_KINDS}, {HANDOFF_ALERT}")


def downgrade() -> None:
    op.execute("DELETE FROM staff_alerts WHERE kind = 'handoff_opened'")
    _alert_kinds(ALERT_KINDS)
    op.drop_constraint(op.f("ck_staff_alerts_status"), "staff_alerts", type_="check")
    op.drop_constraint(op.f("ck_staff_alerts_priority"), "staff_alerts", type_="check")
    op.drop_column("staff_alerts", "acked_by")
    op.drop_column("staff_alerts", "acked_at")
    op.drop_column("staff_alerts", "ticket_id")
    op.drop_column("staff_alerts", "priority")
    op.drop_constraint(
        op.f("ck_conversations_takeover_source"), "conversations", type_="check"
    )
    op.drop_column("conversations", "released_by")
    op.drop_column("conversations", "released_at")
    op.drop_column("conversations", "takeover_by")
    op.drop_column("conversations", "takeover_source")
