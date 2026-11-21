"""staff alert for a handoff that could not be written

When the ticket for a complaint cannot be written (refused for good, or still
failing after the commit retries), the runner puts the conversation in takeover
itself and raises a ``handoff_failed`` alert, so the customer is never left with
a bot that is silent and no staff who know (Phase 5 slice 1 review).

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-22
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures', 'handoff_opened'"
)
FAILED_ALERT = "'handoff_failed'"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    _alert_kinds(f"{ALERT_KINDS}, {FAILED_ALERT}")


def downgrade() -> None:
    op.execute("DELETE FROM staff_alerts WHERE kind = 'handoff_failed'")
    _alert_kinds(ALERT_KINDS)
