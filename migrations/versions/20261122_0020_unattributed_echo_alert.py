"""a page message that names no app is reported to staff

Phase 6 slice 4, end review: an echo that is in none of our replies and names
no app cannot be told apart from a staff reply, so it takes nothing; staff are
told instead (alert kind ``echo_unattributed``, one counting alert per page and
alert window), so a staff reply the bot may answer over is never silent.

Revision ID: 0020
Revises: 0019
Create Date: 2026-11-22
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures', 'handoff_opened', 'handoff_failed', "
    "'abuse_flagged', 'rate_limited', 'takeover_stale', 'takeover_escalated', "
    "'alerts_capped', 'llm_unavailable', 'budget_exhausted', 'write_held', "
    "'cost_cap_returned', 'replay_expired', 'inbound_failed', 'reply_unconfirmed'"
)
NEW_ALERT_KINDS = "'echo_unattributed'"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    _alert_kinds(f"{ALERT_KINDS}, {NEW_ALERT_KINDS}")


def downgrade() -> None:
    # The new kind's rows cannot satisfy the old constraint (test databases only).
    op.execute("DELETE FROM staff_alerts WHERE kind = 'echo_unattributed'")
    _alert_kinds(ALERT_KINDS)
