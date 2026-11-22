"""alert kinds for queued messages that end without an answer

Phase 6 slice 1, coordinator decision on s34 (no terminal state is silent):

- ``replay_expired``: a message a shared budget refused ran out of replays;
- ``inbound_failed``: a message failed every claim (it crashed its worker).

Each is one counting alert per page and alert window.

Revision ID: 0016
Revises: 0015
Create Date: 2026-11-22
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures', 'handoff_opened', 'handoff_failed', "
    "'abuse_flagged', 'rate_limited', 'takeover_stale', 'takeover_escalated', "
    "'alerts_capped', 'llm_unavailable', 'budget_exhausted', 'write_held', "
    "'cost_cap_returned'"
)
NEW_ALERT_KINDS = "'replay_expired', 'inbound_failed'"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    _alert_kinds(f"{ALERT_KINDS}, {NEW_ALERT_KINDS}")


def downgrade() -> None:
    op.execute(
        "DELETE FROM staff_alerts WHERE kind IN ('replay_expired', 'inbound_failed')"
    )
    _alert_kinds(ALERT_KINDS)
