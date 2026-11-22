"""alert kinds for a write the breaker holds and a chat back over its cost cap

Phase 5 slice 3 (plans/261119-k7q2-fashion-cs-chatbot/
phase-05-guardrails-exceptions.md):

- ``write_held``: the LLM breaker holds confirmed writes (one counting alert per
  page and alert window).
- ``cost_cap_returned``: a released chat is still over its conversation cap and
  goes back to staff on its open cap ticket.

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-22
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures', 'handoff_opened', 'handoff_failed', "
    "'abuse_flagged', 'rate_limited', 'takeover_stale', 'takeover_escalated', "
    "'alerts_capped', 'llm_unavailable', 'budget_exhausted'"
)
NEW_ALERT_KINDS = "'write_held', 'cost_cap_returned'"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    _alert_kinds(f"{ALERT_KINDS}, {NEW_ALERT_KINDS}")


def downgrade() -> None:
    op.execute(
        "DELETE FROM staff_alerts WHERE kind IN ('write_held', 'cost_cap_returned')"
    )
    _alert_kinds(ALERT_KINDS)
