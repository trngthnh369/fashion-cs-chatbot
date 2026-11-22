"""cost cap ledger, consumed turns, the cut-turn length, outage and budget alerts

Phase 5 slice 3 (plans/261119-k7q2-fashion-cs-chatbot/
phase-05-guardrails-exceptions.md):

- ``budget_windows``: reserved and spent USD and turns per scope (conversation,
  page, global) and fixed window; a reservation is a conditional update.
- ``budget_turns``: one row per (conversation, inbound seq) that reached the
  model, so a redelivery never consumes a second turn.
- ``turns.original_length``: the length of a message before the ingress cut
  (null when nothing was cut), so staff can see the stored text is incomplete.
- alert kinds ``llm_unavailable`` and ``budget_exhausted``.

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures', 'handoff_opened', 'handoff_failed', "
    "'abuse_flagged', 'rate_limited', 'takeover_stale', 'takeover_escalated', "
    "'alerts_capped'"
)
NEW_ALERT_KINDS = "'llm_unavailable', 'budget_exhausted'"
USD = sa.Numeric(14, 8)


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    op.create_table(
        "budget_windows",
        sa.Column("scope", sa.String(80), primary_key=True),
        sa.Column("window_start", sa.DateTime(timezone=True), primary_key=True),
        sa.Column("reserved_usd", USD, nullable=False, server_default="0"),
        sa.Column("spent_usd", USD, nullable=False, server_default="0"),
        sa.Column("turns", sa.Integer(), nullable=False, server_default="0"),
        sa.CheckConstraint(
            "reserved_usd >= 0 AND spent_usd >= 0 AND turns >= 0",
            name=op.f("ck_budget_windows_non_negative"),
        ),
    )
    op.create_table(
        "budget_turns",
        sa.Column("conversation_id", sa.String(64), primary_key=True),
        sa.Column("inbound_seq", sa.Integer(), primary_key=True),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
    )
    op.add_column("turns", sa.Column("original_length", sa.Integer(), nullable=True))
    _alert_kinds(f"{ALERT_KINDS}, {NEW_ALERT_KINDS}")


def downgrade() -> None:
    op.execute(
        "DELETE FROM staff_alerts WHERE kind IN ('llm_unavailable', 'budget_exhausted')"
    )
    _alert_kinds(ALERT_KINDS)
    op.drop_column("turns", "original_length")
    op.drop_table("budget_turns")
    op.drop_table("budget_windows")
