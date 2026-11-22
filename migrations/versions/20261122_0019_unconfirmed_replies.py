"""a reply whose send result stayed unknown is reported to staff

Phase 6 slice 4, coordinator decision on s36 (no terminal state is silent):

- ``outbound_messages.unknown_at``: when the row became ``unknown`` (the
  request may have left). Rows already ``unknown`` take their ``created_at``.
- ``outbound_messages.unconfirmed_alerted_at``: when staff were told that no
  echo confirmed it; set once, so each row is counted once.
- alert kind ``reply_unconfirmed``: one counting alert per page and alert
  window.

Additive: both columns are nullable; a partial index serves the sweep.

Revision ID: 0019
Revises: 0018
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures', 'handoff_opened', 'handoff_failed', "
    "'abuse_flagged', 'rate_limited', 'takeover_stale', 'takeover_escalated', "
    "'alerts_capped', 'llm_unavailable', 'budget_exhausted', 'write_held', "
    "'cost_cap_returned', 'replay_expired', 'inbound_failed'"
)
NEW_ALERT_KINDS = "'reply_unconfirmed'"
SWEEP_INDEX = "ix_outbound_messages_unconfirmed"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    op.add_column(
        "outbound_messages", sa.Column("unknown_at", sa.DateTime(timezone=True))
    )
    op.add_column(
        "outbound_messages",
        sa.Column("unconfirmed_alerted_at", sa.DateTime(timezone=True)),
    )
    op.execute(
        "UPDATE outbound_messages SET unknown_at = created_at "
        "WHERE status = 'unknown' AND unknown_at IS NULL"
    )
    op.create_index(
        SWEEP_INDEX,
        "outbound_messages",
        ["unknown_at"],
        postgresql_where=sa.text(
            "status = 'unknown' AND unconfirmed_alerted_at IS NULL"
        ),
    )
    _alert_kinds(f"{ALERT_KINDS}, {NEW_ALERT_KINDS}")


def downgrade() -> None:
    # The new kind's rows cannot satisfy the old constraint (test databases only).
    op.execute("DELETE FROM staff_alerts WHERE kind = 'reply_unconfirmed'")
    _alert_kinds(ALERT_KINDS)
    op.drop_index(SWEEP_INDEX, table_name="outbound_messages")
    op.drop_column("outbound_messages", "unconfirmed_alerted_at")
    op.drop_column("outbound_messages", "unknown_at")
