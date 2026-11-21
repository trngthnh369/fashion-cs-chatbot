"""durable conversation state, inbound ids, per-page lookup budget

- ``conversations.state_version``: compare-and-set counter for the engine's state
  writes (a concurrent writer is refused, nothing is overwritten).
- ``turns.inbound_id``: the channel's message id, unique per conversation, so a
  retried delivery inserts the customer message at most once.
- ``order_lookup_attempts.page_id``: failed phone-tail checks are also budgeted per
  page across every requester; rows written before this revision have none.
- ``staff_alerts.kind`` admits ``page_verification_failures``.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = "'requester_verification_failures', 'order_verification_failures'"
PAGE_ALERT = "'page_verification_failures'"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column("state_version", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column("turns", sa.Column("inbound_id", sa.String(128), nullable=True))
    op.create_unique_constraint(
        op.f("uq_turns_conversation_id_inbound_id"),
        "turns",
        ["conversation_id", "inbound_id"],
    )
    op.add_column(
        "order_lookup_attempts", sa.Column("page_id", sa.String(64), nullable=True)
    )
    op.create_index(
        op.f("ix_order_lookup_attempts_page_id_at"),
        "order_lookup_attempts",
        ["page_id", "at"],
    )
    _alert_kinds(f"{ALERT_KINDS}, {PAGE_ALERT}")


def downgrade() -> None:
    op.execute("DELETE FROM staff_alerts WHERE kind = 'page_verification_failures'")
    _alert_kinds(ALERT_KINDS)
    op.drop_index(
        op.f("ix_order_lookup_attempts_page_id_at"),
        table_name="order_lookup_attempts",
    )
    op.drop_column("order_lookup_attempts", "page_id")
    op.drop_constraint(
        op.f("uq_turns_conversation_id_inbound_id"), "turns", type_="unique"
    )
    op.drop_column("turns", "inbound_id")
    op.drop_column("conversations", "state_version")
