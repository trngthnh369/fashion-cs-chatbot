"""queue replay counter and reply order

Phase 6 slice 1 review fixes
(plans/261119-k7q2-fashion-cs-chatbot/phase-06-channels.md):

- ``inbound_messages.replays``: how many times a shared-budget refusal sent the
  row back; the replay cap counts these alone, so a conflict or a crash no
  longer uses it up. ``attempts`` now counts claims since the last outcome.
- ``outbound_messages.seq``: the reply turn's sequence number, so one
  conversation's replies go out in order (an index serves the check).

Additive: existing rows get 0 (both tables are new in 0014).

Revision ID: 0015
Revises: 0014
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "inbound_messages",
        sa.Column("replays", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "outbound_messages",
        sa.Column("seq", sa.Integer(), server_default="0", nullable=False),
    )
    op.create_index(
        "ix_outbound_messages_conversation",
        "outbound_messages",
        ["conversation_id", "seq"],
    )


def downgrade() -> None:
    op.drop_index("ix_outbound_messages_conversation", table_name="outbound_messages")
    op.drop_column("outbound_messages", "seq")
    op.drop_column("inbound_messages", "replays")
