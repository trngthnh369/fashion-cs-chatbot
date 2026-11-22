"""durable inbound queue and reply outbox

Phase 6 slice 1 (plans/261119-k7q2-fashion-cs-chatbot/phase-06-channels.md):

- ``inbound_messages``: every platform message stored before the webhook
  answers, unique on the platform message id; the worker's queue (claim token,
  lease, deferral for replays). The text stays only until the row is done.
- ``outbound_messages``: every reply, written with the reply turn; sent after
  the send-time checks, never re-sent once its result is unknown.

Additive: no existing row is touched.

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "inbound_messages",
        sa.Column(
            "queue_id", sa.BigInteger(), sa.Identity(always=True), primary_key=True
        ),
        sa.Column("message_id", sa.String(128), nullable=False),
        sa.Column("channel", sa.String(16), nullable=False),
        sa.Column("page_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("conversation_id", sa.String(64), nullable=False),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column(
            "image_present", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("echo_metadata", sa.String(128), nullable=True),
        sa.Column("status", sa.String(12), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("not_before", TZ, nullable=False),
        sa.Column("lease_until", TZ, nullable=True),
        sa.Column("claim_token", sa.String(32), nullable=True),
        sa.Column("reason", sa.String(32), nullable=True),
        sa.Column("received_at", TZ, nullable=False),
        sa.Column("done_at", TZ, nullable=True),
        sa.UniqueConstraint("message_id", name=op.f("uq_inbound_messages_message_id")),
        sa.CheckConstraint(
            "status IN ('pending', 'processing', 'deferred', 'done', 'expired', "
            "'failed')",
            name=op.f("ck_inbound_messages_status"),
        ),
        sa.CheckConstraint(
            "kind IN ('message', 'echo')", name=op.f("ck_inbound_messages_kind")
        ),
    )
    op.create_index(
        "ix_inbound_messages_claimable", "inbound_messages", ["status", "not_before"]
    )
    op.create_index(
        "ix_inbound_messages_conversation",
        "inbound_messages",
        ["conversation_id", "queue_id"],
    )
    op.create_table(
        "outbound_messages",
        sa.Column("outbound_id", sa.String(80), primary_key=True),
        sa.Column("conversation_id", sa.String(64), nullable=False),
        sa.Column("channel", sa.String(16), nullable=False),
        sa.Column("page_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column(
            "exempt_takeover", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("status", sa.String(12), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("not_before", TZ, nullable=False),
        sa.Column("lease_until", TZ, nullable=True),
        sa.Column("platform_message_id", sa.String(128), nullable=True),
        sa.Column("reason", sa.String(32), nullable=True),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("sent_at", TZ, nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'sending', 'sent', 'unknown', 'failed', "
            "'suppressed')",
            name=op.f("ck_outbound_messages_status"),
        ),
    )
    op.create_index(
        "ix_outbound_messages_sendable", "outbound_messages", ["status", "not_before"]
    )


def downgrade() -> None:
    op.drop_index("ix_outbound_messages_sendable", table_name="outbound_messages")
    op.drop_table("outbound_messages")
    op.drop_index("ix_inbound_messages_conversation", table_name="inbound_messages")
    op.drop_index("ix_inbound_messages_claimable", table_name="inbound_messages")
    op.drop_table("inbound_messages")
