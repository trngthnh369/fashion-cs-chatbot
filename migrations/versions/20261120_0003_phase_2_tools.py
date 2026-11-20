"""phase 2 tool layer: takeover, commit-point version, idempotency, lookups, alerts

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column("takeover", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.add_column(
        "conversations",
        sa.Column("takeover_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "conversations",
        sa.Column("draft_version", sa.Integer(), server_default="0", nullable=False),
    )

    # The bot has never written these tables yet, so NOT NULL needs no backfill.
    op.add_column(
        "return_requests",
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
    )
    op.add_column(
        "return_requests",
        sa.Column("idempotency_key", sa.String(length=64), nullable=False),
    )
    op.create_foreign_key(
        op.f("fk_return_requests_conversation_id_conversations"),
        "return_requests",
        "conversations",
        ["conversation_id"],
        ["conversation_id"],
    )
    op.create_index(
        op.f("ix_return_requests_order_id"), "return_requests", ["order_id"]
    )
    op.create_unique_constraint(
        op.f("uq_return_requests_idempotency_key"),
        "return_requests",
        ["idempotency_key"],
    )

    op.add_column(
        "handoff_tickets",
        sa.Column("idempotency_key", sa.String(length=64), nullable=False),
    )
    op.add_column(
        "handoff_tickets", sa.Column("priority", sa.String(length=8), nullable=False)
    )
    op.add_column(
        "handoff_tickets", sa.Column("draft_id", sa.String(length=32), nullable=True)
    )
    op.add_column(
        "handoff_tickets",
        sa.Column("transcript_ref", sa.String(length=128), nullable=False),
    )
    op.create_foreign_key(
        op.f("fk_handoff_tickets_draft_id_draft_orders"),
        "handoff_tickets",
        "draft_orders",
        ["draft_id"],
        ["draft_id"],
    )
    op.create_unique_constraint(
        op.f("uq_handoff_tickets_idempotency_key"),
        "handoff_tickets",
        ["idempotency_key"],
    )
    op.create_check_constraint(
        op.f("ck_handoff_tickets_priority"),
        "handoff_tickets",
        "priority IN ('low', 'normal', 'high')",
    )

    op.create_table(
        "order_lookup_attempts",
        sa.Column(
            "attempt_id",
            sa.BigInteger(),
            sa.Identity(always=True),
            nullable=False,
        ),
        sa.Column("order_id", sa.String(length=16), nullable=False),
        sa.Column("caller_key", sa.String(length=64), nullable=False),
        sa.Column("outcome", sa.String(length=8), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "outcome IN ('ok', 'wrong')",
            name=op.f("ck_order_lookup_attempts_outcome"),
        ),
        sa.PrimaryKeyConstraint("attempt_id", name=op.f("pk_order_lookup_attempts")),
    )
    op.create_index(
        op.f("ix_order_lookup_attempts_order_id_at"),
        "order_lookup_attempts",
        ["order_id", "at"],
    )
    op.create_index(
        op.f("ix_order_lookup_attempts_caller_key_at"),
        "order_lookup_attempts",
        ["caller_key", "at"],
    )

    op.create_table(
        "staff_alerts",
        sa.Column(
            "alert_id",
            sa.BigInteger(),
            sa.Identity(always=True),
            nullable=False,
        ),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("subject", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("failures", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "kind IN ('requester_verification_failures', "
            "'order_verification_failures')",
            name=op.f("ck_staff_alerts_kind"),
        ),
        sa.PrimaryKeyConstraint("alert_id", name=op.f("pk_staff_alerts")),
    )
    op.create_index(
        op.f("ix_staff_alerts_kind_subject_created_at"),
        "staff_alerts",
        ["kind", "subject", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_staff_alerts_kind_subject_created_at"), table_name="staff_alerts"
    )
    op.drop_table("staff_alerts")
    op.drop_index(
        op.f("ix_order_lookup_attempts_caller_key_at"),
        table_name="order_lookup_attempts",
    )
    op.drop_index(
        op.f("ix_order_lookup_attempts_order_id_at"),
        table_name="order_lookup_attempts",
    )
    op.drop_table("order_lookup_attempts")
    op.drop_constraint(
        op.f("ck_handoff_tickets_priority"), "handoff_tickets", type_="check"
    )
    op.drop_constraint(
        op.f("uq_handoff_tickets_idempotency_key"), "handoff_tickets", type_="unique"
    )
    op.drop_constraint(
        op.f("fk_handoff_tickets_draft_id_draft_orders"),
        "handoff_tickets",
        type_="foreignkey",
    )
    for column in ("transcript_ref", "draft_id", "priority", "idempotency_key"):
        op.drop_column("handoff_tickets", column)
    op.drop_constraint(
        op.f("uq_return_requests_idempotency_key"), "return_requests", type_="unique"
    )
    op.drop_index(op.f("ix_return_requests_order_id"), table_name="return_requests")
    op.drop_constraint(
        op.f("fk_return_requests_conversation_id_conversations"),
        "return_requests",
        type_="foreignkey",
    )
    for column in ("idempotency_key", "conversation_id"):
        op.drop_column("return_requests", column)
    for column in ("draft_version", "takeover_at", "takeover"):
        op.drop_column("conversations", column)
