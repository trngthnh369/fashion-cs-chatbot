"""inbound rows keep the platform's timestamp and an echo's app id

Phase 6 slice 3 (the Graph client, plans/261119-k7q2-fashion-cs-chatbot/
phase-06-channels.md), from Meta's docs (docs/library-notes.md):

- ``inbound_messages.platform_at``: the event's ``timestamp``. Failed
  deliveries are retried and can arrive out of order, so a burst is ordered
  by it.
- ``inbound_messages.echo_app_id``: the app that sent an echo; only our own
  app's echo reconciles a reply.

Additive: both are nullable.

Revision ID: 0018
Revises: 0017
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "inbound_messages", sa.Column("platform_at", sa.DateTime(timezone=True))
    )
    op.add_column("inbound_messages", sa.Column("echo_app_id", sa.String(32)))


def downgrade() -> None:
    op.drop_column("inbound_messages", "echo_app_id")
    op.drop_column("inbound_messages", "platform_at")
