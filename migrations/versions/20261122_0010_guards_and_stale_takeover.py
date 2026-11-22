"""pre-guards, the per-page alert cap and the stale-takeover alert

Phase 5 slice 2 (plans/261119-k7q2-fashion-cs-chatbot/
phase-05-guardrails-exceptions.md):

- ``bot_switches``: the kill switch, global or per page, read on every turn.
- ``guard_events``: one row per guard firing, unique per inbound message, so a
  redelivery counts once (abuse strikes, rate-limit notices).
- ``conversations.takeover_seq``: the inbound high-water mark when a takeover
  started, the floor of the stale-takeover check; ``takeover_source`` gains
  ``guard`` (abuse silences the bot through the takeover flag).
- ``staff_alerts.page_id``: the page an alert came through, for the per-page cap;
  new kinds for the guards, the stale sweep and the cap marker.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALERT_KINDS = (
    "'requester_verification_failures', 'order_verification_failures', "
    "'page_verification_failures', 'handoff_opened', 'handoff_failed'"
)
NEW_ALERT_KINDS = (
    "'abuse_flagged', 'rate_limited', 'takeover_stale', 'takeover_escalated', "
    "'alerts_capped'"
)
SOURCES = "'handoff', 'staff'"
GUARDS = "'kill_switch', 'window', 'abuse', 'rate_limit', 'vip', 'injection'"
ACTIONS = "'silence', 'template', 'handoff', 'flag', 'log'"


def _alert_kinds(kinds: str) -> None:
    op.drop_constraint(op.f("ck_staff_alerts_kind"), "staff_alerts", type_="check")
    op.create_check_constraint(
        op.f("ck_staff_alerts_kind"), "staff_alerts", f"kind IN ({kinds})"
    )


def _sources(sources: str) -> None:
    op.drop_constraint(
        op.f("ck_conversations_takeover_source"), "conversations", type_="check"
    )
    op.create_check_constraint(
        op.f("ck_conversations_takeover_source"),
        "conversations",
        f"takeover_source IS NULL OR takeover_source IN ({sources})",
    )


def upgrade() -> None:
    op.create_table(
        "bot_switches",
        sa.Column("scope", sa.String(80), primary_key=True),
        sa.Column("disabled", sa.Boolean(), nullable=False),
        sa.Column("changed_by", sa.String(64), nullable=False),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "scope = 'global' OR scope LIKE 'page:%'",
            name=op.f("ck_bot_switches_scope"),
        ),
    )
    op.create_table(
        "guard_events",
        sa.Column(
            "event_id",
            sa.BigInteger(),
            sa.Identity(always=True),
            primary_key=True,
        ),
        sa.Column("conversation_id", sa.String(64), nullable=False),
        sa.Column("page_id", sa.String(64), nullable=False),
        sa.Column("inbound_seq", sa.Integer(), nullable=False),
        sa.Column("guard", sa.String(16), nullable=False),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(f"guard IN ({GUARDS})", name=op.f("ck_guard_events_guard")),
        sa.CheckConstraint(
            f"action IN ({ACTIONS})", name=op.f("ck_guard_events_action")
        ),
        sa.UniqueConstraint(
            "conversation_id",
            "inbound_seq",
            "guard",
            name=op.f("uq_guard_events_conversation_id_inbound_seq_guard"),
        ),
    )
    op.create_index(
        op.f("ix_guard_events_conversation_id_guard_at"),
        "guard_events",
        ["conversation_id", "guard", "at"],
    )
    op.add_column(
        "conversations", sa.Column("takeover_seq", sa.Integer(), nullable=True)
    )
    # A takeover already in force started at the latest customer message at best.
    op.execute(
        "UPDATE conversations c SET takeover_seq = COALESCE(("
        "SELECT max(t.seq) FROM turns t WHERE t.conversation_id = c.conversation_id"
        " AND t.role = 'customer'), 0) WHERE c.takeover"
    )
    _sources(f"{SOURCES}, 'guard'")
    op.add_column("staff_alerts", sa.Column("page_id", sa.String(64), nullable=True))
    op.execute(
        "UPDATE staff_alerts a SET page_id = c.page_id FROM conversations c "
        "WHERE c.conversation_id = a.conversation_id"
    )
    op.create_index(
        op.f("ix_staff_alerts_page_id_created_at"),
        "staff_alerts",
        ["page_id", "created_at"],
    )
    _alert_kinds(f"{ALERT_KINDS}, {NEW_ALERT_KINDS}")


def downgrade() -> None:
    op.execute(
        "DELETE FROM staff_alerts WHERE kind IN ('abuse_flagged', 'rate_limited', "
        "'takeover_stale', 'takeover_escalated', 'alerts_capped')"
    )
    _alert_kinds(ALERT_KINDS)
    op.drop_index(op.f("ix_staff_alerts_page_id_created_at"), "staff_alerts")
    op.drop_column("staff_alerts", "page_id")
    # A guard takeover stays a takeover; the older schema calls it a handoff.
    op.execute(
        "UPDATE conversations SET takeover_source = 'handoff' "
        "WHERE takeover_source = 'guard'"
    )
    _sources(SOURCES)
    op.drop_column("conversations", "takeover_seq")
    op.drop_index(op.f("ix_guard_events_conversation_id_guard_at"), "guard_events")
    op.drop_table("guard_events")
    op.drop_table("bot_switches")
