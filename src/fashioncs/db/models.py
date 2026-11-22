"""Relational schema (Phase 1). Money is integer VND; instants are timestamptz (UTC).

Catalog, customer and order tables are loaded by ``fashioncs seed``; the
operational tables (drafts, return requests, tickets, conversations, turns, traces)
start empty and are written by the bot from Phase 2 on. Their columns are the
minimum the plan names; later phases extend them through migrations.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    false,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)


Tz = DateTime(timezone=True)


class SeedMeta(Base):
    """Which dataset is loaded: lets ``seed`` be a no-op on an unchanged dataset."""

    __tablename__ = "seed_meta"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)


class Category(Base):
    __tablename__ = "categories"
    category_code: Mapped[str] = mapped_column(String(8), primary_key=True)
    name_vi: Mapped[str] = mapped_column(Text)
    name_en: Mapped[str] = mapped_column(Text)
    size_line: Mapped[str] = mapped_column(String(16))


class Style(Base):
    __tablename__ = "styles"
    style_code: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    category_code: Mapped[str] = mapped_column(ForeignKey("categories.category_code"))
    gender: Mapped[str] = mapped_column(String(8))
    material: Mapped[str] = mapped_column(String(16))
    fit: Mapped[str] = mapped_column(String(16))
    occasion_tags: Mapped[list[str]] = mapped_column(ARRAY(Text))
    description: Mapped[str] = mapped_column(Text)
    care: Mapped[str] = mapped_column(Text)
    care_ref: Mapped[str] = mapped_column(String(16))
    active: Mapped[bool] = mapped_column(Boolean)
    updated_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint("gender IN ('men', 'women', 'unisex')", name="gender"),
        Index(None, "category_code"),
    )


class Variant(Base):
    __tablename__ = "variants"
    sku: Mapped[str] = mapped_column(String(32), primary_key=True)
    style_code: Mapped[str] = mapped_column(ForeignKey("styles.style_code"))
    size: Mapped[str] = mapped_column(String(8))
    color_code: Mapped[str] = mapped_column(String(8))
    color_name: Mapped[str] = mapped_column(Text)
    barcode: Mapped[str] = mapped_column(String(13), unique=True)
    __table_args__ = (
        UniqueConstraint("style_code", "color_code", "size"),
        Index(None, "style_code"),
    )


class Location(Base):
    __tablename__ = "locations"
    location_code: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(16))
    city: Mapped[str] = mapped_column(Text)
    ward: Mapped[str] = mapped_column(Text)
    street: Mapped[str] = mapped_column(Text)
    phone: Mapped[str] = mapped_column(String(16))
    hours: Mapped[str | None] = mapped_column(String(32))
    __table_args__ = (CheckConstraint("kind IN ('store', 'warehouse')", name="kind"),)


class Stock(Base):
    __tablename__ = "stock"
    sku: Mapped[str] = mapped_column(ForeignKey("variants.sku"), primary_key=True)
    location_code: Mapped[str] = mapped_column(
        ForeignKey("locations.location_code"), primary_key=True
    )
    qty: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (CheckConstraint("qty >= 0", name="qty_non_negative"),)


class Price(Base):
    """List price history per SKU; ranges are half-open ``[valid_from, valid_to)``."""

    __tablename__ = "prices"
    price_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    sku: Mapped[str] = mapped_column(ForeignKey("variants.sku"))
    list_price: Mapped[int] = mapped_column(BigInteger)
    valid_from: Mapped[datetime] = mapped_column(Tz)
    valid_to: Mapped[datetime | None] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint("list_price > 0", name="positive"),
        CheckConstraint("valid_to IS NULL OR valid_to > valid_from", name="range"),
        Index(None, "sku"),
    )


class Promotion(Base):
    __tablename__ = "promotions"
    promo_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(Text)
    rule_type: Mapped[str] = mapped_column(String(16))
    value: Mapped[int] = mapped_column(BigInteger)
    scope_kind: Mapped[str] = mapped_column(String(16))
    scope_values: Mapped[list[str]] = mapped_column(ARRAY(Text))
    valid_from: Mapped[datetime] = mapped_column(Tz)
    valid_to: Mapped[datetime | None] = mapped_column(Tz)
    stacking: Mapped[str] = mapped_column(String(16))
    priority: Mapped[int] = mapped_column(SmallInteger)
    min_qty: Mapped[int] = mapped_column(SmallInteger)
    customer_tier: Mapped[str | None] = mapped_column(String(16))
    __table_args__ = (
        CheckConstraint(
            "rule_type IN ('percent', 'fixed', 'bundle', 'tier')", name="rule_type"
        ),
        CheckConstraint("stacking IN ('exclusive', 'stackable')", name="stacking"),
    )


class SizeChart(Base):
    __tablename__ = "size_charts"
    chart_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    gender: Mapped[str] = mapped_column(String(8))
    size_line: Mapped[str] = mapped_column(String(16))
    size: Mapped[str] = mapped_column(String(8))
    chest_cm: Mapped[int | None] = mapped_column(SmallInteger)
    waist_cm: Mapped[int] = mapped_column(SmallInteger)
    hip_cm: Mapped[int] = mapped_column(SmallInteger)
    length_cm: Mapped[int] = mapped_column(SmallInteger)
    __table_args__ = (UniqueConstraint("gender", "size_line", "size"),)


class SizeFitRule(Base):
    __tablename__ = "size_fit_rules"
    rule_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    gender: Mapped[str] = mapped_column(String(8))
    size_line: Mapped[str] = mapped_column(String(16))
    size: Mapped[str] = mapped_column(String(8))
    height_min_cm: Mapped[int] = mapped_column(SmallInteger)
    height_max_cm: Mapped[int] = mapped_column(SmallInteger)
    weight_min_kg: Mapped[int] = mapped_column(SmallInteger)
    weight_max_kg: Mapped[int] = mapped_column(SmallInteger)
    __table_args__ = (UniqueConstraint("gender", "size_line", "size"),)


class ShippingRule(Base):
    __tablename__ = "shipping_rules"
    rule_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    city: Mapped[str] = mapped_column(Text)  # "*" = any other city
    method: Mapped[str] = mapped_column(String(16))
    fee_vnd: Mapped[int] = mapped_column(BigInteger)
    lead_min_days: Mapped[int] = mapped_column(SmallInteger)
    lead_max_days: Mapped[int] = mapped_column(SmallInteger)
    __table_args__ = (
        UniqueConstraint("city", "method"),
        CheckConstraint(
            "method IN ('standard', 'express', 'store_pickup')", name="method"
        ),
        CheckConstraint("lead_min_days <= lead_max_days", name="lead"),
    )


class Customer(Base):
    __tablename__ = "customers"
    customer_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    display_name: Mapped[str] = mapped_column(Text)
    gender: Mapped[str] = mapped_column(String(8))
    phone: Mapped[str] = mapped_column(String(16), unique=True)
    masked_phone: Mapped[str] = mapped_column(String(16))
    messenger_psid: Mapped[str | None] = mapped_column(String(32), unique=True)
    street: Mapped[str] = mapped_column(Text)
    ward: Mapped[str] = mapped_column(Text)
    city: Mapped[str] = mapped_column(Text)
    consent_marketing: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(Tz)
    tier: Mapped[str] = mapped_column(String(16))
    vip: Mapped[bool] = mapped_column(Boolean)
    lifetime_value_vnd: Mapped[int] = mapped_column(BigInteger)
    order_count: Mapped[int] = mapped_column(Integer)
    last_order_at: Mapped[datetime | None] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint("tier IN ('member', 'silver', 'gold')", name="tier"),
    )


class Order(Base):
    __tablename__ = "orders"
    order_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.customer_id"))
    channel: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(24))
    placed_at: Mapped[datetime] = mapped_column(Tz)
    delivered_at: Mapped[datetime | None] = mapped_column(Tz)
    returned_at: Mapped[datetime | None] = mapped_column(Tz)
    shipping_method: Mapped[str] = mapped_column(String(16))
    fulfilment_location: Mapped[str] = mapped_column(
        ForeignKey("locations.location_code")
    )
    recipient_name: Mapped[str] = mapped_column(Text)
    recipient_phone: Mapped[str] = mapped_column(String(16))
    ship_street: Mapped[str] = mapped_column(Text)
    ship_ward: Mapped[str] = mapped_column(Text)
    ship_city: Mapped[str] = mapped_column(Text)
    customer_tier_at_order: Mapped[str] = mapped_column(String(16))
    subtotal_vnd: Mapped[int] = mapped_column(BigInteger)
    discount_vnd: Mapped[int] = mapped_column(BigInteger)
    shipping_fee_vnd: Mapped[int] = mapped_column(BigInteger)
    shipping_rule_id: Mapped[str] = mapped_column(ForeignKey("shipping_rules.rule_id"))
    free_shipping_applied: Mapped[bool] = mapped_column(Boolean)
    total_vnd: Mapped[int] = mapped_column(BigInteger)
    carrier: Mapped[str | None] = mapped_column(Text)
    tracking_code: Mapped[str | None] = mapped_column(String(32))
    eta: Mapped[date | None] = mapped_column(Date)
    note: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (
        CheckConstraint("total_vnd = subtotal_vnd + shipping_fee_vnd", name="total"),
        Index(None, "customer_id"),
    )


class OrderLine(Base):
    __tablename__ = "order_lines"
    order_id: Mapped[str] = mapped_column(
        ForeignKey("orders.order_id"), primary_key=True
    )
    line_no: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    sku: Mapped[str] = mapped_column(ForeignKey("variants.sku"))
    qty: Mapped[int] = mapped_column(SmallInteger)
    list_price: Mapped[int] = mapped_column(BigInteger)
    unit_price: Mapped[int] = mapped_column(BigInteger)
    promo_ids: Mapped[list[str]] = mapped_column(ARRAY(Text))
    sale_item: Mapped[bool] = mapped_column(Boolean)
    # Backs the exchange-limit decision (EXC-1.4, fact ``previous_exchanges``).
    exchange_count: Mapped[int] = mapped_column(SmallInteger)
    __table_args__ = (
        CheckConstraint("qty > 0", name="qty_positive"),
        CheckConstraint("unit_price >= 0 AND unit_price <= list_price", name="price"),
        CheckConstraint("exchange_count >= 0", name="exchange_count"),
    )


class OrderEvent(Base):
    __tablename__ = "order_events"
    event_id: Mapped[str] = mapped_column(String(24), primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.order_id"))
    event: Mapped[str] = mapped_column(String(24))
    at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (Index(None, "order_id"),)


# --- Operational tables (written by the bot from Phase 2 on) -----------------------


class Conversation(Base):
    __tablename__ = "conversations"
    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    channel: Mapped[str] = mapped_column(String(16))
    page_id: Mapped[str] = mapped_column(String(64))
    channel_user_id: Mapped[str] = mapped_column(String(64))
    customer_id: Mapped[str | None] = mapped_column(ForeignKey("customers.customer_id"))
    state: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    # Set by handoff_to_staff or by staff taking the chat; the bot stays silent
    # while it is true and only an explicit release clears it (Phase 5).
    takeover: Mapped[bool] = mapped_column(Boolean, server_default=false())
    takeover_at: Mapped[datetime | None] = mapped_column(Tz)
    takeover_source: Mapped[str | None] = mapped_column(String(16))
    # The inbound high-water mark when the takeover started: customer turns from
    # this seq on wait for staff (the stale-takeover sweep).
    takeover_seq: Mapped[int | None] = mapped_column(Integer)
    takeover_by: Mapped[str | None] = mapped_column(String(64))
    released_at: Mapped[datetime | None] = mapped_column(Tz)
    released_by: Mapped[str | None] = mapped_column(String(64))
    # Bumped by the engine whenever the DraftOrder changes; write tools compare it
    # at their commit point (Phase 6 supersede rule).
    draft_version: Mapped[int] = mapped_column(Integer, server_default="0")
    # Compare-and-set counter of the engine's state writes (engine/state.py).
    state_version: Mapped[int] = mapped_column(Integer, server_default="0")
    created_at: Mapped[datetime] = mapped_column(Tz)
    updated_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        UniqueConstraint("channel", "page_id", "channel_user_id"),
        CheckConstraint(
            "takeover_source IS NULL OR "
            "takeover_source IN ('handoff', 'staff', 'guard')",
            name="takeover_source",
        ),
    )


class Turn(Base):
    __tablename__ = "turns"
    turn_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id")
    )
    seq: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    # Null once the retention job scrubbed it (``text_purged_at`` says when).
    text: Mapped[str | None] = mapped_column(Text)
    # The channel's message id for a customer turn: a redelivery inserts nothing.
    inbound_id: Mapped[str | None] = mapped_column(String(128))
    # The message's length before the ingress cut; null when nothing was cut.
    original_length: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(Tz)
    text_purged_at: Mapped[datetime | None] = mapped_column(Tz)
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq"),
        UniqueConstraint("conversation_id", "inbound_id"),
        CheckConstraint(
            "(text IS NULL) = (text_purged_at IS NOT NULL)", name="text_purged"
        ),
        Index(
            "ix_turns_unpurged_created_at",
            "created_at",
            postgresql_where=sql_text("text_purged_at IS NULL"),
        ),
    )


class TurnTrace(Base):
    __tablename__ = "turn_traces"
    turn_id: Mapped[str] = mapped_column(ForeignKey("turns.turn_id"), primary_key=True)
    trace: Mapped[dict[str, Any]] = mapped_column(JSONB)
    cost_usd: Mapped[str] = mapped_column(String(32))  # Decimal as text, exact
    created_at: Mapped[datetime] = mapped_column(Tz)


class DraftOrder(Base):
    __tablename__ = "draft_orders"
    draft_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id")
    )
    idempotency_key: Mapped[str] = mapped_column(String(64), unique=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(24))
    created_at: Mapped[datetime] = mapped_column(Tz)


class ReturnRequest(Base):
    __tablename__ = "return_requests"
    request_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id")
    )
    idempotency_key: Mapped[str] = mapped_column(String(64), unique=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.order_id"))
    items: Mapped[list[Any]] = mapped_column(JSONB)
    reason: Mapped[str] = mapped_column(Text)
    eligible: Mapped[bool] = mapped_column(Boolean)
    snapshot_id: Mapped[str] = mapped_column(String(64))
    clause_id: Mapped[str | None] = mapped_column(String(16))
    reason_code: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (Index(None, "order_id"),)


class HandoffTicket(Base):
    __tablename__ = "handoff_tickets"
    ticket_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id")
    )
    idempotency_key: Mapped[str] = mapped_column(String(64), unique=True)
    reason: Mapped[str] = mapped_column(String(32))
    priority: Mapped[str] = mapped_column(String(8))
    summary: Mapped[str] = mapped_column(Text)
    draft_id: Mapped[str | None] = mapped_column(ForeignKey("draft_orders.draft_id"))
    transcript_ref: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16))  # open, or closed by staff
    created_at: Mapped[datetime] = mapped_column(Tz)
    closed_at: Mapped[datetime | None] = mapped_column(Tz)
    closed_by: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        CheckConstraint("priority IN ('low', 'normal', 'high')", name="priority"),
        CheckConstraint("status IN ('open', 'closed')", name="status"),
    )


class OrderLookupAttempt(Base):
    """One ``phone_last4`` check on an order the caller does not own.

    Attempts and failures are limited per caller (the requester), never per order,
    so a stranger's guesses cannot lock the owner out. Failures per order only
    raise a staff alert. ``order_id`` has no foreign key on purpose: guesses at ids
    that do not exist count too, so existence is never revealed.
    """

    __tablename__ = "order_lookup_attempts"
    attempt_id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    order_id: Mapped[str] = mapped_column(String(16))
    caller_key: Mapped[str] = mapped_column(String(64))
    # The fanpage the check came through; failures are budgeted per page too, so
    # guesses spread over many requesters and orders still meet a limit.
    page_id: Mapped[str | None] = mapped_column(String(64))
    outcome: Mapped[str] = mapped_column(String(8))
    at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint("outcome IN ('ok', 'wrong')", name="outcome"),
        Index(None, "order_id", "at"),
        Index(None, "caller_key", "at"),
        Index(None, "page_id", "at"),
    )


class StaffAlert(Base):
    """A signal for staff, raised by a tool (delivered to staff in Phase 6).

    ``subject`` is the caller key, the order id, the ticket id or the
    conversation id the alert is about (for ``alerts_capped``, the budget class);
    ``failures`` is the count that crossed the threshold (0 for a handoff), the
    message seq for a guard or stale alert, or the held-back attempts of a cap
    marker. ``page_id`` is the page whose alert budgets it counts against. No
    phone digits and no customer text are stored. Staff acknowledge an alert
    (``status`` ``acked``).
    ``conversation_id`` has no foreign key on purpose: the alert is written in the
    lookup's transaction, and nothing may make that transaction (and so the
    failure count) roll back.
    """

    __tablename__ = "staff_alerts"
    alert_id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    kind: Mapped[str] = mapped_column(String(32))
    subject: Mapped[str] = mapped_column(String(64))
    conversation_id: Mapped[str] = mapped_column(String(64))
    failures: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(Tz)
    priority: Mapped[str] = mapped_column(String(8), server_default="normal")
    ticket_id: Mapped[str | None] = mapped_column(String(32))
    acked_at: Mapped[datetime | None] = mapped_column(Tz)
    acked_by: Mapped[str | None] = mapped_column(String(64))
    # The page the alert came through: alerts are capped per page and window.
    page_id: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        CheckConstraint(
            "kind IN ('requester_verification_failures', "
            "'order_verification_failures', 'page_verification_failures', "
            "'handoff_opened', 'handoff_failed', 'abuse_flagged', 'rate_limited', "
            "'takeover_stale', 'takeover_escalated', 'alerts_capped', "
            "'llm_unavailable', 'budget_exhausted', 'write_held', "
            "'cost_cap_returned', 'replay_expired', 'inbound_failed', "
            "'reply_unconfirmed', 'echo_unattributed')",
            name="kind",
        ),
        CheckConstraint("priority IN ('low', 'normal', 'high')", name="priority"),
        CheckConstraint("status IN ('open', 'acked')", name="status"),
        Index(None, "kind", "subject", "created_at"),
        Index(None, "page_id", "created_at"),
    )


class BudgetWindow(Base):
    """Reserved and spent USD, and turns, of one budget scope in one fixed window.

    ``scope`` is ``conversation:<id>``, ``page:<id>`` or ``global``. A
    reservation is a conditional update (``spent + reserved + x <= cap``).
    """

    __tablename__ = "budget_windows"
    scope: Mapped[str] = mapped_column(String(80), primary_key=True)
    window_start: Mapped[datetime] = mapped_column(Tz, primary_key=True)
    reserved_usd: Mapped[Decimal] = mapped_column(Numeric(14, 8), server_default="0")
    spent_usd: Mapped[Decimal] = mapped_column(Numeric(14, 8), server_default="0")
    turns: Mapped[int] = mapped_column(Integer, server_default="0")
    __table_args__ = (
        CheckConstraint(
            "reserved_usd >= 0 AND spent_usd >= 0 AND turns >= 0",
            name="non_negative",
        ),
    )


class BudgetTurn(Base):
    """A message that reached the model: its turn was consumed exactly once."""

    __tablename__ = "budget_turns"
    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    inbound_seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(Tz)


class InboundMessage(Base):
    """A platform message, stored before the webhook answers: the durable queue.

    Unique on the platform's message id, so a redelivery stores nothing. A
    worker claims a row (``claim_token``, ``lease_until``); a lease that ran out
    makes it claimable again. ``text`` lives here only until the row is done.
    """

    __tablename__ = "inbound_messages"
    queue_id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    message_id: Mapped[str] = mapped_column(String(128), unique=True)
    channel: Mapped[str] = mapped_column(String(16))
    page_id: Mapped[str] = mapped_column(String(64))
    user_id: Mapped[str] = mapped_column(String(64))  # the customer (PSID)
    conversation_id: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(8))  # message or echo
    text: Mapped[str | None] = mapped_column(Text)
    image_present: Mapped[bool] = mapped_column(Boolean, server_default=false())
    echo_metadata: Mapped[str | None] = mapped_column(String(128))
    echo_app_id: Mapped[str | None] = mapped_column(String(32))  # who sent an echo
    platform_at: Mapped[datetime | None] = mapped_column(Tz)  # the event's timestamp
    status: Mapped[str] = mapped_column(String(12))
    # Claims since the row's last outcome: a crash, an error or a conflict
    # adds one, an outcome (a deferral for a replay) starts it again.
    attempts: Mapped[int] = mapped_column(Integer, server_default="0")
    replays: Mapped[int] = mapped_column(Integer, server_default="0")
    not_before: Mapped[datetime] = mapped_column(Tz)
    lease_until: Mapped[datetime | None] = mapped_column(Tz)
    claim_token: Mapped[str | None] = mapped_column(String(32))
    reason: Mapped[str | None] = mapped_column(String(32))
    received_at: Mapped[datetime] = mapped_column(Tz)
    done_at: Mapped[datetime | None] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'processing', 'deferred', 'done', 'expired', "
            "'failed')",
            name="status",
        ),
        CheckConstraint("kind IN ('message', 'echo')", name="kind"),
        Index("ix_inbound_messages_claimable", "status", "not_before"),
        Index("ix_inbound_messages_conversation", "conversation_id", "queue_id"),
    )


class OutboundMessage(Base):
    """A reply to send, written in the same transaction as the reply turn.

    ``pending`` rows are sent after the send-time checks; ``unknown`` (the
    request may have left) is never sent again; ``text`` is nulled once the row
    is terminal.
    """

    __tablename__ = "outbound_messages"
    outbound_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(64))
    seq: Mapped[int] = mapped_column(Integer, server_default="0")  # the reply turn
    channel: Mapped[str] = mapped_column(String(16))
    page_id: Mapped[str] = mapped_column(String(64))
    user_id: Mapped[str] = mapped_column(String(64))
    text: Mapped[str | None] = mapped_column(Text)
    # The turn's own handoff acknowledgement: sent despite the takeover it made.
    exempt_takeover: Mapped[bool] = mapped_column(Boolean, server_default=false())
    status: Mapped[str] = mapped_column(String(12))
    attempts: Mapped[int] = mapped_column(Integer, server_default="0")
    not_before: Mapped[datetime] = mapped_column(Tz)
    lease_until: Mapped[datetime | None] = mapped_column(Tz)
    platform_message_id: Mapped[str | None] = mapped_column(String(128))
    reason: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(Tz)
    sent_at: Mapped[datetime | None] = mapped_column(Tz)
    # When the result became unknown, and when staff were told no echo came.
    unknown_at: Mapped[datetime | None] = mapped_column(Tz)
    unconfirmed_alerted_at: Mapped[datetime | None] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'sending', 'sent', 'unknown', 'failed', "
            "'suppressed')",
            name="status",
        ),
        Index("ix_outbound_messages_sendable", "status", "not_before"),
        Index("ix_outbound_messages_conversation", "conversation_id", "seq"),
        Index(
            "ix_outbound_messages_unconfirmed",
            "unknown_at",
            postgresql_where=sql_text(
                "status = 'unknown' AND unconfirmed_alerted_at IS NULL"
            ),
        ),
    )


class BotSwitch(Base):
    """The kill switch: ``global`` or ``page:<id>``; disabled means the bot is silent.

    Read on every turn and again right before a reply is recorded, so flipping
    it needs no restart and reaches every worker.
    """

    __tablename__ = "bot_switches"
    scope: Mapped[str] = mapped_column(String(80), primary_key=True)
    disabled: Mapped[bool] = mapped_column(Boolean)
    changed_by: Mapped[str] = mapped_column(String(64))
    changed_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint("scope = 'global' OR scope LIKE 'page:%'", name="scope"),
    )


class GuardEvent(Base):
    """One pre-guard firing; unique per message so a redelivery counts once.

    Ids and codes only: never the message text or what matched in it.
    """

    __tablename__ = "guard_events"
    event_id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    conversation_id: Mapped[str] = mapped_column(String(64))
    page_id: Mapped[str] = mapped_column(String(64))
    inbound_seq: Mapped[int] = mapped_column(Integer)
    guard: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(16))
    at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint(
            "guard IN ('kill_switch', 'window', 'abuse', 'rate_limit', 'vip', "
            "'injection')",
            name="guard",
        ),
        CheckConstraint(
            "action IN ('silence', 'template', 'handoff', 'flag', 'log')",
            name="action",
        ),
        UniqueConstraint("conversation_id", "inbound_seq", "guard"),
        Index(None, "conversation_id", "guard", "at"),
    )


# --- Knowledge index (Phase 3) --------------------------------------------------


class EmbeddingGeneration(Base):
    """One embedding model setup; its vector table is created by its own migration.

    The fingerprint (model, revision, prefixes, pooling, dtype, normalizer) must
    match the encoder, the index and the committed embedding cache.
    """

    __tablename__ = "embedding_generations"
    generation_id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    fingerprint_hash: Mapped[str] = mapped_column(String(16), unique=True)
    fingerprint: Mapped[dict[str, Any]] = mapped_column(JSONB)
    dim: Mapped[int] = mapped_column(SmallInteger)
    vector_table: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(Tz)


class KbChunk(Base):
    """A chunk of the knowledge or a product doc, keyed by its content.

    The same content in two builds is one row; builds reference rows through
    ``index_build_members``, so a re-index with no change writes nothing and an old
    build stays readable until the pointer moves. ``tsv`` is generated from
    ``lexical_text``, which only ``fashioncs.knowledge.normalize`` produces.
    """

    __tablename__ = "kb_chunks"
    content_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    chunk_id: Mapped[str] = mapped_column(String(48))
    clause_id: Mapped[str] = mapped_column(String(32))
    doc_id: Mapped[str] = mapped_column(String(32))
    revision: Mapped[int | None] = mapped_column(SmallInteger)
    doc_type: Mapped[str] = mapped_column(String(16))
    effective_from: Mapped[date | None] = mapped_column(Date)
    effective_to: Mapped[date | None] = mapped_column(Date)
    lang: Mapped[str] = mapped_column(String(8))
    section_path: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    title_folded: Mapped[str] = mapped_column(Text)
    text_folded: Mapped[str] = mapped_column(Text)
    lexical_text: Mapped[str] = mapped_column(Text)
    text_hash: Mapped[str] = mapped_column(String(64))  # key of the vectors
    # Vector of the unaccented text, compared with unaccented queries.
    unaccented_hash: Mapped[str] = mapped_column(String(64))
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR, Computed("to_tsvector('simple', lexical_text)", persisted=True)
    )
    depends_on: Mapped[list[str]] = mapped_column(ARRAY(String(32)))
    part: Mapped[int] = mapped_column(SmallInteger)
    token_count: Mapped[int] = mapped_column(Integer)
    pipeline_version: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint(
            "doc_type IN ('policy', 'faq', 'size_guide', 'care_guide', 'product')",
            name="doc_type",
        ),
        Index(None, "tsv", postgresql_using="gin"),
        Index(
            "ix_kb_chunks_title_folded_trgm",
            "title_folded",
            postgresql_using="gin",
            postgresql_ops={"title_folded": "gin_trgm_ops"},
        ),
        Index(None, "doc_type", "clause_id"),
        Index(None, "text_hash"),
        Index(None, "unaccented_hash"),
    )


class IndexBuild(Base):
    """A complete index over one source hash, pipeline version and generation."""

    __tablename__ = "index_builds"
    build_id: Mapped[str] = mapped_column(String(24), primary_key=True)
    # Separate hashes: a stale knowledge index fails policy answers closed, a
    # stale catalog only warns (product search keeps working).
    source_hash: Mapped[str] = mapped_column(String(64))
    catalog_hash: Mapped[str] = mapped_column(String(64))
    pipeline_version: Mapped[str] = mapped_column(String(16))
    generation_id: Mapped[int] = mapped_column(
        ForeignKey("embedding_generations.generation_id")
    )
    chunk_count: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(12))
    eval_report: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(Tz)
    published_at: Mapped[datetime | None] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint(
            "status IN ('building', 'published', 'retired')", name="status"
        ),
    )


class IndexBuildMember(Base):
    __tablename__ = "index_build_members"
    build_id: Mapped[str] = mapped_column(
        ForeignKey("index_builds.build_id", ondelete="CASCADE"), primary_key=True
    )
    content_hash: Mapped[str] = mapped_column(
        ForeignKey("kb_chunks.content_hash"), primary_key=True
    )


class IndexPointer(Base):
    """The one published build readers use; moved atomically by the indexer."""

    __tablename__ = "index_pointer"
    pointer_id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    build_id: Mapped[str] = mapped_column(ForeignKey("index_builds.build_id"))
    generation_id: Mapped[int] = mapped_column(
        ForeignKey("embedding_generations.generation_id")
    )
    switched_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (CheckConstraint("pointer_id = 1", name="singleton"),)


class KbVectorG1(Base):
    """Generation 1 vectors (bge-m3 int8); created by migration 0005, never altered.

    Keyed by ``kb_chunks.text_hash``: chunks with the same text share a vector.
    """

    __tablename__ = "kb_vectors_g1"
    text_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    embedding: Mapped[Any] = mapped_column(Vector(1024))


class KbVectorG2(Base):
    """Generation 2 vectors (bge-m3 int8, one text per call); migration 0007.

    Keyed by ``kb_chunks.text_hash`` like generation 1.
    """

    __tablename__ = "kb_vectors_g2"
    text_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    embedding: Mapped[Any] = mapped_column(Vector(1024))


SEEDED_TABLES: tuple[str, ...] = (
    "categories",
    "styles",
    "variants",
    "locations",
    "stock",
    "prices",
    "promotions",
    "size_charts",
    "size_fit_rules",
    "shipping_rules",
    "customers",
    "orders",
    "order_lines",
    "order_events",
)
OPERATIONAL_TABLES: tuple[str, ...] = (
    "conversations",
    "turns",
    "turn_traces",
    "draft_orders",
    "return_requests",
    "handoff_tickets",
    "order_lookup_attempts",
    "staff_alerts",
    "guard_events",
    # Keyed by conversation and seq, which restart after a forced reseed: kept, an
    # old row would let a new message's turn go uncounted.
    "budget_turns",
    "inbound_messages",
    "outbound_messages",
)
# Operator controls and the cost ledger: never written by a dataset load, not even
# with ``force``, so a reseed can never switch a silenced bot back on or reset a
# spent budget.
CONTROL_TABLES: tuple[str, ...] = ("bot_switches", "budget_windows")
# The retrieval index: derived from knowledge and catalog, published by
# ``fashioncs index`` and never touched by a dataset load (a reload makes the
# catalog hash differ, so the product port reports the index stale instead).
# ``embedding_generations`` rows come from migrations.
INDEX_TABLES: tuple[str, ...] = (
    "index_pointer",
    "index_build_members",
    "index_builds",
    "kb_chunks",
    "kb_vectors_g1",
    "kb_vectors_g2",
    "embedding_generations",
)
