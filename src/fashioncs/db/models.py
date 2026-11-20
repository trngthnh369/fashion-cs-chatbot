"""Relational schema (Phase 1). Money is integer VND; instants are timestamptz (UTC).

Catalog, customer and order tables are loaded by ``fashioncs seed``; the
operational tables (drafts, return requests, tickets, conversations, turns, traces)
start empty and are written by the bot from Phase 2 on. Their columns are the
minimum the plan names; later phases extend them through migrations.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    false,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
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
    # Set by handoff_to_staff; the bot stays silent while it is true (Phase 5/6).
    takeover: Mapped[bool] = mapped_column(Boolean, server_default=false())
    takeover_at: Mapped[datetime | None] = mapped_column(Tz)
    # Bumped by the engine whenever the DraftOrder changes; write tools compare it
    # at their commit point (Phase 6 supersede rule).
    draft_version: Mapped[int] = mapped_column(Integer, server_default="0")
    created_at: Mapped[datetime] = mapped_column(Tz)
    updated_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (UniqueConstraint("channel", "page_id", "channel_user_id"),)


class Turn(Base):
    __tablename__ = "turns"
    turn_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.conversation_id")
    )
    seq: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (UniqueConstraint("conversation_id", "seq"),)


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
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint("priority IN ('low', 'normal', 'high')", name="priority"),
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
    outcome: Mapped[str] = mapped_column(String(8))
    at: Mapped[datetime] = mapped_column(Tz)
    __table_args__ = (
        CheckConstraint("outcome IN ('ok', 'wrong')", name="outcome"),
        Index(None, "order_id", "at"),
        Index(None, "caller_key", "at"),
    )


class StaffAlert(Base):
    """A signal for staff, raised by a tool (delivered to staff in Phase 6).

    ``subject`` is the caller key or the order id the alert is about; ``failures``
    is the count that crossed the threshold. No phone digits are stored.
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
    __table_args__ = (
        CheckConstraint(
            "kind IN ('requester_verification_failures', "
            "'order_verification_failures')",
            name="kind",
        ),
        Index(None, "kind", "subject", "created_at"),
    )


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
)
