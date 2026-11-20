"""phase 1 schema

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-19
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "categories",
        sa.Column("category_code", sa.String(length=8), nullable=False),
        sa.Column("name_vi", sa.Text(), nullable=False),
        sa.Column("name_en", sa.Text(), nullable=False),
        sa.Column("size_line", sa.String(length=16), nullable=False),
        sa.PrimaryKeyConstraint("category_code", name=op.f("pk_categories")),
    )
    op.create_table(
        "customers",
        sa.Column("customer_id", sa.String(length=16), nullable=False),
        sa.Column("display_name", sa.Text(), nullable=False),
        sa.Column("gender", sa.String(length=8), nullable=False),
        sa.Column("phone", sa.String(length=16), nullable=False),
        sa.Column("masked_phone", sa.String(length=16), nullable=False),
        sa.Column("messenger_psid", sa.String(length=32), nullable=True),
        sa.Column("street", sa.Text(), nullable=False),
        sa.Column("ward", sa.Text(), nullable=False),
        sa.Column("city", sa.Text(), nullable=False),
        sa.Column("consent_marketing", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("tier", sa.String(length=16), nullable=False),
        sa.Column("vip", sa.Boolean(), nullable=False),
        sa.Column("lifetime_value_vnd", sa.BigInteger(), nullable=False),
        sa.Column("order_count", sa.Integer(), nullable=False),
        sa.Column("last_order_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "tier IN ('member', 'silver', 'gold')", name=op.f("ck_customers_tier")
        ),
        sa.PrimaryKeyConstraint("customer_id", name=op.f("pk_customers")),
        sa.UniqueConstraint("messenger_psid", name=op.f("uq_customers_messenger_psid")),
        sa.UniqueConstraint("phone", name=op.f("uq_customers_phone")),
    )
    op.create_table(
        "locations",
        sa.Column("location_code", sa.String(length=16), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("city", sa.Text(), nullable=False),
        sa.Column("ward", sa.Text(), nullable=False),
        sa.Column("street", sa.Text(), nullable=False),
        sa.Column("phone", sa.String(length=16), nullable=False),
        sa.Column("hours", sa.String(length=32), nullable=True),
        sa.CheckConstraint(
            "kind IN ('store', 'warehouse')", name=op.f("ck_locations_kind")
        ),
        sa.PrimaryKeyConstraint("location_code", name=op.f("pk_locations")),
    )
    op.create_table(
        "promotions",
        sa.Column("promo_id", sa.String(length=32), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("rule_type", sa.String(length=16), nullable=False),
        sa.Column("value", sa.BigInteger(), nullable=False),
        sa.Column("scope_kind", sa.String(length=16), nullable=False),
        sa.Column("scope_values", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stacking", sa.String(length=16), nullable=False),
        sa.Column("priority", sa.SmallInteger(), nullable=False),
        sa.Column("min_qty", sa.SmallInteger(), nullable=False),
        sa.Column("customer_tier", sa.String(length=16), nullable=True),
        sa.CheckConstraint(
            "rule_type IN ('percent', 'fixed', 'bundle', 'tier')",
            name=op.f("ck_promotions_rule_type"),
        ),
        sa.CheckConstraint(
            "stacking IN ('exclusive', 'stackable')",
            name=op.f("ck_promotions_stacking"),
        ),
        sa.PrimaryKeyConstraint("promo_id", name=op.f("pk_promotions")),
    )
    op.create_table(
        "seed_meta",
        sa.Column("key", sa.String(length=64), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("key", name=op.f("pk_seed_meta")),
    )
    op.create_table(
        "shipping_rules",
        sa.Column("rule_id", sa.String(length=32), nullable=False),
        sa.Column("city", sa.Text(), nullable=False),
        sa.Column("method", sa.String(length=16), nullable=False),
        sa.Column("fee_vnd", sa.BigInteger(), nullable=False),
        sa.Column("lead_min_days", sa.SmallInteger(), nullable=False),
        sa.Column("lead_max_days", sa.SmallInteger(), nullable=False),
        sa.CheckConstraint(
            "method IN ('standard', 'express', 'store_pickup')",
            name=op.f("ck_shipping_rules_method"),
        ),
        sa.CheckConstraint(
            "lead_min_days <= lead_max_days", name=op.f("ck_shipping_rules_lead")
        ),
        sa.PrimaryKeyConstraint("rule_id", name=op.f("pk_shipping_rules")),
        sa.UniqueConstraint(
            "city", "method", name=op.f("uq_shipping_rules_city_method")
        ),
    )
    op.create_table(
        "size_charts",
        sa.Column("chart_id", sa.String(length=48), nullable=False),
        sa.Column("gender", sa.String(length=8), nullable=False),
        sa.Column("size_line", sa.String(length=16), nullable=False),
        sa.Column("size", sa.String(length=8), nullable=False),
        sa.Column("chest_cm", sa.SmallInteger(), nullable=True),
        sa.Column("waist_cm", sa.SmallInteger(), nullable=False),
        sa.Column("hip_cm", sa.SmallInteger(), nullable=False),
        sa.Column("length_cm", sa.SmallInteger(), nullable=False),
        sa.PrimaryKeyConstraint("chart_id", name=op.f("pk_size_charts")),
        sa.UniqueConstraint(
            "gender",
            "size_line",
            "size",
            name=op.f("uq_size_charts_gender_size_line_size"),
        ),
    )
    op.create_table(
        "size_fit_rules",
        sa.Column("rule_id", sa.String(length=48), nullable=False),
        sa.Column("gender", sa.String(length=8), nullable=False),
        sa.Column("size_line", sa.String(length=16), nullable=False),
        sa.Column("size", sa.String(length=8), nullable=False),
        sa.Column("height_min_cm", sa.SmallInteger(), nullable=False),
        sa.Column("height_max_cm", sa.SmallInteger(), nullable=False),
        sa.Column("weight_min_kg", sa.SmallInteger(), nullable=False),
        sa.Column("weight_max_kg", sa.SmallInteger(), nullable=False),
        sa.PrimaryKeyConstraint("rule_id", name=op.f("pk_size_fit_rules")),
        sa.UniqueConstraint(
            "gender",
            "size_line",
            "size",
            name=op.f("uq_size_fit_rules_gender_size_line_size"),
        ),
    )
    op.create_table(
        "conversations",
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("channel", sa.String(length=16), nullable=False),
        sa.Column("page_id", sa.String(length=64), nullable=False),
        sa.Column("channel_user_id", sa.String(length=64), nullable=False),
        sa.Column("customer_id", sa.String(length=16), nullable=True),
        sa.Column("state", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            name=op.f("fk_conversations_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("conversation_id", name=op.f("pk_conversations")),
        sa.UniqueConstraint(
            "channel",
            "page_id",
            "channel_user_id",
            name=op.f("uq_conversations_channel_page_id_channel_user_id"),
        ),
    )
    op.create_table(
        "orders",
        sa.Column("order_id", sa.String(length=16), nullable=False),
        sa.Column("customer_id", sa.String(length=16), nullable=False),
        sa.Column("channel", sa.String(length=16), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("placed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("returned_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("shipping_method", sa.String(length=16), nullable=False),
        sa.Column("fulfilment_location", sa.String(length=16), nullable=False),
        sa.Column("recipient_name", sa.Text(), nullable=False),
        sa.Column("recipient_phone", sa.String(length=16), nullable=False),
        sa.Column("ship_street", sa.Text(), nullable=False),
        sa.Column("ship_ward", sa.Text(), nullable=False),
        sa.Column("ship_city", sa.Text(), nullable=False),
        sa.Column("customer_tier_at_order", sa.String(length=16), nullable=False),
        sa.Column("subtotal_vnd", sa.BigInteger(), nullable=False),
        sa.Column("discount_vnd", sa.BigInteger(), nullable=False),
        sa.Column("shipping_fee_vnd", sa.BigInteger(), nullable=False),
        sa.Column("shipping_rule_id", sa.String(length=32), nullable=False),
        sa.Column("free_shipping_applied", sa.Boolean(), nullable=False),
        sa.Column("total_vnd", sa.BigInteger(), nullable=False),
        sa.Column("carrier", sa.Text(), nullable=True),
        sa.Column("tracking_code", sa.String(length=32), nullable=True),
        sa.Column("eta", sa.Date(), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "total_vnd = subtotal_vnd + shipping_fee_vnd", name=op.f("ck_orders_total")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            name=op.f("fk_orders_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["fulfilment_location"],
            ["locations.location_code"],
            name=op.f("fk_orders_fulfilment_location_locations"),
        ),
        sa.ForeignKeyConstraint(
            ["shipping_rule_id"],
            ["shipping_rules.rule_id"],
            name=op.f("fk_orders_shipping_rule_id_shipping_rules"),
        ),
        sa.PrimaryKeyConstraint("order_id", name=op.f("pk_orders")),
    )
    op.create_index(
        op.f("ix_orders_customer_id"), "orders", ["customer_id"], unique=False
    )
    op.create_table(
        "styles",
        sa.Column("style_code", sa.String(length=16), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("category_code", sa.String(length=8), nullable=False),
        sa.Column("gender", sa.String(length=8), nullable=False),
        sa.Column("material", sa.String(length=16), nullable=False),
        sa.Column("fit", sa.String(length=16), nullable=False),
        sa.Column("occasion_tags", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("care", sa.Text(), nullable=False),
        sa.Column("care_ref", sa.String(length=16), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "gender IN ('men', 'women', 'unisex')", name=op.f("ck_styles_gender")
        ),
        sa.ForeignKeyConstraint(
            ["category_code"],
            ["categories.category_code"],
            name=op.f("fk_styles_category_code_categories"),
        ),
        sa.PrimaryKeyConstraint("style_code", name=op.f("pk_styles")),
    )
    op.create_index(
        op.f("ix_styles_category_code"), "styles", ["category_code"], unique=False
    )
    op.create_table(
        "draft_orders",
        sa.Column("draft_id", sa.String(length=32), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("idempotency_key", sa.String(length=64), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_draft_orders_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("draft_id", name=op.f("pk_draft_orders")),
        sa.UniqueConstraint(
            "idempotency_key", name=op.f("uq_draft_orders_idempotency_key")
        ),
    )
    op.create_table(
        "handoff_tickets",
        sa.Column("ticket_id", sa.String(length=32), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.String(length=32), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_handoff_tickets_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("ticket_id", name=op.f("pk_handoff_tickets")),
    )
    op.create_table(
        "order_events",
        sa.Column("event_id", sa.String(length=24), nullable=False),
        sa.Column("order_id", sa.String(length=16), nullable=False),
        sa.Column("event", sa.String(length=24), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.order_id"],
            name=op.f("fk_order_events_order_id_orders"),
        ),
        sa.PrimaryKeyConstraint("event_id", name=op.f("pk_order_events")),
    )
    op.create_index(
        op.f("ix_order_events_order_id"), "order_events", ["order_id"], unique=False
    )
    op.create_table(
        "return_requests",
        sa.Column("request_id", sa.String(length=32), nullable=False),
        sa.Column("order_id", sa.String(length=16), nullable=False),
        sa.Column("items", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("eligible", sa.Boolean(), nullable=False),
        sa.Column("snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("clause_id", sa.String(length=16), nullable=True),
        sa.Column("reason_code", sa.String(length=32), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.order_id"],
            name=op.f("fk_return_requests_order_id_orders"),
        ),
        sa.PrimaryKeyConstraint("request_id", name=op.f("pk_return_requests")),
    )
    op.create_table(
        "turns",
        sa.Column("turn_id", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_turns_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("turn_id", name=op.f("pk_turns")),
        sa.UniqueConstraint(
            "conversation_id", "seq", name=op.f("uq_turns_conversation_id_seq")
        ),
    )
    op.create_table(
        "variants",
        sa.Column("sku", sa.String(length=32), nullable=False),
        sa.Column("style_code", sa.String(length=16), nullable=False),
        sa.Column("size", sa.String(length=8), nullable=False),
        sa.Column("color_code", sa.String(length=8), nullable=False),
        sa.Column("color_name", sa.Text(), nullable=False),
        sa.Column("barcode", sa.String(length=13), nullable=False),
        sa.ForeignKeyConstraint(
            ["style_code"],
            ["styles.style_code"],
            name=op.f("fk_variants_style_code_styles"),
        ),
        sa.PrimaryKeyConstraint("sku", name=op.f("pk_variants")),
        sa.UniqueConstraint("barcode", name=op.f("uq_variants_barcode")),
        sa.UniqueConstraint(
            "style_code",
            "color_code",
            "size",
            name=op.f("uq_variants_style_code_color_code_size"),
        ),
    )
    op.create_index(
        op.f("ix_variants_style_code"), "variants", ["style_code"], unique=False
    )
    op.create_table(
        "order_lines",
        sa.Column("order_id", sa.String(length=16), nullable=False),
        sa.Column("line_no", sa.SmallInteger(), nullable=False),
        sa.Column("sku", sa.String(length=32), nullable=False),
        sa.Column("qty", sa.SmallInteger(), nullable=False),
        sa.Column("list_price", sa.BigInteger(), nullable=False),
        sa.Column("unit_price", sa.BigInteger(), nullable=False),
        sa.Column("promo_ids", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("sale_item", sa.Boolean(), nullable=False),
        sa.Column("exchange_count", sa.SmallInteger(), nullable=False),
        sa.CheckConstraint(
            "exchange_count >= 0", name=op.f("ck_order_lines_exchange_count")
        ),
        sa.CheckConstraint("qty > 0", name=op.f("ck_order_lines_qty_positive")),
        sa.CheckConstraint(
            "unit_price >= 0 AND unit_price <= list_price",
            name=op.f("ck_order_lines_price"),
        ),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.order_id"],
            name=op.f("fk_order_lines_order_id_orders"),
        ),
        sa.ForeignKeyConstraint(
            ["sku"], ["variants.sku"], name=op.f("fk_order_lines_sku_variants")
        ),
        sa.PrimaryKeyConstraint("order_id", "line_no", name=op.f("pk_order_lines")),
    )
    op.create_table(
        "prices",
        sa.Column("price_id", sa.String(length=48), nullable=False),
        sa.Column("sku", sa.String(length=32), nullable=False),
        sa.Column("list_price", sa.BigInteger(), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("list_price > 0", name=op.f("ck_prices_positive")),
        sa.CheckConstraint(
            "valid_to IS NULL OR valid_to > valid_from", name=op.f("ck_prices_range")
        ),
        sa.ForeignKeyConstraint(
            ["sku"], ["variants.sku"], name=op.f("fk_prices_sku_variants")
        ),
        sa.PrimaryKeyConstraint("price_id", name=op.f("pk_prices")),
    )
    op.create_index(op.f("ix_prices_sku"), "prices", ["sku"], unique=False)
    op.create_table(
        "stock",
        sa.Column("sku", sa.String(length=32), nullable=False),
        sa.Column("location_code", sa.String(length=16), nullable=False),
        sa.Column("qty", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("qty >= 0", name=op.f("ck_stock_qty_non_negative")),
        sa.ForeignKeyConstraint(
            ["location_code"],
            ["locations.location_code"],
            name=op.f("fk_stock_location_code_locations"),
        ),
        sa.ForeignKeyConstraint(
            ["sku"], ["variants.sku"], name=op.f("fk_stock_sku_variants")
        ),
        sa.PrimaryKeyConstraint("sku", "location_code", name=op.f("pk_stock")),
    )
    op.create_table(
        "turn_traces",
        sa.Column("turn_id", sa.String(length=64), nullable=False),
        sa.Column("trace", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("cost_usd", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["turn_id"], ["turns.turn_id"], name=op.f("fk_turn_traces_turn_id_turns")
        ),
        sa.PrimaryKeyConstraint("turn_id", name=op.f("pk_turn_traces")),
    )


def downgrade() -> None:
    op.drop_table("turn_traces")
    op.drop_table("stock")
    op.drop_index(op.f("ix_prices_sku"), table_name="prices")
    op.drop_table("prices")
    op.drop_table("order_lines")
    op.drop_index(op.f("ix_variants_style_code"), table_name="variants")
    op.drop_table("variants")
    op.drop_table("turns")
    op.drop_table("return_requests")
    op.drop_index(op.f("ix_order_events_order_id"), table_name="order_events")
    op.drop_table("order_events")
    op.drop_table("handoff_tickets")
    op.drop_table("draft_orders")
    op.drop_index(op.f("ix_styles_category_code"), table_name="styles")
    op.drop_table("styles")
    op.drop_index(op.f("ix_orders_customer_id"), table_name="orders")
    op.drop_table("orders")
    op.drop_table("conversations")
    op.drop_table("size_fit_rules")
    op.drop_table("size_charts")
    op.drop_table("shipping_rules")
    op.drop_table("seed_meta")
    op.drop_table("promotions")
    op.drop_table("locations")
    op.drop_table("customers")
    op.drop_table("categories")
