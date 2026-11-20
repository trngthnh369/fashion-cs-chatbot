"""Checks over the generated tables: keys, catalog shape, prices, promotions, PII."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

from fashioncs.data import spec
from fashioncs.data.catalog import Catalog
from fashioncs.data.dataset import Dataset, Row, parse_utc, vn_date
from fashioncs.data.validate.issues import Issue
from fashioncs.domain.promotions import RuleType, ScopeKind, resolve_price
from fashioncs.knowledge.sources import KnowledgeBase

EAN13_LENGTH = 13
TIER_PARAM = {"silver": "silver_discount_percent", "gold": "gold_discount_percent"}
CHECKED_TIERS = (None, "silver", "gold")
CHECKED_QTYS = (1, 2)
REFERENCES: tuple[tuple[str, str, str, str, str], ...] = (
    # (table, key, column, target table, target key)
    ("styles", "style_code", "category_code", "categories", "category_code"),
    ("variants", "sku", "style_code", "styles", "style_code"),
    ("stock", "sku", "sku", "variants", "sku"),
    ("stock", "sku", "location_code", "locations", "location_code"),
    ("prices", "price_id", "sku", "variants", "sku"),
    ("orders", "order_id", "customer_id", "customers", "customer_id"),
    ("orders", "order_id", "fulfilment_location", "locations", "location_code"),
    ("orders", "order_id", "shipping_rule_id", "shipping_rules", "rule_id"),
    ("order_lines", "order_id", "order_id", "orders", "order_id"),
    ("order_lines", "order_id", "sku", "variants", "sku"),
    ("order_events", "event_id", "order_id", "orders", "order_id"),
)
PRIMARY_KEYS = (
    ("categories", "category_code"),
    ("styles", "style_code"),
    ("variants", "sku"),
    ("customers", "customer_id"),
    ("orders", "order_id"),
    ("prices", "price_id"),
    ("promotions", "promo_id"),
)


def _keys(rows: Iterable[Row], key: str) -> set[str]:
    return {r[key] for r in rows}


SCOPE_TARGETS = {
    ScopeKind.CATEGORY: ("categories", "category_code"),
    ScopeKind.STYLE: ("styles", "style_code"),
    ScopeKind.SKU: ("variants", "sku"),
}


def check_references(dataset: Dataset, kb: KnowledgeBase) -> Iterator[Issue]:
    t = dataset.tables
    for table, key, column, target, target_key in REFERENCES:
        targets = _keys(t[target], target_key)
        for row in t[table]:
            if row[column] not in targets:
                yield Issue(
                    "REF", f"{table}:{row[key]}", f"{column}={row[column]!r} missing"
                )
    for table, key in PRIMARY_KEYS:
        dupes = [k for k, n in Counter(r[key] for r in t[table]).items() if n > 1]
        for dupe in dupes:
            yield Issue("DUPLICATE_KEY", f"{table}:{dupe}", "primary key repeated")
    for promo in t["promotions"]:
        scope = SCOPE_TARGETS.get(ScopeKind(promo["scope_kind"]))
        if scope is None:
            continue
        known = _keys(t[scope[0]], scope[1])
        for value in promo["scope_values"]:
            if value not in known:
                yield Issue("PROMO_SCOPE", promo["promo_id"], f"{value!r} unknown")
    care_ids = {e.entry_id for e in kb.care_guide.entries}
    for style in t["styles"]:
        if style["care_ref"] not in care_ids:
            yield Issue("CARE_REF", style["style_code"], f"{style['care_ref']} unknown")


def check_catalog_shape(dataset: Dataset, _kb: KnowledgeBase) -> Iterator[Issue]:
    t = dataset.tables
    for name, count, (low, high) in (
        ("variants", len(t["variants"]), spec.SKU_RANGE),
        ("styles", len(t["styles"]), spec.STYLE_RANGE),
        ("categories", len(t["categories"]), spec.CATEGORY_RANGE),
    ):
        if not low <= count <= high:
            yield Issue("COUNT_RANGE", name, f"{count} not in [{low}, {high}]")
    if all(s["active"] for s in t["styles"]):
        yield Issue(
            "NO_INACTIVE_STYLE", "styles", "at least one style must be inactive"
        )
    stock = t["stock"]
    zero = sum(1 for s in stock if s["qty"] == 0)
    if not stock or zero / len(stock) < spec.MIN_ZERO_STOCK_SHARE:
        yield Issue("ZERO_STOCK_SHARE", "stock", f"{zero}/{len(stock)} cells are zero")
    expected_cells = len(t["variants"]) * len(t["locations"])
    if len(stock) != expected_cells:
        yield Issue(
            "STOCK_CELLS", "stock", f"{len(stock)} rows, expected {expected_cells}"
        )
    barcodes = Counter(v["barcode"] for v in t["variants"])
    for code, n in barcodes.items():
        if n > 1 or not _ean13_ok(code):
            yield Issue("BARCODE", code, "duplicate or bad EAN-13 check digit")


def _ean13_ok(code: str) -> bool:
    if len(code) != EAN13_LENGTH or not code.isdigit():
        return False
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(code[:12]))
    return (10 - total % 10) % 10 == int(code[12])


def _as_of(dataset: Dataset) -> datetime:
    return spec.vn_datetime(date.fromisoformat(dataset.as_of))


def check_prices(dataset: Dataset, _kb: KnowledgeBase) -> Iterator[Issue]:
    catalog = Catalog(dataset.tables)
    as_of = _as_of(dataset)
    for sku in sorted(catalog.variants):
        windows = sorted(catalog.price_windows(sku), key=lambda w: w.valid_from)
        if not any(w.covers(as_of) for w in windows):
            yield Issue("NO_PRICE", sku, "no list price covers as_of")
        for earlier, later in pairwise(windows):
            if earlier.valid_to is None or earlier.valid_to > later.valid_from:
                yield Issue("PRICE_OVERLAP", sku, "price ranges overlap")


def _boundaries(dataset: Dataset, catalog: Catalog) -> list[datetime]:
    """Instants where active promotions or list prices can change, plus as_of."""
    instants = {_as_of(dataset)}
    for promo in catalog.promotions:
        instants.add(promo.valid_from)
        if promo.valid_to is not None:
            instants |= {promo.valid_to - timedelta(seconds=1), promo.valid_to}
    for sku in catalog.variants:
        for window in catalog.price_windows(sku):
            instants.add(window.valid_from)
    return sorted(instants)


def _check_promotion_rows(
    dataset: Dataset, catalog: Catalog, kb: KnowledgeBase
) -> Iterator[Issue]:
    as_of = _as_of(dataset)
    if not any(
        p.valid_to is not None and p.valid_to <= as_of for p in catalog.promotions
    ):
        yield Issue(
            "NO_EXPIRED_PROMO", "promotions", "at least one promotion must be expired"
        )
    ends_today = as_of + timedelta(days=1)
    if not any(p.valid_to == ends_today for p in catalog.promotions):
        yield Issue("NO_PROMO_ENDING_TODAY", "promotions", "no promotion ends on as_of")
    loyalty = kb.revision_at("loyalty", date.fromisoformat(dataset.as_of)).params
    for promo in catalog.promotions:
        if promo.rule_type is RuleType.TIER:
            param = TIER_PARAM.get(promo.customer_tier or "")
            if param is None or promo.value != loyalty.get(param):
                yield Issue(
                    "TIER_PROMO_MISMATCH",
                    promo.promo_id,
                    f"value {promo.value} != loyalty param {param}",
                )


def check_promotions(dataset: Dataset, kb: KnowledgeBase) -> Iterator[Issue]:
    """Promotion rows, then: no instant may leave two exclusive promotions tied.

    The resolution depends only on the item's category and style (and SKU when a
    SKU-scoped promotion exists), the list price, tier and quantity, so equal keys
    are resolved once per instant. Each distinct tie is reported once.
    """
    catalog = Catalog(dataset.tables)
    yield from _check_promotion_rows(dataset, catalog, kb)
    sku_scoped = any(p.scope_kind is ScopeKind.SKU for p in catalog.promotions)
    reported: set[tuple[str, ...]] = set()
    for instant in _boundaries(dataset, catalog):
        seen: set[tuple[object, ...]] = set()
        for sku in sorted(catalog.variants):
            try:
                list_price = catalog.list_price(sku, instant)
            except LookupError:
                continue  # reported by check_prices
            item = catalog.item(sku)
            key = (item.category_code, item.style_code, sku_scoped and sku, list_price)
            if key in seen:
                continue
            seen.add(key)
            for tier in CHECKED_TIERS:
                for qty in CHECKED_QTYS:
                    tie = resolve_price(
                        list_price,
                        catalog.promotions,
                        at=instant,
                        item=item,
                        tier=tier,
                        qty=qty,
                    ).ambiguous
                    if tie and tie not in reported:
                        reported.add(tie)
                        yield Issue(
                            "PROMO_AMBIGUOUS",
                            f"{sku}@{instant.isoformat()}",
                            f"tie between {', '.join(tie)}",
                        )


def check_synthetic_pii(dataset: Dataset, _kb: KnowledgeBase) -> Iterator[Issue]:
    pattern = re.compile(spec.FAKE_PHONE_PATTERN)
    t = dataset.tables
    phones = [("customers", c["customer_id"], c["phone"]) for c in t["customers"]]
    phones += [
        ("locations", loc["location_code"], loc["phone"]) for loc in t["locations"]
    ]
    phones += [("orders", o["order_id"], o["recipient_phone"]) for o in t["orders"]]
    for table, key, phone in phones:
        if not pattern.match(phone):
            yield Issue(
                "REAL_PHONE_RISK", f"{table}:{key}", "phone outside the fake range"
            )
    for dupe, n in Counter(c["phone"] for c in t["customers"]).items():
        if n > 1:
            yield Issue("DUPLICATE_PHONE", dupe[-3:], "customer phone repeated")
    places = [
        ("customers", c["customer_id"], c["city"], c["ward"]) for c in t["customers"]
    ]
    places += [
        ("locations", loc["location_code"], loc["city"], loc["ward"])
        for loc in t["locations"]
    ]
    places += [
        ("orders", o["order_id"], o["ship_city"], o["ship_ward"]) for o in t["orders"]
    ]
    for table, key, city, ward in places:
        if ward not in spec.WARDS.get(city, ()):
            yield Issue(
                "UNVERIFIED_PLACE", f"{table}:{key}", f"{ward}, {city} has no source"
            )


def check_fixtures(dataset: Dataset, kb: KnowledgeBase) -> Iterator[Issue]:
    orders = {o["order_id"]: o for o in dataset.tables["orders"]}
    for order_id, revision in spec.FIXTURE_EXPECTED_RETURNS_REVISION.items():
        order = orders.get(order_id)
        if order is None:
            yield Issue("FIXTURE_MISSING", order_id, "fixture order not generated")
            continue
        selected = kb.revision_at("returns", vn_date(parse_utc(order["placed_at"])))
        if selected.revision != revision:
            yield Issue(
                "FIXTURE_REVISION",
                order_id,
                f"selects returns r{selected.revision}, expected r{revision}",
            )


def check_size_tables(dataset: Dataset, _kb: KnowledgeBase) -> Iterator[Issue]:
    t = dataset.tables
    lines = {c["category_code"]: c["size_line"] for c in t["categories"]}
    styles = {s["style_code"]: s for s in t["styles"]}
    charts = {(c["gender"], c["size_line"], c["size"]) for c in t["size_charts"]}
    bands = {(b["gender"], b["size_line"], b["size"]) for b in t["size_fit_rules"]}
    for variant in t["variants"]:
        style = styles[variant["style_code"]]
        line = lines[style["category_code"]]
        if line == "accessory":
            continue
        key = (style["gender"], line, variant["size"])
        if key not in charts or key not in bands:
            yield Issue(
                "SIZE_TABLES", variant["sku"], f"no chart or fit band for {key}"
            )


def check_brand_sheet(dataset: Dataset, path: Path) -> Iterator[Issue]:
    """The store table in the brand sheet must match the generated locations."""
    text = path.read_text(encoding="utf-8")
    for loc in dataset.tables["locations"]:
        if loc["kind"] != "store":
            continue
        cells = (
            loc["location_code"],
            loc["name"],
            loc["city"],
            loc["ward"],
            loc["hours"],
        )
        row = "| " + " | ".join(cells) + " |"
        if row not in text:
            yield Issue(
                "BRAND_SHEET", loc["location_code"], "store row differs from data"
            )
