"""Deterministic generator for the synthetic "Lanh Studio" world.

``generate(knowledge, seed)`` returns the same bytes for the same seed and the same
knowledge files: one ``random.Random`` drives every choice, iteration is always
over ordered sequences, and "now" is the fixed ``spec.AS_OF``. Orders are simulated
in ``fashioncs.data.orders``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC
from itertools import cycle

from fashioncs.data import spec
from fashioncs.data.dataset import Dataset, Row, iso_utc, parse_utc, vn_date
from fashioncs.data.orders import simulate_orders
from fashioncs.knowledge.sources import KnowledgeBase

SIZE_GAP_SHARE = 0.2
MIN_SIZES_FOR_GAP = 4
MARKETING_CONSENT_SHARE = 0.6
CUSTOMER_CITIES = (("Hà Nội", 30), ("TP. Hồ Chí Minh", 45), ("Đà Nẵng", 25))
COLOR_COUNT_WEIGHTS = (0.72, 0.24, 0.04)  # one, two, three colours per style
PRICE_CHANGE_SHARE = 0.15
PRICE_CHANGE_STEP = 50_000
SKU_TRIM_TARGET = (260, 340)
STORE_ZERO_SHARE = 0.22
ONLINE_ZERO_SHARE = 0.08
EAN_PREFIX = "200"  # GS1 restricted-circulation range: never a real retail product
EAN_BODY_DIGITS = 9
EAN_CHECK_WEIGHTS = (1, 3)
PHONE_SUFFIX_DIGITS = 6
MASK_KEEP_DIGITS = 3
PSID_RANGE = (10**15, 10**16)
FIRST_CUSTOMER_PHONE = 1_000  # 0100000101..104 belong to the stores


@dataclass(slots=True)
class _Context:
    rng: random.Random
    knowledge: KnowledgeBase


def generate(knowledge: KnowledgeBase, seed: int = spec.DEFAULT_SEED) -> Dataset:
    """Build the full dataset for ``seed``."""
    ctx = _Context(rng=random.Random(seed), knowledge=knowledge)
    tables: dict[str, list[Row]] = {}
    tables["categories"] = _categories()
    tables["styles"] = _styles(ctx)
    tables["variants"] = _variants(ctx, tables["styles"])
    tables["locations"] = _locations()
    tables["stock"] = _stock(ctx, tables["styles"], tables["variants"])
    tables["prices"] = _prices(ctx, tables["styles"], tables["variants"])
    tables["promotions"] = _promotions()
    tables["size_charts"], tables["size_fit_rules"] = _size_tables(tables["styles"])
    tables["shipping_rules"] = _shipping_rules()
    tables["customers"] = _customers(ctx)
    orders, lines, events = simulate_orders(ctx.rng, knowledge, tables)
    tables["orders"], tables["order_lines"], tables["order_events"] = (
        orders,
        lines,
        events,
    )
    return Dataset(seed=seed, as_of=spec.AS_OF.isoformat(), tables=tables)


def _categories() -> list[Row]:
    return [
        {
            "category_code": c.code,
            "name_vi": c.name_vi,
            "name_en": c.name_en,
            "size_line": c.line,
        }
        for c in spec.CATEGORIES
    ]


def _material(category: spec.Category, name: str) -> str:
    lowered = name.lower()
    for token, material in (
        ("linen", "linen"),
        ("lụa", "silk"),
        ("denim", "denim"),
        ("jeans", "denim"),
        ("len", "wool"),
        ("cardigan", "wool"),
        ("dạ", "wool"),
        ("da", "leather"),
        ("canvas", "cotton"),
        ("dệt kim", "cotton"),
        ("kaki", "cotton"),
        ("mũ", "cotton"),
        ("tất", "cotton"),
    ):
        if token in lowered.split() or (" " in token and token in lowered):
            return material
    return category.material


def _styles(ctx: _Context) -> list[Row]:
    categories = {c.code: c for c in spec.CATEGORIES}
    counters: dict[str, int] = {}
    rows: list[Row] = []
    for category_code, gender, name in spec.STYLE_NAMES:
        counters[category_code] = counters.get(category_code, 0) + 1
        category = categories[category_code]
        material = _material(category, name)
        fit = ctx.rng.choice(spec.FITS)
        occasions = sorted(ctx.rng.sample(spec.OCCASIONS, ctx.rng.randint(1, 2)))
        occasion_text = " và ".join(spec.OCCASION_VI[o] for o in occasions)
        care_ref, care_text = spec.CARE[material]
        rows.append(
            {
                "style_code": f"{category_code}{counters[category_code]:03d}",
                "name": name,
                "category_code": category_code,
                "gender": gender,
                "material": material,
                "fit": fit,
                "occasion_tags": occasions,
                "description": (
                    f"{name} chất liệu {spec.MATERIAL_VI[material]}, "
                    f"dáng {spec.FIT_VI[fit]}, phù hợp {occasion_text}."
                ),
                "care": care_text,
                "care_ref": care_ref,
                "active": True,
                "updated_at": iso_utc(spec.vn_datetime(spec.AS_OF)),
            }
        )
    candidates = [r for r in rows if r["category_code"] != "AC"]
    for row in ctx.rng.sample(candidates, spec.DISCONTINUED_STYLE_COUNT):
        row["active"] = False
    return rows


def _sizes_for(category: spec.Category, gender: str) -> tuple[str, ...]:
    if category.line == "accessory":
        return spec.ONE_SIZE
    if category.line == "jeans":
        return spec.JEANS_SIZES_WOMEN if gender == "women" else spec.JEANS_SIZES_MEN
    if gender == "women":
        return spec.LETTER_SIZES
    return spec.LETTER_SIZES[1:]


def _ean13(body: str) -> str:
    total = sum(
        int(digit) * weight
        for digit, weight in zip(body, cycle(EAN_CHECK_WEIGHTS), strict=False)
    )
    return body + str((10 - total % 10) % 10)


def _variants(ctx: _Context, styles: list[Row]) -> list[Row]:
    categories = {c.code: c for c in spec.CATEGORIES}
    palette = [code for code, _ in spec.COLORS if code != "DEN"]
    denim_palette = ["DEN", "BLK", "GRY"]
    plan: dict[str, tuple[list[str], list[str]]] = {}
    for style in styles:
        category = categories[style["category_code"]]
        sizes = list(_sizes_for(category, style["gender"]))
        if len(sizes) >= MIN_SIZES_FOR_GAP and ctx.rng.random() < SIZE_GAP_SHARE:
            sizes.pop(ctx.rng.choice((0, -1)))
        pool = denim_palette if style["material"] == "denim" else palette
        count = ctx.rng.choices((1, 2, 3), weights=COLOR_COUNT_WEIGHTS)[0]
        plan[style["style_code"]] = (sizes, sorted(ctx.rng.sample(pool, count)))
    _trim_to_target(plan)
    color_names = dict(spec.COLORS)
    rows: list[Row] = []
    for style in styles:
        sizes, colors = plan[style["style_code"]]
        for color in colors:
            for size in sizes:
                body = f"{EAN_PREFIX}{len(rows) + 1:0{EAN_BODY_DIGITS}d}"
                rows.append(
                    {
                        "sku": f"{style['style_code']}-{color}-{size}",
                        "style_code": style["style_code"],
                        "size": size,
                        "color_code": color,
                        "color_name": color_names[color],
                        "barcode": _ean13(body),
                    }
                )
    return rows


def _trim_to_target(plan: dict[str, tuple[list[str], list[str]]]) -> None:
    """Drop or add colours deterministically until the SKU count is in range."""
    low, high = SKU_TRIM_TARGET

    def total() -> int:
        return sum(len(s) * len(c) for s, c in plan.values())

    while total() > high:
        code = min(plan, key=lambda k: (-len(plan[k][1]), k))
        if len(plan[code][1]) == 1:
            break
        plan[code][1].pop()
    palette = [code for code, _ in spec.COLORS if code != "DEN"]
    while total() < low:
        code = min(plan, key=lambda k: (len(plan[k][1]), k))
        unused = [c for c in palette if c not in plan[code][1]]
        if not unused:
            raise ValueError(f"{code}: colour palette exhausted below {low} SKUs")
        plan[code][1].append(unused[0])
        plan[code][1].sort()


def _locations() -> list[Row]:
    return [
        {
            "location_code": loc.code,
            "name": loc.name,
            "kind": loc.kind,
            "city": loc.city,
            "ward": loc.ward,
            "street": loc.street,
            "phone": loc.phone,
            "hours": loc.hours,
        }
        for loc in spec.LOCATIONS
    ]


def _stock(ctx: _Context, styles: list[Row], variants: list[Row]) -> list[Row]:
    by_code = {s["style_code"]: s for s in styles}
    updated = iso_utc(spec.vn_datetime(spec.AS_OF))
    rows: list[Row] = []
    for variant in variants:
        style = by_code[variant["style_code"]]
        for loc in spec.LOCATIONS:
            online = loc.code == spec.ONLINE_WH
            if not style["active"]:
                qty = ctx.rng.choice((0, 0, 1, 2)) if online else 0
            elif (
                loc.code,
                style["category_code"],
            ) == spec.EMPTY_CATEGORY_AT_STORE or ctx.rng.random() < (
                ONLINE_ZERO_SHARE if online else STORE_ZERO_SHARE
            ):
                qty = 0
            else:
                qty = ctx.rng.randint(3, 60) if online else ctx.rng.randint(1, 12)
            rows.append(
                {
                    "sku": variant["sku"],
                    "location_code": loc.code,
                    "qty": qty,
                    "updated_at": updated,
                }
            )
    return rows


def _prices(ctx: _Context, styles: list[Row], variants: list[Row]) -> list[Row]:
    categories = {c.code: c for c in spec.CATEGORIES}
    epoch = iso_utc(spec.vn_datetime(spec.PRICE_EPOCH))
    change = iso_utc(spec.vn_datetime(spec.PRICE_CHANGE_DAY))
    style_prices: dict[str, tuple[int, int | None]] = {}
    for style in styles:
        low, high = categories[style["category_code"]].price_range
        price = ctx.rng.randint((low + 1_000) // 10_000, (high + 1_000) // 10_000)
        current = price * 10_000 - 1_000
        old = (
            current - PRICE_CHANGE_STEP
            if ctx.rng.random() < PRICE_CHANGE_SHARE
            else None
        )
        style_prices[style["style_code"]] = (current, old)
    rows: list[Row] = []
    for variant in variants:
        current, old = style_prices[variant["style_code"]]
        if old is None:
            rows.append(_price_row(variant["sku"], current, epoch, None))
        else:
            rows.append(_price_row(variant["sku"], old, epoch, change))
            rows.append(_price_row(variant["sku"], current, change, None))
    return rows


def _price_row(sku: str, price: int, valid_from: str, valid_to: str | None) -> Row:
    return {
        # The Vietnam-local start date: a window opening at VN midnight is stored
        # at 17:00 UTC the day before.
        "price_id": f"{sku}@{vn_date(parse_utc(valid_from)).isoformat()}",
        "sku": sku,
        "list_price": price,
        "valid_from": valid_from,
        "valid_to": valid_to,
    }


def _promotions() -> list[Row]:
    return [
        {
            "promo_id": p.promo_id,
            "label": p.label,
            "rule_type": p.rule_type,
            "value": p.value,
            "scope_kind": p.scope_kind,
            "scope_values": list(p.scope_values),
            "valid_from": iso_utc(spec.vn_datetime(p.valid_from)),
            "valid_to": iso_utc(spec.vn_datetime(p.valid_to)) if p.valid_to else None,
            "stacking": p.stacking,
            "priority": p.priority,
            "min_qty": p.min_qty,
            "customer_tier": p.customer_tier,
        }
        for p in spec.PROMOTIONS
    ]


def _size_tables(styles: list[Row]) -> tuple[list[Row], list[Row]]:
    categories = {c.code: c for c in spec.CATEGORIES}
    lines = sorted(
        {
            (s["gender"], categories[s["category_code"]].line)
            for s in styles
            if categories[s["category_code"]].line != "accessory"
        }
    )
    charts: list[Row] = []
    bands: list[Row] = []
    for gender, line in lines:
        for size, (chest, waist, hip, length) in spec.SIZE_CHARTS[
            (gender, line)
        ].items():
            charts.append(
                {
                    "chart_id": f"{gender}-{line}-{size}",
                    "gender": gender,
                    "size_line": line,
                    "size": size,
                    "chest_cm": chest or None,
                    "waist_cm": waist,
                    "hip_cm": hip,
                    "length_cm": length,
                }
            )
        for size, (h_min, h_max, w_min, w_max) in spec.FIT_BANDS[
            (gender, line)
        ].items():
            bands.append(
                {
                    "rule_id": f"{gender}-{line}-{size}",
                    "gender": gender,
                    "size_line": line,
                    "size": size,
                    "height_min_cm": h_min,
                    "height_max_cm": h_max,
                    "weight_min_kg": w_min,
                    "weight_max_kg": w_max,
                }
            )
    return charts, bands


def _shipping_rules() -> list[Row]:
    return [
        {
            "rule_id": r.rule_id,
            "city": r.city,
            "method": r.method,
            "fee_vnd": r.fee_vnd,
            "lead_min_days": r.lead_min_days,
            "lead_max_days": r.lead_max_days,
        }
        for r in spec.SHIPPING_RULES
    ]


def _street(rng: random.Random) -> str:
    return (
        f"Số {rng.randint(1, 199)} {rng.choice(spec.STREET_HEADS)} "
        f"{rng.choice(spec.STREET_WORDS_A)} {rng.choice(spec.STREET_WORDS_B)}"
    )


def _customers(ctx: _Context) -> list[Row]:
    rng = ctx.rng
    count = spec.CUSTOMER_COUNT
    phones = rng.sample(range(FIRST_CUSTOMER_PHONE, 10**PHONE_SUFFIX_DIGITS), count)
    psids = rng.sample(range(*PSID_RANGE), count)
    cities = [city for city, _ in CUSTOMER_CITIES]
    city_weights = [weight for _, weight in CUSTOMER_CITIES]
    created_window = (
        spec.vn_datetime(spec.PRICE_EPOCH),
        spec.vn_datetime(spec.HISTORY_START),
    )
    rows: list[Row] = []
    for index in range(count):
        gender = rng.choice(("female", "female", "male"))
        female = gender == "female"
        surname = rng.choice(spec.SURNAMES)
        middle = rng.choice(spec.FEMALE_MIDDLE if female else spec.MALE_MIDDLE)
        given = rng.choice(spec.FEMALE_GIVEN if female else spec.MALE_GIVEN)
        phone = f"{spec.FAKE_PHONE_PREFIX}{phones[index]:0{PHONE_SUFFIX_DIGITS}d}"
        city = rng.choices(cities, weights=city_weights)[0]
        start, end = created_window
        created = start + (end - start) * rng.random()
        rows.append(
            {
                "customer_id": f"C{index + 1:05d}",
                "display_name": f"{surname} {middle} {given}",
                "gender": gender,
                "phone": phone,
                # Only the last digits: enough to confirm "the number ending 123".
                "masked_phone": "*" * (len(phone) - MASK_KEEP_DIGITS)
                + phone[-MASK_KEEP_DIGITS:],
                "messenger_psid": str(psids[index]),
                "street": _street(rng),
                "ward": rng.choice(spec.WARDS[city]),
                "city": city,
                "consent_marketing": rng.random() < MARKETING_CONSENT_SHARE,
                "created_at": iso_utc(created.astimezone(UTC)),
                # Filled from the order history by the simulator:
                "tier": "member",
                "vip": False,
                "lifetime_value_vnd": 0,
                "order_count": 0,
                "last_order_at": None,
            }
        )
    return rows
