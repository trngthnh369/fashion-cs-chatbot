"""Product doc facts from catalog rows (seeded DB rows or dataset tables alike)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from fashioncs.knowledge.chunks import StyleFacts

Row = Mapping[str, Any]


def style_facts(
    styles: Iterable[Row], categories: Iterable[Row], variants: Iterable[Row]
) -> list[StyleFacts]:
    """One ``StyleFacts`` per style, colors in first-seen variant order."""
    names = {c["category_code"]: c["name_vi"] for c in categories}
    colors: dict[str, list[str]] = defaultdict(list)
    for variant in sorted(variants, key=lambda v: v["sku"]):
        bucket = colors[variant["style_code"]]
        if variant["color_name"] not in bucket:
            bucket.append(variant["color_name"])
    return [
        StyleFacts(
            style_code=s["style_code"],
            name=s["name"],
            category_name=names[s["category_code"]],
            gender=s["gender"],
            material=s["material"],
            fit=s["fit"],
            occasions=tuple(s["occasion_tags"]),
            colors=tuple(colors[s["style_code"]]),
            description=s["description"],
        )
        for s in sorted(styles, key=lambda s: s["style_code"])
    ]
