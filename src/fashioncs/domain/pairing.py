"""Outfit pairing rules behind ``get_recommendations`` (authored, brand-owned data)."""

from __future__ import annotations

from enum import StrEnum

# Anchor category -> complementary categories, best pairing first.
CATEGORY_PAIRS: dict[str, tuple[str, ...]] = {
    "SM": ("QT", "JN", "CV", "BZ"),
    "PL": ("JN", "QT", "CV"),
    "QT": ("SM", "PL", "KN", "BZ"),
    "JN": ("PL", "SM", "KN", "OT"),
    "DR": ("BZ", "OT", "AC"),
    "CV": ("SM", "KN", "BZ"),
    "BZ": ("QT", "SM", "DR", "CV"),
    "KN": ("QT", "JN", "CV"),
    "OT": ("JN", "QT", "KN"),
    "AC": ("DR", "SM", "PL"),
}
# Colours that go with any other colour.
NEUTRAL_COLORS = frozenset({"BLK", "WHT", "BEI", "NAV", "GRY", "CRM", "DEN"})


class ColorMatch(StrEnum):
    SAME = "same"
    NEUTRAL = "neutral"


def color_match(anchor: str, candidate: str) -> ColorMatch | None:
    """How a candidate colour goes with the anchor colour, or None if it clashes."""
    if anchor == candidate:
        return ColorMatch.SAME
    if anchor in NEUTRAL_COLORS or candidate in NEUTRAL_COLORS:
        return ColorMatch.NEUTRAL
    return None


def genders_match(anchor: str, candidate: str) -> bool:
    """A unisex style pairs with either gender; otherwise genders must agree."""
    return "unisex" in (anchor, candidate) or anchor == candidate
