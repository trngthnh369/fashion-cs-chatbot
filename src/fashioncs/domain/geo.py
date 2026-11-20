"""City names as customers type them, mapped to the names the shipping rules use."""

from __future__ import annotations

from collections.abc import Iterable

from fashioncs.knowledge.normalize import fold

# Folded spellings customers commonly use; the value is the authored city name.
CITY_ALIASES: dict[str, str] = {
    "hn": "Hà Nội",
    "hanoi": "Hà Nội",
    "tp ha noi": "Hà Nội",
    "thanh pho ha noi": "Hà Nội",
    "hcm": "TP. Hồ Chí Minh",
    "tphcm": "TP. Hồ Chí Minh",
    "tp hcm": "TP. Hồ Chí Minh",
    "ho chi minh": "TP. Hồ Chí Minh",
    "thanh pho ho chi minh": "TP. Hồ Chí Minh",
    "sai gon": "TP. Hồ Chí Minh",
    "saigon": "TP. Hồ Chí Minh",
    "sg": "TP. Hồ Chí Minh",
    "danang": "Đà Nẵng",
    "tp da nang": "Đà Nẵng",
    "thanh pho da nang": "Đà Nẵng",
}


def canonical_city(text: str, known: Iterable[str]) -> str | None:
    """The authored name of the city ``text`` refers to, or None if unknown.

    ``known`` is the set of authored city names (from the shipping rules); an alias
    only resolves when its target is one of them.
    """
    folded = fold(text)
    names = {fold(name): name for name in known}
    if folded in names:
        return names[folded]
    alias = CITY_ALIASES.get(folded)
    if alias is not None and fold(alias) in names:
        return alias
    return None
