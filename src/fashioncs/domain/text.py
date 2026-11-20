"""Vietnamese text folding for matching (never for display)."""

from __future__ import annotations

import re
import unicodedata

_COMBINING = re.compile(r"[̀-ͯ]")
_NON_WORD = re.compile(r"[^0-9a-z]+")


def fold(text: str) -> str:
    """Lower-case, strip diacritics (``đ`` -> ``d``) and collapse punctuation.

    "TP. Hồ Chí Minh" and "tp ho chi minh" fold to the same string, so customer
    input written without accents still matches authored names.
    """
    decomposed = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    stripped = _COMBINING.sub("", decomposed)
    return _NON_WORD.sub(" ", stripped).strip()


def tokens(text: str) -> list[str]:
    """Folded word tokens."""
    return fold(text).split()
