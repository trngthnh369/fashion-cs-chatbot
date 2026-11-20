"""Accent restoration accepted only as the typed words with Vietnamese diacritics.

The understanding call proposes an accented rewrite of an unaccented message; code
decides what of it survives. A proposed word is kept only when, in NFC, it has the
same length as the typed word, every character it changed is a Vietnamese letter
(a vowel with its tone and shape marks, or "đ"), and removing the accents gives the
typed word back exactly (case and punctuation included). So the model can add
diacritics but cannot replace, add, drop, reorder, pad or re-case anything; a
guessed word would steer retrieval to an answer the customer never asked about.

An accepted restoration folds to the customer's own tokens, so the folded
constraints (negations, codes, order ids) are the same on both forms and the
retriever's raw-vs-restored negation check cannot flip on it. Sizes can differ on
purpose: the size keyword "cỡ" is accent-sensitive, so "co M" only reads as a size
once restored.

This module builds on ``knowledge.normalize`` (the only normalizer) and is kept out
of it on purpose: the normalizer's source is part of the index ``pipeline_version``.
"""

from __future__ import annotations

import unicodedata

from fashioncs.knowledge.normalize import has_accents, unaccent

_VOWELS = "aăâeêioôơuưy"
_TONES = ("", "̀", "́", "̃", "̉", "̣")
_LOWER = {unicodedata.normalize("NFC", v + t) for v in _VOWELS for t in _TONES}
VIETNAMESE_LETTERS = frozenset(
    {*_LOWER, *(c.upper() for c in _LOWER), "đ", "Đ"} - set("aeiouyAEIOUY")
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def restores_word(typed: str, proposed: str) -> bool:
    """Whether ``proposed`` is ``typed`` with Vietnamese diacritics and nothing else."""
    word = _nfc(proposed)
    if len(word) != len(typed) or unaccent(word) != typed:
        return False
    return all(
        a == b or a in VIETNAMESE_LETTERS for a, b in zip(word, typed, strict=True)
    )


def is_restoration(typed: str, restored: str) -> bool:
    """Whether ``restored`` pairs word for word with ``typed``, each word restored
    or left as typed.

    The ports validate ``restored_query`` with this, so the rule holds for every
    caller, not only for the understanding step.
    """
    words, proposal = typed.split(), restored.split()
    return len(words) == len(proposal) and all(
        p == w or restores_word(w, p) for w, p in zip(words, proposal, strict=True)
    )


def restore_accents(raw: str, candidate: str | None) -> str | None:
    """The accepted restoration of ``raw``, or ``None`` when nothing survives.

    Word by word: a proposed word that restores the typed word is kept, any other
    proposed word falls back to the typed one (abbreviations such as "ko" stay as
    typed, the teencode table expands them later). A proposal with a different word
    count is rejected whole, since its words can no longer be paired. An already
    accented message needs no restoration.
    """
    if candidate is None or has_accents(raw):
        return None
    typed = raw.split()
    proposed = candidate.split()
    if len(typed) != len(proposed):
        return None
    kept = [
        _nfc(word) if restores_word(original, word) else original
        for original, word in zip(typed, proposed, strict=True)
    ]
    restored = " ".join(kept)
    return restored if has_accents(restored) else None
