"""The retrieval query's normalization, accepted by code word by word.

Two rules live here. ``restore_accents`` and ``is_restoration`` accept diacritics
only. ``normalize_query`` and ``is_normalization`` (the Phase 4 understanding
step and the ports since 2026-11-22) also accept a teencode key replaced by its
``knowledge/teencode.yaml`` expansion and, in an accented message, a mistyped
word repaired by one edit (``knowledge.spelling``, 2026-12-05); see the section
at the end. The rest of this docstring describes the accent rule both share.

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
A teencode expansion keeps codes and order ids, and every key that expands to
"không" is in ``normalize.NEGATIONS``, so the negation is the same on both forms
(a unit test holds the table to this).

This module builds on ``knowledge.normalize`` (the only normalizer) and is kept out
of it on purpose: the normalizer's source is part of the index ``pipeline_version``.
"""

from __future__ import annotations

import re
import unicodedata
from functools import cache

from fashioncs.knowledge.normalize import Teencode, has_accents, load_teencode, unaccent
from fashioncs.knowledge.spelling import repairs_word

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


# --- normalization: accents restored and teencode expanded (2026-11-22) -----------
#
# The understanding step now owns both normalizations of the retrieval query, so
# its proposal may also replace a teencode abbreviation in place ("ko" -> "không").
# Code pairs the proposal with the typed words, in order, and accepts per typed
# word only: the word itself, the word plus Vietnamese diacritics, or, for a word
# that is a key of ``knowledge/teencode.yaml`` typed without accents, exactly that
# key's table expansion (punctuation around it kept). Nothing else can enter, so
# product names, sizes, numbers, product codes and order ids keep their typed form
# (diacritics aside); a proposed word that fits none of these falls back to the
# typed word. The model only chooses between the readings code allows: "hong" may
# be "không" (the table) or "hông" (the hip, a restoration). Code never expands an
# abbreviation on its own.
#
# Typo repair (2026-12-05): in an accented message, a typed word that is not a
# Vietnamese syllable, a loanword or a teencode key may also be replaced by a
# proposal one edit away that is one (``knowledge.spelling.repairs_word``). A
# correct word never qualifies, so the model cannot replace it. Unlike the other
# readings, a repair does not fold to the customer's own token: a repaired
# "kohng" gains the negation "không" the raw text lacks, and the retriever then
# sees the raw and normalized negations differ and asks to clarify
# (``Retriever.retrieve``), which is the intended, conservative outcome. Repair
# is off for unaccented messages: it would compose with accent restoration, and
# no golden variant measures that.

_EDGES = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)
_DIGITS = re.compile(r"\d+")
_UNPAIRED = 10**6  # cost of a proposal that cannot be paired at all
# Longer messages are not normalized (retrieval keeps the typed text): the ports
# cap queries at 300 characters, and the pairing recurses once per typed word.
MAX_ALIGN_WORDS = 150
# Keys that read as a unit after a number ("500 k" = 500 nghìn), never expanded there;
# "8 r" is still "8 rồi" and "500 tr" is "500 triệu".
UNITS_AFTER_NUMBER = frozenset({"k"})


def _expansion(word: str, teencode: Teencode) -> str | None:
    """The table text that may replace ``word`` (its punctuation kept), or None."""
    match = _EDGES.match(word)
    if match is None:
        return None
    prefix, core, suffix = match.groups()
    key = core.lower()
    if not core.isascii() or not core.isalpha() or key not in teencode.entries:
        return None
    return f"{prefix}{teencode.entries[key]}{suffix}"


def _same_text(a: str, b: str) -> bool:
    return _nfc(a).casefold() == _nfc(b).casefold()


def align(
    typed: str, proposal: str, teencode: Teencode
) -> list[tuple[str, str]] | None:
    """``(typed word, accepted text)`` pairs, or None when the words cannot pair.

    Fewest rejected words first; a rejected word keeps its typed form. An accepted
    text is the typed word, its restoration, its teencode expansion, or (accented
    text only) its one-edit typo repair.
    """
    words, proposed = _nfc(typed).split(), proposal.split()
    m, n = len(words), len(proposed)
    keys = frozenset(teencode.entries) if has_accents(typed) else None
    if max(m, n) > MAX_ALIGN_WORDS:
        return None
    # "k" right after a number is a unit, not "không": "500 k" is a price.
    spans = [
        None
        if i and words[i - 1].isdigit() and w.lower() in UNITS_AFTER_NUMBER
        else _expansion(w, teencode)
        for i, w in enumerate(words)
    ]

    @cache
    def best(i: int, j: int) -> tuple[int, tuple[tuple[str, str], ...]]:
        if i == m:
            return (0, ()) if j == n else (_UNPAIRED, ())
        options: list[tuple[int, tuple[tuple[str, str], ...]]] = []
        word = words[i]
        span = spans[i]
        if span is not None:
            k = len(span.split())
            if j + k <= n and _same_text(" ".join(proposed[j : j + k]), span):
                cost, rest = best(i + 1, j + k)
                # The table's own text: the proposal only had to match it.
                options.append((cost, ((word, span), *rest)))
        if j < n:
            p = proposed[j]
            cost, rest = best(i + 1, j + 1)
            if (
                p == word
                or restores_word(word, p)
                or (keys is not None and repairs_word(word, p, keys))
            ):
                options.append((cost, ((word, _nfc(p)), *rest)))
            options.append((cost + 1, ((word, word), *rest)))
        if not options:
            return (_UNPAIRED, ())
        return min(options, key=lambda o: o[0])

    cost, pairs = best(0, 0)
    best.cache_clear()
    return list(pairs) if cost < _UNPAIRED else None


def _keeps_numbers_and_codes(typed: str, normalized: str) -> bool:
    """Digits and digit-bearing tokens (codes, order ids, sizes) are unchanged,
    diacritics aside ("3ngay" may become "3ngày")."""
    coded = [unaccent(w) for w in _nfc(typed).split() if _DIGITS.search(w)]
    kept = [unaccent(w) for w in _nfc(normalized).split() if _DIGITS.search(w)]
    return _DIGITS.findall(typed) == _DIGITS.findall(normalized) and coded == kept


def normalize_query(
    raw: str,
    candidate: str | None,
    teencode: Teencode,
    *,
    restoration_required: bool = False,
) -> str | None:
    """The accepted normalization of ``raw``, or None when nothing changes.

    ``restoration_required`` (unaccented text): at least one word that is not a
    teencode key must gain diacritics, so an English message that the query-mode
    check calls unaccented ("do you ship to me") is not rewritten into Vietnamese
    through its loanword keys.
    """
    if candidate is None:
        return None
    pairs = align(raw, candidate, teencode)
    if pairs is None:
        return None
    if restoration_required and not any(
        text != word and _expansion(word, teencode) is None for word, text in pairs
    ):
        return None
    normalized = " ".join(text for _, text in pairs)
    if normalized == _nfc(raw) or not _keeps_numbers_and_codes(raw, normalized):
        return None
    return normalized


def is_normalization(
    typed: str, normalized: str, teencode: Teencode | None = None
) -> bool:
    """Whether ``normalized`` pairs with ``typed`` with no word rejected.

    The ports validate ``restored_query`` with this, so the rule holds for every
    caller, a model-driven tool loop included. ``teencode`` defaults to the
    configured table.
    """
    table = teencode if teencode is not None else default_teencode()
    pairs = align(typed, normalized, table)
    # A rejected word would put the typed word where the proposal has another.
    accepted = pairs is not None and _same_text(
        " ".join(t for _, t in pairs), " ".join(normalized.split())
    )
    return accepted and _keeps_numbers_and_codes(typed, normalized)


@cache
def default_teencode() -> Teencode:
    """The configured ``teencode.yaml`` (read once per process)."""
    from fashioncs.config import get_settings

    return load_teencode(get_settings().knowledge_dir / "teencode.yaml")
