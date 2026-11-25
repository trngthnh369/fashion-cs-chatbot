"""Deterministic writing-style transforms for the simulated customer (Phase 7.5).

The simulated customer writes plain text; these transforms then apply the
scenario's writing style on top, so a style variant is reproducible: the same
(scenario, run, turn) always gives the same text. The random source is seeded
from a SHA-256 digest of those ids, never from ``hash()`` (salted per process).

Knobs (``eval.scenarios.WritingStyle``), each a per-word or per-message chance:

- ``no_accent_p``: a word loses its diacritics ("áo khoác" -> "ao khoac");
- ``teencode_p``: a phrase the bot's own teencode table expands is written as
  its abbreviation ("không" -> "ko"). This inverts the bot's table, so it
  measures the abbreviations the bot knows, never unknown ones;
- ``typo_p``: two adjacent letters of a word of four or more letters swap;
- ``burst_p``: the message is sent as two messages, split between words.

``english_p`` and ``address_form`` are not transforms: they go to the simulated
customer's prompt (it writes English, or addresses the shop as "chị", itself).

Protected spans (the hidden facts the text reveals: an order id, a phone tail,
a size, a height) are never changed, so a fact the customer gave is still the
fact the bot reads, and ``revealed`` is derived from the text actually sent.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fashioncs.eval.scenarios import WritingStyle
from fashioncs.knowledge.normalize import Teencode, unaccent

TYPO_MIN_LETTERS = 4


def seeded(*parts: str) -> random.Random:
    """A random source fixed by ``parts`` (scenario id, run, turn, ...)."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))  # noqa: S311 - not a secret


@dataclass(frozen=True, slots=True)
class _Piece:
    text: str
    protected: bool


def _pieces(text: str, protect: Sequence[str]) -> list[_Piece]:
    """``text`` cut into protected values (whole words) and the rest."""
    spans: list[tuple[int, int]] = []
    for value in protect:
        if not value:
            continue
        pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            spans.append(m.span())
    spans.sort()
    out: list[_Piece] = []
    at = 0
    for start, end in spans:
        if start < at:
            continue
        if start > at:
            out.append(_Piece(text[at:start], False))
        out.append(_Piece(text[start:end], True))
        at = end
    if at < len(text):
        out.append(_Piece(text[at:], False))
    return out


def _abbreviations(teencode: Teencode) -> list[tuple[str, str]]:
    """(expansion, abbreviation) pairs, longest expansion first; one
    abbreviation per expansion (the first in the table: deterministic)."""
    chosen: dict[str, str] = {}
    for key, expansion in teencode.entries.items():
        chosen.setdefault(unicodedata.normalize("NFC", expansion), key)
    return sorted(chosen.items(), key=lambda kv: (-len(kv[0]), kv[0]))


def _teencode(
    text: str, pairs: Sequence[tuple[str, str]], p: float, rng: random.Random
) -> str:
    for expansion, short in pairs:
        pattern = re.compile(
            r"(?<!\w)" + re.escape(expansion) + r"(?!\w)", re.IGNORECASE
        )

        def swap(m: re.Match[str], short: str = short) -> str:
            return short if rng.random() < p else m.group()

        text = pattern.sub(swap, text)
    return text


def _words(text: str, style: WritingStyle, rng: random.Random) -> str:
    def word(m: re.Match[str]) -> str:
        w = m.group()
        if style.no_accent_p and rng.random() < style.no_accent_p:
            w = unaccent(w)
        if (
            style.typo_p
            and len(w) >= TYPO_MIN_LETTERS
            and w.isalpha()
            and rng.random() < style.typo_p
        ):
            i = rng.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        return w

    return re.sub(r"\w+", word, text)


def transform(
    text: str,
    style: WritingStyle,
    rng: random.Random,
    teencode: Teencode,
    protect: Sequence[str] = (),
) -> list[str]:
    """The messages the customer sends for ``text`` in ``style`` (one, or two
    for a burst); protected values come through unchanged."""
    text = unicodedata.normalize("NFC", text)
    pairs = _abbreviations(teencode)
    out: list[str] = []
    for piece in _pieces(text, protect):
        if piece.protected:
            out.append(piece.text)
            continue
        changed = piece.text
        if style.teencode_p:
            changed = _teencode(changed, pairs, style.teencode_p, rng)
        out.append(_words(changed, style, rng))
    message = "".join(out)
    if style.burst_p and rng.random() < style.burst_p:
        return _burst(message, protect, rng)
    return [message]


def _burst(message: str, protect: Sequence[str], rng: random.Random) -> list[str]:
    """Two messages, split at a space outside every protected value."""
    inside = [
        range(m.start(), m.end())
        for value in protect
        if value
        for m in re.finditer(re.escape(value), message, flags=re.IGNORECASE)
    ]
    cuts = [
        i
        for i, ch in enumerate(message)
        if ch == " " and 0 < i < len(message) - 1 and not any(i in r for r in inside)
    ]
    if not cuts:
        return [message]
    cut = cuts[rng.randrange(len(cuts))]
    return [message[:cut], message[cut + 1 :]]


def changes(
    style: WritingStyle,
    text: str,
    teencode: Teencode,
    *seed: str,
    protect: Sequence[str] = (),
) -> bool:
    """Whether ``style`` changes ``text`` at all for this seed, with the same
    protected spans as the run (a variant whose opening its transform leaves
    unchanged is not a variant)."""
    return transform(text, style, seeded(*seed), teencode, protect) != [text]


# The style variants of the coverage set (``eval/families``). No burst: the
# in-process runner answers each message of a burst, so bursts are measured on
# the HTTP path only (``eval/latency_protocol.yaml``, its burst schedules).
STYLES: Mapping[str, WritingStyle] = {
    "plain": WritingStyle(),
    "no_accent": WritingStyle(no_accent_p=0.9),
    "teencode": WritingStyle(teencode_p=0.8, no_accent_p=0.4),
    "typo": WritingStyle(typo_p=0.35),
    "english": WritingStyle(english_p=1.0),
}
