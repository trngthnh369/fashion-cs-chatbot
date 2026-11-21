"""Vietnamese text normalization: the only accent-stripping implementation.

Postgres ``unaccent`` is never used at query time: the indexer stores the folded
text produced here, and every query goes through the same functions, so index and
query can never disagree about a character.

- ``clean``: NFC, lower case, collapsed whitespace, accents kept (embedding input).
- ``fold``: ``clean`` plus accent stripping with an explicit ``đ -> d`` and every
  non-alphanumeric run (punctuation, emoji) collapsed to a space (lexical input).
- ``QueryText``: what retrieval needs from one query: folded tokens with teencode
  expansions added alongside the originals, the embedding input and the structured
  constraints (sizes, negation, codes) that retrieval must never decide alone.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import yaml

# Bump when a folding or tokenizing rule changes. It is part of the embedding
# generation fingerprint, so a bump also needs a new generation migration (the
# migration holds the fingerprint as a literal) and a refreshed embedding cache.
NORMALIZER_VERSION = "vi-norm-1"

_COMBINING = re.compile("[\u0300-\u036f]")
_NON_WORD = re.compile(r"[^0-9a-z]+")
_SPACES = re.compile(r"\s+")

# Folded tokens that negate the request ("không", "chưa", "chẳng" and teencode).
NEGATIONS = frozenset(
    {"khong", "ko", "k", "kh", "hok", "hong", "hem", "khum", "chua", "chang"}
)
# Folded function words left out of lexical queries and match statistics.
# Negation words are among them: negation is a constraint, never a match.
_STOPWORD_TEXT = """
a ad ah ak anh ban bi cai cha chi cho chu co con cua da dang de di do duoc em gi
ha hay hoac khi khong la lai len luon ma minh muon nao nay neu nha nhe nhi nhieu
nhu oi ra rang roi sao se shop thi the theo thoi toi tu va vao vay ve voi vs xin
ko k dc hok hong j v z r e c ah a o u
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())
SIZES = ("XXL", "XL", "XS", "S", "M", "L")
# "size M", "sz 30", "cỡ L", on lower-cased text with accents kept: folded "co"
# would also match "có" (has) and "cổ" (collar), so only "cỡ" counts.
_SIZE_WORD = re.compile(
    r"(?<!\w)(?:size|sz|sai|cỡ)\s+(xxl|xl|xs|s|m|l|2[89]|3[0-6])(?!\w)"
)
# Glued forms ("sizeM", "sz30") on the raw text, with an upper-case letter size
# so that the word "sizes" is not read as size S.
_SIZE_GLUED = re.compile(r"(?<!\w)(?i:size|sz)(XXL|XL|XS|S|M|L|2[89]|3[0-6])(?!\w)")
_BARE_SIZE = re.compile(r"(?<![0-9A-Za-z])(XXL|XL|XS)(?![0-9A-Za-z])")
_STYLE_CODE = re.compile(r"(?<![0-9A-Za-z])([A-Za-z]{2})\s?-?(\d{3})(?![0-9])")
_ORDER_ID = re.compile(r"(?<![0-9A-Za-z])LS\s?-?\s?(\d{5})(?![0-9])", re.IGNORECASE)


def clean(text: str) -> str:
    """NFC, lower case and single spaces; accents and punctuation are kept."""
    return _SPACES.sub(" ", unicodedata.normalize("NFC", text).lower()).strip()


def fold(text: str) -> str:
    """Accent-free, punctuation-free form used for every lexical comparison.

    "TP. Hồ Chí Minh" and "tp ho chi minh" fold to the same string. NFD alone
    leaves "đ" untouched, hence the explicit mapping before decomposing.
    """
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    stripped = _COMBINING.sub("", unicodedata.normalize("NFD", lowered))
    return _NON_WORD.sub(" ", stripped).strip()


def unaccent(text: str) -> str:
    """Accents stripped (``đ -> d``), case and punctuation kept.

    How people type without a Vietnamese keyboard; also the text both sides of the
    unaccented dense comparison are embedded from.
    """
    mapped = unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")
    stripped = _COMBINING.sub("", unicodedata.normalize("NFD", mapped))
    return unicodedata.normalize("NFC", stripped)


def has_accents(text: str) -> bool:
    """Whether ``text`` carries any Vietnamese diacritic (or ``đ``)."""
    return unaccent(text) != unicodedata.normalize("NFC", text)


def tokens(text: str) -> list[str]:
    """Folded word tokens."""
    return fold(text).split()


# A folded Vietnamese syllable: optional onset, one to three vowels, optional
# final consonant. English words rarely fit ("return", "free", "delivery").
_VN_SYLLABLE = re.compile(
    r"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
    r"[aeiouy]{1,3}(?:ch|ng|nh|[cmnpt])?"
)
# Loanwords Vietnamese customers type in Latin spelling; they say nothing about
# the language of the message.
LOANWORDS = frozenset(
    {
        "bill",
        "blazer",
        "check",
        "cotton",
        "denim",
        "email",
        "fanpage",
        "form",
        "freeship",
        "hello",
        "hi",
        "hotline",
        "inbox",
        "jean",
        "jeans",
        "link",
        "mail",
        "ok",
        "okay",
        "oke",
        "online",
        "order",
        "outfit",
        "oversize",
        "polo",
        "sale",
        "set",
        "ship",
        "shipper",
        "shop",
        "size",
        "slim",
        "style",
        "sz",
        "top",
        "trendy",
        "unisex",
        "voucher",
        "web",
        "website",
    }
)


def foreign_share(text: str, neutral: frozenset[str] = frozenset()) -> float:
    """Share of words that cannot be a Vietnamese syllable, ignoring loanwords,
    words of two letters or fewer and ``neutral`` (e.g. teencode keys)."""
    words = [
        t
        for t in tokens(text)
        if t.isalpha() and len(t) > 2 and t not in LOANWORDS and t not in neutral
    ]
    if not words:
        return 0.0
    return sum(1 for w in words if not _VN_SYLLABLE.fullmatch(w)) / len(words)


def lexical_terms(folded: list[str] | tuple[str, ...]) -> list[str]:
    """Syllables plus adjacent-syllable bigrams (``tra hang`` -> ``trahang``).

    Vietnamese words span several syllables; a bigram matches the phrase, which
    syllables alone cannot. Pairs of two function words are left out.
    """
    bigrams = [
        a + b for a, b in pairwise(folded) if not (a in STOPWORDS and b in STOPWORDS)
    ]
    return list(folded) + bigrams


@dataclass(frozen=True, slots=True)
class Teencode:
    """Query-only abbreviations, keyed by folded token, expanded to accented text."""

    entries: Mapping[str, str]

    def expansions(self, folded_tokens: Sequence[str]) -> list[str]:
        """Accented expansions of the abbreviations found, in query order."""
        seen: list[str] = []
        for token in folded_tokens:
            expansion = self.entries.get(token)
            if expansion is not None and expansion not in seen:
                seen.append(expansion)
        return seen


def load_teencode(path: Path) -> Teencode:
    """Load ``knowledge/teencode.yaml``; a malformed file fails loudly."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a non-empty mapping")
    entries: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value:
            raise ValueError(f"{path}: {key!r} must map to a non-empty string")
        folded = fold(key)
        if folded != key or " " in folded:
            raise ValueError(f"{path}: key {key!r} must be one folded token")
        entries[key] = clean(value)
    return Teencode(entries)


@dataclass(frozen=True, slots=True)
class Constraints:
    """Facts retrieval must not decide: they become filters or questions."""

    sizes: tuple[str, ...] = ()
    negated: bool = False
    style_codes: tuple[str, ...] = ()
    order_ids: tuple[str, ...] = ()


def _sizes(text: str) -> tuple[str, ...]:
    found = [m.group(1).upper() for m in _SIZE_WORD.finditer(clean(text))]
    found += [m.group(1) for m in _SIZE_GLUED.finditer(text)]
    found += [m.group(1) for m in _BARE_SIZE.finditer(text)]
    return tuple(dict.fromkeys(found))


def extract_constraints(text: str, known_codes: frozenset[str]) -> Constraints:
    """Sizes, negation, known style codes and order ids named in ``text``."""
    folded_tokens = tokens(text)
    codes = [
        f"{m.group(1).upper()}{m.group(2)}"
        for m in _STYLE_CODE.finditer(text)
        if f"{m.group(1).upper()}{m.group(2)}" in known_codes
    ]
    orders = [f"LS-{m.group(1)}" for m in _ORDER_ID.finditer(text)]
    return Constraints(
        sizes=_sizes(text),
        negated=any(t in NEGATIONS for t in folded_tokens),
        style_codes=tuple(dict.fromkeys(codes)),
        order_ids=tuple(dict.fromkeys(orders)),
    )


@dataclass(frozen=True, slots=True)
class QueryText:
    raw: str
    folded_tokens: tuple[str, ...]  # originals first, then expansion tokens
    embedding_input: str
    constraints: Constraints


def prepare_query(
    text: str, teencode: Teencode, known_codes: frozenset[str] = frozenset()
) -> QueryText:
    """Everything retrieval needs from one query, deterministically."""
    original = tokens(text)
    expansions = teencode.expansions(original)
    extra = [t for e in expansions for t in tokens(e) if t not in original]
    embedding_input = clean(text)
    if expansions:
        embedding_input = f"{embedding_input} ({', '.join(expansions)})"
    return QueryText(
        raw=text,
        folded_tokens=tuple(original + list(dict.fromkeys(extra))),
        embedding_input=embedding_input,
        constraints=extract_constraints(text, known_codes),
    )
