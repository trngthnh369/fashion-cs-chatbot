"""Vietnamese syllable shape and the one-edit typo repair (2026-12-05).

The understanding call may also fix one mistyped word of an accented message
("đợưc" -> "được"); code decides whether the fix survives. A fix is kept only when:

- the typed word is NOT a well-formed Vietnamese syllable (nor a loanword, a
  teencode key, or a word with digits), so a word the customer spelled correctly
  can never be replaced, whatever the model proposes;
- the fix IS a well-formed syllable (or a loanword);
- the two are exactly one edit apart on lower-cased NFC characters: two adjacent
  characters swapped, or one character added, dropped or changed;
- the case of the first letter and the punctuation around the word are unchanged;
- a typed word of plain ASCII letters may only have two adjacent letters swapped:
  such a word is as likely to be a correct foreign word ("tag", "alo") as a
  Vietnamese typo, and a swap of a real word rarely lands on another real word,
  where a changed letter often does ("tag" -> "tai").

Words in ``FOREIGN_WORDS`` (the shop's English and brand vocabulary, gathered from
the knowledge base and the dev split, never the test split), sizes and codes in
capitals, and words of one or two letters are never repaired.

The shape check works on NFC letters, so the vowel shapes (ă â ê ô ơ ư) and the
single tone mark are part of it: an onset, then a rhyme from the closed list of
Vietnamese rhymes below, with at most one tone, on letters of the alphabet only.
The folded check in ``knowledge.normalize`` is looser on purpose (it only guesses
the language) and is part of the index ``pipeline_version``, so this one lives
here.
"""

from __future__ import annotations

import re
import unicodedata
from functools import cache

from fashioncs.knowledge.normalize import LOANWORDS

_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}
_EDGES = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)

# Foreign words the shop and its customers use that are not Vietnamese syllables;
# ``normalize.LOANWORDS`` holds the rest.
FOREIGN_WORDS = frozenset(
    [
        "alo",
        "bank",
        "black",
        "book",
        "canvas",
        "chart",
        "coin",
        "flan",
        "free",
        "friday",
        "gym",
        "internet",
        "linen",
        "logo",
        "mangto",
        "navy",
        "noel",
        "page",
        "refund",
        "showroom",
        "studio",
        "tag",
        "tote",
        "wrap",
    ]
)

# Onsets, longest first so "ngh" is tried before "ng" and "n".
_ONSETS = (
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
    "",
)  # fmt: skip

# Every Vietnamese rhyme (medial + nucleus + final), tone removed.
_RHYMES = frozenset(
    [
        "a",
        "ac",
        "ach",
        "ai",
        "am",
        "an",
        "ang",
        "anh",
        "ao",
        "ap",
        "at",
        "au",
        "ay",
        "ăc",
        "ăm",
        "ăn",
        "ăng",
        "ăp",
        "ăt",
        "âc",
        "âm",
        "ân",
        "âng",
        "âp",
        "ât",
        "âu",
        "ây",
        "e",
        "ec",
        "em",
        "en",
        "eng",
        "eo",
        "ep",
        "et",
        "ê",
        "êch",
        "êm",
        "ên",
        "ênh",
        "êp",
        "êt",
        "êu",
        "i",
        "ia",
        "ich",
        "im",
        "in",
        "inh",
        "ip",
        "it",
        "iu",
        "iêc",
        "iêm",
        "iên",
        "iêng",
        "iêp",
        "iêt",
        "iêu",
        "o",
        "oc",
        "oi",
        "om",
        "on",
        "ong",
        "op",
        "ot",
        "ooc",
        "oong",
        "ô",
        "ôc",
        "ôi",
        "ôm",
        "ôn",
        "ông",
        "ôp",
        "ôt",
        "ơ",
        "ơi",
        "ơm",
        "ơn",
        "ơp",
        "ơt",
        "u",
        "ua",
        "uc",
        "ui",
        "um",
        "un",
        "ung",
        "up",
        "ut",
        "uôc",
        "uôi",
        "uôm",
        "uôn",
        "uông",
        "uôt",
        "ư",
        "ưa",
        "ưc",
        "ưi",
        "ưm",
        "ưn",
        "ưng",
        "ưt",
        "ưu",
        "ươc",
        "ươi",
        "ươm",
        "ươn",
        "ương",
        "ươp",
        "ươt",
        "ươu",
        "y",
        "yêm",
        "yên",
        "yêng",
        "yêt",
        "yêu",
        "oa",
        "oac",
        "oach",
        "oai",
        "oam",
        "oan",
        "oang",
        "oanh",
        "oao",
        "oap",
        "oat",
        "oay",
        "oăc",
        "oăm",
        "oăn",
        "oăng",
        "oăt",
        "oe",
        "oen",
        "oeo",
        "oet",
        "uâ",
        "uân",
        "uâng",
        "uât",
        "uây",
        "uê",
        "uêch",
        "uênh",
        "uêu",
        "uơ",
        "uy",
        "uya",
        "uych",
        "uyên",
        "uyêt",
        "uyn",
        "uynh",
        "uyp",
        "uyt",
        "uyu",
    ]
)

# Spelling rules the alphabet enforces: k, gh and ngh only before i, e, ê, y;
# c, g and ng never before them ("gi" is its own onset).
_FRONT = ("i", "e", "ê", "y")


def _strip_tone(word: str) -> tuple[str, int] | None:
    """The word without its tone mark and the number of tone marks, or None
    when a character is not a lower-case letter of the Vietnamese alphabet."""
    marks = 0
    out: list[str] = []
    for ch in unicodedata.normalize("NFD", word):
        if ch in _TONE_MARKS:
            marks += 1
        else:
            out.append(ch)
    base = unicodedata.normalize("NFC", "".join(out))
    if not all(c in "abcdđeghiklmnopqrstuvxyăâêôơư" for c in base):
        return None
    return base, marks


_MEDIAL = ("oa", "oă", "oe", "uâ", "uê", "uơ", "uy")


def _onset_fits(onset: str, rhyme: str) -> bool:
    front = rhyme.startswith(_FRONT)
    if onset in ("k", "gh", "ngh"):
        return front
    if onset in ("c", "g", "ng"):
        return not front
    if onset == "qu":
        # "qu" carries the medial itself: quá, quân, quyên, quê, quơ.
        return not rhyme.startswith(("o", "u"))
    if onset == "gi":
        # "giỏi" is gi + oi; "gì", "gìn", "giếng" drop the i of i, in, iêng.
        return not rhyme.startswith(("i", *_MEDIAL))
    return True


@cache
def is_syllable(word: str) -> bool:
    """Whether ``word`` (one word, no punctuation, any case) is a well-formed
    Vietnamese syllable with at most one tone mark."""
    stripped = _strip_tone(unicodedata.normalize("NFC", word).lower())
    if stripped is None:
        return False
    base, marks = stripped
    if marks > 1 or not base:
        return False
    for onset in _ONSETS:
        if not base.startswith(onset):
            continue
        rhyme = base[len(onset) :]
        if rhyme in _RHYMES and _onset_fits(onset, rhyme):
            return True
        if onset == "gi" and "i" + rhyme in _RHYMES:
            return True
        if onset == "qu" and rhyme.startswith("y") and "u" + rhyme in _RHYMES:
            return True  # quỳnh, quýt: the u of "qu" is the rhyme's medial
    return False


def is_known_word(word: str, extra: frozenset[str] = frozenset()) -> bool:
    """A syllable, a loanword, or a word in ``extra`` (e.g. teencode keys)."""
    low = unicodedata.normalize("NFC", word).lower()
    return low in LOANWORDS or low in FOREIGN_WORDS or low in extra or is_syllable(low)


def one_edit(a: str, b: str) -> bool:
    """Whether ``b`` is ``a`` with one adjacent swap, insertion, deletion or
    substitution (Damerau distance exactly 1)."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    if abs(la - lb) != 1:
        return False
    short, long_ = (a, b) if la < lb else (b, a)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1 :]


def repairable(typed: str, extra: frozenset[str] = frozenset()) -> bool:
    """Whether ``typed`` (punctuation allowed around it) may be repaired at all:
    a word of letters only that is not a known word."""
    match = _EDGES.match(unicodedata.normalize("NFC", typed))
    core = match.group(2) if match else ""
    return (
        len(core) > 2
        and core.isalpha()
        and not any(c.isupper() for c in core[1:])
        and not is_known_word(core, extra)
    )


def repairs_word(
    typed: str, proposed: str, extra: frozenset[str] = frozenset()
) -> bool:
    """Whether ``proposed`` is an accepted one-edit repair of ``typed``."""
    t = _EDGES.match(unicodedata.normalize("NFC", typed))
    p = _EDGES.match(unicodedata.normalize("NFC", proposed))
    if t is None or p is None:
        return False
    t_pre, t_core, t_suf = t.groups()
    p_pre, p_core, p_suf = p.groups()
    if (t_pre, t_suf) != (p_pre, p_suf) or not t_core or not p_core:
        return False
    if not repairable(t_core, extra) or not p_core.isalpha():
        return False
    if t_core[0].isupper() != p_core[0].isupper():
        return False
    if any(c.isupper() for c in p_core[1:]):
        return False  # re-case nothing: a repairable word has no later capital
    a, b = t_core.lower(), p_core.lower()
    if t_core.isascii() and len(a) != len(b):
        return False  # plain ASCII: an adjacent swap only (see the module doc)
    if t_core.isascii() and sum(x != y for x, y in zip(a, b, strict=True)) != 2:
        return False
    return is_known_word(p_core, extra) and one_edit(a, b)
