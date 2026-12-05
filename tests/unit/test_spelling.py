"""The one-edit typo repair: code accepts a fix only for a word that is not a word.

Calibrated on the knowledge base and the dev split only; the test split is never
read here.
"""

from __future__ import annotations

import unicodedata
from functools import cache
from pathlib import Path

import pytest
from pydantic import ValidationError

from engine_support import output
from fashioncs.engine.understanding import Intent, understand
from fashioncs.eval.context import EvalContext, load_context
from fashioncs.eval.rerank_bakeoff import corpus_of
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.restore import is_normalization, normalize_query
from fashioncs.knowledge.spelling import (
    is_syllable,
    one_edit,
    repairable,
    repairs_word,
)
from fashioncs.llm.fake import FakeLLM

ROOT = Path(__file__).resolve().parents[2]
TEENCODE = load_teencode(ROOT / "knowledge" / "teencode.yaml")
# Words the dev queries were authored with as typos; they may be repaired.
AUTHORED_TYPOS = {"wrapp", "cavnas"}
# Dev typo variants whose original the rule refuses, and why: "aLnh" moved the
# capital letter; "choà" is itself a well-formed syllable (old tone placement).
REFUSED_DEV_TYPOS = {("aLnh", "Lanh"), ("choà", "chào")}

_BASE = "abcdđeghiklmnopqrstuvxyăâêôơư"
_TONES = ("", "̀", "́", "̃", "̉", "̣")
LETTERS = sorted(
    {unicodedata.normalize("NFC", c + t) for c in _BASE for t in _TONES} | set(_BASE)
)


@cache
def _context() -> EvalContext:
    return load_context(ROOT)


def _teencode_keys() -> frozenset[str]:
    return frozenset(_context().teencode.entries)


@cache
def _correct_words() -> frozenset[str]:
    """Every word of the knowledge base and of the dev accented queries."""
    ctx = _context()
    words: set[str] = set()
    for doc in corpus_of(ctx).accented:
        words.update(doc.split())
    for item in ctx.golden.split("dev"):
        words.update(item.variants["accented"].split())
    return frozenset(
        w for w in words if w.strip(",.?!:;()\"'").lower() not in AUTHORED_TYPOS
    )


def _neighbours(word: str) -> set[str]:
    """Every one-edit neighbour of ``word`` over the Vietnamese letters."""
    out: set[str] = set()
    for i in range(len(word) + 1):
        for c in LETTERS:
            out.add(word[:i] + c + word[i:])
        if i < len(word):
            out.add(word[:i] + word[i + 1 :])
            for c in LETTERS:
                out.add(word[:i] + c + word[i + 1 :])
        if i < len(word) - 1:
            out.add(word[:i] + word[i + 1] + word[i] + word[i + 2 :])
    out.discard(word)
    return out


def test_no_correct_word_of_the_knowledge_base_or_dev_is_repairable() -> None:
    keys = _teencode_keys()
    assert [w for w in sorted(_correct_words()) if repairable(w, keys)] == []


def test_no_correct_word_accepts_any_one_edit_neighbour() -> None:
    # The adversarial check: whatever the model proposes one edit away from a
    # correct word, code keeps the word.
    keys = _teencode_keys()
    accepted = [
        (w, n)
        for w in sorted(_correct_words())
        for n in _neighbours(unicodedata.normalize("NFC", w))
        if repairs_word(w, n, keys)
    ]
    assert accepted == []


def test_every_dev_typo_variant_accepts_its_accented_original_but_two() -> None:
    keys = _teencode_keys()
    refused: set[tuple[str, str]] = set()
    changed = 0
    for item in _context().golden.split("dev"):
        accented = item.variants["accented"].split(" ")
        typo = item.variants["typo"].split(" ")
        diff = [k for k in range(len(accented)) if accented[k] != typo[k]]
        if not diff:
            continue
        changed += 1
        (k,) = diff
        if not repairs_word(typo[k], accented[k], keys):
            refused.add((typo[k], accented[k]))
    assert changed > 300
    assert refused == REFUSED_DEV_TYPOS


# Attested syllables chosen to cover the rare rhymes and onsets, names included,
# independent of the knowledge base and the golden set.
ATTESTED = [
    "được",
    "nguyễn",
    "giếng",
    "gì",
    "gìn",
    "giỏi",
    "giữ",
    "quyển",
    "quyết",
    "quỳnh",
    "Quỳnh",
    "quýt",
    "quỵt",
    "huỳnh",
    "khuyến",
    "khuya",
    "khuỷu",
    "tuần",
    "xoăn",
    "thuở",
    "oản",
    "ạ",
    "ngoằn",
    "ngoằng",
    "hoặc",
    "khoẻ",
    "khỏe",
    "xoè",
    "loét",
    "ngoéo",
    "nguều",
    "yểng",
    "yêu",
    "yến",
    "uống",
    "ươm",
    "hươu",
    "khướu",
    "chuyện",
    "truyền",
    "thuyết",
    "huých",
    "huynh",
    "tuýp",
    "quênh",
    "khuếch",
    "thuê",
    "Khuê",
    "thuỷ",
    "thủy",
    "kìa",
    "kẻ",
    "ghế",
    "nghĩ",
    "nghiêng",
    "gạch",
    "ngọc",
    "ích",
    "ếch",
    "oách",
    "oạch",
    "boong",
    "xoong",
    "cooc",
    "Đổi",
    "Trường",
    "Thịnh",
]


@pytest.mark.parametrize("word", ATTESTED)
def test_attested_syllables_are_syllables(word: str) -> None:
    assert is_syllable(word)
    assert not repairable(word)


@pytest.mark.parametrize(
    "word",
    ["đợưc", "hnàg", "tềin", "kểiu", "ngưiờ", "thyấ", "trờưc", "cế", "ghà", "quu",
     "hànǵ", "shop", "a1"],
)  # fmt: skip
def test_malformed_words_are_not_syllables(word: str) -> None:
    assert not is_syllable(word)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("abcd", "abdc", True),
        ("abcd", "abd", True),
        ("abcd", "abxcd", True),
        ("abcd", "abxd", True),
        ("abcd", "badc", False),
        ("abcd", "abcd", False),
        ("abcd", "ab", False),
    ],
)
def test_one_edit_is_damerau_distance_one(a: str, b: str, expected: bool) -> None:
    assert one_edit(a, b) is expected


def test_a_mistyped_word_is_repaired_with_its_punctuation_and_case() -> None:
    assert repairs_word("đợưc,", "được,")
    assert repairs_word("Tềin", "Tiền")
    assert not repairs_word("đợưc,", "được")
    assert not repairs_word("Tềin", "tiền")
    assert not repairs_word("Đợưc", "ĐƯỢc")  # re-cased past the first letter


def test_a_repair_must_be_one_edit_to_a_well_formed_word() -> None:
    assert not repairs_word("đợưc", "đúng")  # many edits
    assert not repairs_word("hnàg", "hnàng")  # one edit, still malformed


def test_a_plain_ascii_word_may_only_have_two_letters_swapped() -> None:
    assert repairs_word("oxng", "xong")
    assert repairs_word("hsop", "shop")
    assert not repairs_word("xonh", "xong")  # a changed letter
    assert not repairs_word("xongg", "xong")  # a dropped letter


def test_codes_sizes_and_short_words_are_never_repaired() -> None:
    assert not repairable("XSL")
    assert not repairable("SM12")
    assert not repairable("xz")
    assert not repairable("Studio")  # foreign vocabulary


def test_a_foreign_word_may_be_the_repair() -> None:
    assert repairs_word("Studoi", "Studio")


# --- the repair inside the normalization (``knowledge.restore``) -----------------

TYPED = "hàng sale có đợưc đổi không shop"
FIXED = "hàng sale có được đổi không shop"


def test_an_accented_message_gets_its_typo_repaired() -> None:
    assert normalize_query(TYPED, FIXED, TEENCODE) == FIXED
    assert is_normalization(TYPED, FIXED, TEENCODE)


def test_a_repair_cannot_replace_a_correct_word_of_the_message() -> None:
    # "đổi" -> "đội" is one edit to a real word, but "đổi" is a word already.
    proposal = "hàng sale có được đội không shop"
    assert normalize_query(TYPED, proposal, TEENCODE) == FIXED
    assert not is_normalization(TYPED, proposal, TEENCODE)


def test_an_unaccented_message_is_never_repaired() -> None:
    typed = "hnag sale co dc doi ko"
    assert normalize_query(typed, "hàng sale có được đổi không", TEENCODE) == (
        "hnag sale có được đổi không"
    )


def test_the_port_accepts_a_repair_and_refuses_a_rewrite() -> None:
    from fashioncs.tools.ports import PolicyQuery

    assert PolicyQuery(query=TYPED, restored_query=FIXED).restored_query == FIXED
    with pytest.raises(ValidationError):
        PolicyQuery(query=TYPED, restored_query="hàng sale có được hoàn không shop")


async def test_understanding_repairs_a_typo_in_an_accented_message() -> None:
    llm = FakeLLM(script=[output((Intent.POLICY_FAQ, 0.9), normalized_query=FIXED)])

    reading = await understand(llm, TYPED, teencode=TEENCODE)

    assert reading.text == TYPED
    assert reading.restored == FIXED


async def test_understanding_leaves_a_correct_accented_message_alone() -> None:
    typed = "hàng sale có được đổi không shop"
    proposal = "hàng sale có được đội không shop"
    llm = FakeLLM(script=[output((Intent.POLICY_FAQ, 0.9), normalized_query=proposal)])

    reading = await understand(llm, typed, teencode=TEENCODE)

    assert reading.restored is None


async def test_a_brand_word_alone_changes_nothing() -> None:
    # A brand word is "not a word" to the shape check, so the message goes through
    # normalization; a proposal equal to the message, or one that rewrites the
    # brand, still leaves nothing to embed.
    typed = "áo hoodie Zara còn size M không"
    assert normalize_query(typed, typed, TEENCODE) is None
    assert normalize_query(typed, "áo hoodie Zare còn size M không", TEENCODE) is None
