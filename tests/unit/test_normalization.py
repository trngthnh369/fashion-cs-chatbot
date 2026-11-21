"""The normalized retrieval query: accents restored and teencode expanded, by rule.

The understanding step proposes it (scripted with ``FakeLLM`` here); code accepts a
word only as typed, with diacritics added, or as its ``teencode.yaml`` expansion.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from engine_support import output
from fashioncs.engine.understanding import Intent, understand
from fashioncs.eval.context import load_context
from fashioncs.knowledge.normalize import extract_constraints, load_teencode
from fashioncs.knowledge.restore import (
    MAX_ALIGN_WORDS,
    align,
    is_normalization,
    normalize_query,
)
from fashioncs.llm.fake import FakeLLM
from fashioncs.tools.ports import PolicyQuery

ROOT = Path(__file__).resolve().parents[2]
TEENCODE = load_teencode(ROOT / "knowledge" / "teencode.yaml")

# Teencode variants from the dev golden set, with the normalization the model
# should propose.
GOLDEN = [
    (
        "shop có chương trình free ship ko, áp dụng từ bn tiền",
        "shop có chương trình free giao hàng không, áp dụng từ bao nhiêu tiền",
    ),
    (
        "mua online bên mik thì trả tiền kiểu j dc z ạ",
        "mua online bên mình thì trả tiền kiểu gì được vậy ạ",
    ),
    (
        "anh tính lấy luôn mấy áo blazer vs áo khoác cho cả nhóm, tổng chắc tầm 6 "
        "triệu, z trả tiền mặt lúc shipper tới dc ko em",
        "anh tính lấy luôn mấy áo blazer với áo khoác cho cả nhóm, tổng chắc tầm 6 "
        "triệu, vậy trả tiền mặt lúc shipper tới được không em",
    ),
]


@pytest.mark.parametrize(("typed", "normalized"), GOLDEN)
def test_a_golden_teencode_message_normalizes_in_place(
    typed: str, normalized: str
) -> None:
    assert normalize_query(typed, normalized, TEENCODE) == normalized
    assert is_normalization(typed, normalized, TEENCODE)


def test_every_golden_teencode_variant_accepts_its_accented_original() -> None:
    # The golden teencode variant is the accented query with phrases abbreviated,
    # so the accented query is exactly the normalization the model should give.
    items = load_context(ROOT).golden.items
    pairs = [(i.variants["teencode"], i.variants["accented"]) for i in items]
    changed = [(t, a) for t, a in pairs if t != a]
    refused = [
        t
        for t, a in changed
        if (normalize_query(t, a, TEENCODE) or "").casefold() != a.casefold()
    ]
    assert changed
    assert refused == []


def test_unaccented_teencode_gets_both_normalizations() -> None:
    assert (
        normalize_query("ao nay con size M ko", "áo này còn size M không", TEENCODE)
        == "áo này còn size M không"
    )


def test_a_changed_product_code_is_never_accepted() -> None:
    normalized = normalize_query(
        "PL003 con size M ko", "PL004 còn size M không", TEENCODE
    )
    assert normalized == "PL003 còn size M không"
    assert not is_normalization("PL003 con size M ko", "PL004 còn size M không")


def test_a_changed_number_is_never_accepted() -> None:
    assert normalize_query("tam 6 trieu dc ko", "tầm 7 triệu được không", TEENCODE) == (
        "tầm 6 triệu được không"
    )


def test_a_changed_product_name_falls_back_to_the_typed_word() -> None:
    assert normalize_query("ao blazer con ko", "áo vest còn không", TEENCODE) == (
        "áo blazer còn không"
    )


def test_an_expansion_off_the_table_is_refused_whole() -> None:
    # "ko" may only become "không"; a longer rewrite cannot pair with the words.
    assert normalize_query("con ko", "còn không có hàng", TEENCODE) is None


def test_an_accented_word_is_never_read_as_teencode() -> None:
    # "hông" (the hip) folds to the key "hong", but only unaccented keys expand.
    assert normalize_query("số đo hông", "số đo không", TEENCODE) is None


def test_the_model_chooses_between_the_allowed_readings() -> None:
    assert normalize_query("so do hong", "số đo hông", TEENCODE) == "số đo hông"
    assert normalize_query("hong co size", "không có size", TEENCODE) == (
        "không có size"
    )


def test_an_expansion_keeps_its_punctuation_and_pairs_with_its_word() -> None:
    pairs = align("free ship ko,", "free giao hàng không,", TEENCODE)
    assert pairs == [("free", "free"), ("ship", "giao hàng"), ("ko,", "không,")]


def test_the_port_accepts_a_normalization_and_refuses_a_rewrite() -> None:
    ok = PolicyQuery(
        query="hang sale co dc doi ko", restored_query="hàng sale có được đổi không"
    )
    assert ok.restored_query == "hàng sale có được đổi không"
    with pytest.raises(ValidationError):
        PolicyQuery(
            query="hang sale co dc doi ko", restored_query="hàng sale có được hoàn tiền"
        )


@pytest.mark.parametrize(("typed", "normalized"), GOLDEN[:2])
async def test_understanding_normalizes_a_golden_teencode_message(
    typed: str, normalized: str
) -> None:
    llm = FakeLLM(
        script=[output((Intent.POLICY_FAQ, 0.9), normalized_query=normalized)]
    )

    reading = await understand(llm, typed, teencode=TEENCODE)

    assert reading.text == typed  # the customer's own words stay for the transcript
    assert reading.restored == normalized


async def test_understanding_drops_a_rewrite_of_a_teencode_message() -> None:
    typed = "mua online bên mik thì trả tiền kiểu j dc z ạ"
    llm = FakeLLM(
        script=[
            output(
                (Intent.POLICY_FAQ, 0.9),
                normalized_query="thanh toán online như thế nào ạ",
            )
        ]
    )

    reading = await understand(llm, typed, teencode=TEENCODE)

    assert reading.restored is None
    assert "normalized_query" in reading.dropped


async def test_understanding_leaves_english_alone() -> None:
    llm = FakeLLM(
        script=[
            output((Intent.POLICY_FAQ, 0.9), normalized_query="trả hàng được không")
        ]
    )

    reading = await understand(llm, "can I return this", teencode=TEENCODE)

    assert reading.restored is None


def test_a_message_past_the_pairing_cap_is_left_as_typed() -> None:
    long_text = " ".join(["ko"] * (MAX_ALIGN_WORDS + 1))
    long_proposal = " ".join(["không"] * (MAX_ALIGN_WORDS + 1))
    assert normalize_query(long_text, long_proposal, TEENCODE) is None
    assert align("a " * 2000, "a " * 2000, TEENCODE) is None  # no RecursionError


def test_english_is_not_rewritten_through_a_loanword_key() -> None:
    # The query-mode check calls this unaccented; "ship" is a teencode key.
    assert (
        normalize_query(
            "do you ship to me",
            "do you giao hàng to me",
            TEENCODE,
            restoration_required=True,
        )
        is None
    )


async def test_understanding_keeps_an_unaccented_english_message_as_typed() -> None:
    llm = FakeLLM(
        script=[
            output((Intent.POLICY_FAQ, 0.9), normalized_query="do you giao hàng to me")
        ]
    )

    reading = await understand(llm, "do you ship to me", teencode=TEENCODE)

    assert reading.restored is None


def test_a_word_with_digits_may_gain_diacritics() -> None:
    assert normalize_query(
        "giao trong 3ngay dc ko", "giao trong 3ngày được không", TEENCODE
    ) == ("giao trong 3ngày được không")


def test_a_key_after_a_number_is_a_unit_not_teencode() -> None:
    assert normalize_query("ao 500 k", "áo 500 không", TEENCODE) == "áo 500 k"


def test_every_teencode_negation_negates_on_both_forms() -> None:
    # Retrieval asks to clarify when the typed and normalized negations differ, so
    # a key that expands to "không" must itself read as a negation.
    keys = [k for k, v in TEENCODE.entries.items() if "không" in v.split()]
    assert {"hem", "khum"} <= set(keys)
    for key in keys:
        typed = extract_constraints(f"con {key}", frozenset()).negated
        normalized = extract_constraints("còn không", frozenset()).negated
        assert typed == normalized, key
