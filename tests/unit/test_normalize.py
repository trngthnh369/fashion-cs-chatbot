"""The one Vietnamese normalizer: folding, terms, teencode and constraints."""

from __future__ import annotations

from pathlib import Path

import pytest

from fashioncs.knowledge.normalize import (
    Teencode,
    clean,
    extract_constraints,
    fold,
    has_accents,
    lexical_terms,
    load_teencode,
    prepare_query,
    unaccent,
)

ROOT = Path(__file__).resolve().parents[2]


def test_fold_maps_accented_and_plain_spellings_to_one_form() -> None:
    assert fold("TP. Hồ Chí Minh") == fold("tp ho chi minh") == "tp ho chi minh"


def test_fold_maps_d_stroke_which_nfd_leaves_alone() -> None:
    assert fold("Đổi đồ") == "doi do"


def test_unaccent_keeps_case_and_punctuation() -> None:
    assert unaccent("Đổi hàng, được không?") == "Doi hang, duoc khong?"


def test_has_accents_tells_typed_without_a_vietnamese_keyboard() -> None:
    assert has_accents("trả hàng")
    assert has_accents("đi")
    assert not has_accents("tra hang")
    assert not has_accents("return policy")


def test_clean_lowercases_and_collapses_spaces_but_keeps_accents() -> None:
    assert clean("  Trả   HÀNG ") == "trả hàng"


def test_lexical_terms_add_bigrams_but_not_two_function_words() -> None:
    terms = lexical_terms(["tra", "hang", "co", "duoc"])
    assert terms[:4] == ["tra", "hang", "co", "duoc"]
    assert "trahang" in terms
    assert "coduoc" not in terms  # both are stopwords


def test_teencode_expands_in_query_order_without_duplicates() -> None:
    teencode = Teencode({"sp": "sản phẩm", "dc": "được"})
    assert teencode.expansions(["dc", "sp", "dc"]) == ["được", "sản phẩm"]


def test_the_shipped_teencode_file_loads() -> None:
    teencode = load_teencode(ROOT / "knowledge" / "teencode.yaml")
    assert len(teencode.entries) >= 40


@pytest.mark.parametrize(
    "body",
    ["- not a mapping\n", "Sp: sản phẩm\n", "s p: sản phẩm\n", "sp: ''\n"],
)
def test_a_malformed_teencode_file_fails_loudly(tmp_path: Path, body: str) -> None:
    path = tmp_path / "teencode.yaml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=str(path.name)):
        load_teencode(path)


def test_constraints_find_sizes_negation_codes_and_order_ids() -> None:
    found = extract_constraints(
        "áo SM001 size L không có thì XL, đơn LS 12345", frozenset({"SM001"})
    )
    assert found.style_codes == ("SM001",)
    assert set(found.sizes) == {"L", "XL"}
    assert found.negated
    assert found.order_ids == ("LS-12345",)


def test_an_unknown_style_code_is_not_a_constraint() -> None:
    assert extract_constraints("mã ZZ999", frozenset({"SM001"})).style_codes == ()


def test_prepare_query_appends_teencode_expansions_after_the_originals() -> None:
    query = prepare_query("sp nay dc tra ko", Teencode({"sp": "sản phẩm"}))
    assert query.folded_tokens[:5] == ("sp", "nay", "dc", "tra", "ko")
    assert query.folded_tokens[5:] == ("san", "pham")
    assert query.embedding_input == "sp nay dc tra ko (sản phẩm)"
    assert query.constraints.negated


@pytest.mark.parametrize(
    ("text", "sizes"),
    [
        ("size M", ("M",)),
        ("sizeM", ("M",)),
        ("sz 30", ("30",)),
        ("cỡ L", ("L",)),
        ("có 30 màu không", ()),  # "có" (has) folds to the same "co" as "cỡ"
        ("áo cơm", ()),
        ("shop có những sizes nào", ()),
    ],
)
def test_sizes_are_read_only_after_a_size_word(
    text: str, sizes: tuple[str, ...]
) -> None:
    assert extract_constraints(text, frozenset()).sizes == sizes
