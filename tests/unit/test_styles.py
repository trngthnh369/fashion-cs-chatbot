"""Deterministic writing-style transforms (Phase 7.5)."""

from __future__ import annotations

from fashioncs.config import PROJECT_ROOT
from fashioncs.eval.styles import STYLES, changes, seeded, transform
from fashioncs.knowledge.normalize import load_teencode

TEENCODE = load_teencode(PROJECT_ROOT / "knowledge" / "teencode.yaml")
TEXT = "Mình muốn hỏi đơn LS-90003 của mình, số điện thoại 0900000000 nhé"


def test_the_same_seed_gives_the_same_text_and_another_seed_may_not() -> None:
    style = STYLES["typo"]
    once = transform(TEXT, style, seeded("v", "1", "2"), TEENCODE)
    again = transform(TEXT, style, seeded("v", "1", "2"), TEENCODE)

    assert once == again


def test_protected_spans_never_change_under_any_style() -> None:
    protect = ["LS-90003", "0900000000"]
    for name, style in STYLES.items():
        for n in range(20):
            sent = " ".join(
                transform(TEXT, style, seeded(name, str(n)), TEENCODE, protect)
            )

            assert "LS-90003" in sent, (name, n, sent)
            assert "0900000000" in sent, (name, n, sent)


def test_plain_and_english_leave_the_text_as_written() -> None:
    for name in ("plain", "english"):
        assert transform(TEXT, STYLES[name], seeded("x"), TEENCODE) == [TEXT]
        assert not changes(STYLES[name], TEXT, TEENCODE, "x")


def test_a_text_made_only_of_protected_spans_is_not_a_variant() -> None:
    address = "1 Đường Số 1, Phường Bến Thành"

    assert changes(STYLES["no_accent"], address, TEENCODE, "x")
    assert not changes(STYLES["no_accent"], address, TEENCODE, "x", protect=[address])
