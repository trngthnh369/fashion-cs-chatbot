"""When a queued message may start its turn: the greeting check and the hold."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from fashioncs.config import Settings
from fashioncs.ingress.debounce import Debounce, is_greeting

NOW = datetime(2026, 11, 22, 9, 0, tzinfo=UTC)
PLAN = Debounce(
    wait=timedelta(milliseconds=800),
    greeting_wait=timedelta(seconds=2),
    cap=timedelta(seconds=3),
)


@pytest.mark.parametrize(
    "text",
    [
        "shop ơi",
        "Shop ơi!!",
        "alo alo",
        "hi hi hi",
        "ad ơi ạ",
        "Chào shop nha",
        "hi",
        "sốp ơi 😊",
    ],
)
def test_a_call_for_attention_is_a_greeting(text: str) -> None:
    assert is_greeting(text)


@pytest.mark.parametrize(
    "text",
    [
        "shop ơi áo này còn size M không",
        "còn hàng không",
        "ok",
        "",
        None,
        "alo shop giao chưa",
    ],
)
def test_a_question_an_answer_or_an_image_is_not(text: str | None) -> None:
    assert not is_greeting(text)


def test_a_message_waits_after_itself_and_never_past_the_cap() -> None:
    assert PLAN.hold(NOW, None, greeting=False) == NOW + timedelta(milliseconds=800)
    assert PLAN.hold(NOW, None, greeting=True) == NOW + timedelta(seconds=2)
    started = NOW - timedelta(milliseconds=2500)
    assert PLAN.hold(NOW, started, greeting=False) == started + timedelta(seconds=3)


def test_a_burst_start_in_the_future_is_ignored() -> None:
    ahead = NOW + timedelta(seconds=5)  # a skewed clock: hold from now instead

    assert PLAN.hold(NOW, ahead, greeting=False) == NOW + timedelta(milliseconds=800)


def test_the_debounce_settings_must_be_in_order() -> None:
    with pytest.raises(ValidationError, match="ingress_debounce_ms"):
        Settings(_env_file=None, ingress_debounce_ms=2500, ingress_debounce_max_ms=2000)


def test_a_long_text_is_refused_at_once() -> None:
    import time

    flood = "a " * 10_000 + "x"  # the shape that made a trailing regex quadratic
    started = time.perf_counter()

    assert not is_greeting(flood)
    assert not is_greeting("shop ơi " * 20)  # a greeting padded past the bound
    assert time.perf_counter() - started < 0.05
