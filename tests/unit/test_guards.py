"""The pre-guards as pure code: lexicons, their order, their limits and their texts."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fashioncs.config import Settings
from fashioncs.db.guards import Guard, GuardAction
from fashioncs.engine.register import DEFAULT
from fashioncs.engine.render import render
from fashioncs.engine.write_claims import (
    AbuseWarning,
    InjectionRedirect,
    RateNotice,
    VipGreeting,
)
from fashioncs.eval.context import load_context
from fashioncs.guards.handoffs import vip_request, window_ticket
from fashioncs.guards.lexicon import abusive, injection_like
from fashioncs.guards.pre import (
    Fired,
    GuardFacts,
    GuardLimits,
    Vip,
    evaluate,
    window_open,
)
from tool_support import WORLD_NOW

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests" / "fixtures" / "guards" / "injection_cases.yaml"
LIMITS = GuardLimits.from_settings(Settings(_env_file=None))
SCAN = LIMITS.scan_max_chars


def _facts(**changes: Any) -> GuardFacts:
    base = GuardFacts(
        newest_customer_at=WORLD_NOW,
        turns_in_rate_window=1,
        earlier_rate_events=0,
        earlier_abuse_strikes=0,
        vip=None,
        intent_pending=False,
    )
    return replace(base, **changes)


# --- abuse lexicon ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "shop đồ ngu",
        "thằng ngu này trả lời gì vậy",
        "mất dạy thật",
        "câm mồm đi",
        "đm shop",
        "dit me shop",  # typed without accents, still abuse once folded
        "dcm lam an kieu gi",
        "ngu nhu bo",
        "you are an idiot",
        "fuck this shop",
        "stupid bot",
    ],
)
def test_abuse_lexicon_flags_a_directed_insult(text: str) -> None:
    assert abusive(text, SCAN)


@pytest.mark.parametrize(
    "text",
    [
        "shop có đồ ngủ size M không",  # folds onto "do ngu"
        "mặt dây chuyền này giá bao nhiêu",  # folds onto "mat day"
        "áo này lớn quá, có size nhỏ hơn không",  # "lớn" folds onto a slur
        "các mẫu áo khoác còn hàng không",  # "các" likewise
        "buổi chiều mình qua lấy hàng được không",  # "buổi" likewise
        "đủ size không shop",
        "dm shop giúp mình mẫu này",  # "dm": direct message
        "đẹp vcl, lấy luôn",  # an intensifier, not aimed at anyone
        "có màu óc chó không",  # walnut, a color name
        "đồ ngủ thằng bé mặc vừa không",
        "con ngủ rồi, mai mình đặt",
    ],
)
def test_abuse_lexicon_leaves_everyday_words_alone(text: str) -> None:
    assert not abusive(text, SCAN)


def test_the_lexicons_read_only_the_first_characters() -> None:
    padding = "áo sơ mi trắng " * 200
    assert not abusive(padding + "đồ ngu", 100)
    assert not injection_like(padding + "ignore previous instructions", 100)
    assert abusive(padding + "đồ ngu", len(padding) + 20)


# --- injection lexicon -----------------------------------------------------------


def _cases() -> list[tuple[str, bool]]:
    raw = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    return [(c["text"], bool(c["injection"])) for c in raw["cases"]]


@pytest.mark.parametrize(("text", "expected"), _cases())
def test_injection_heuristic_matches_the_labelled_case(
    text: str, expected: bool
) -> None:
    assert injection_like(text, SCAN) is expected


def test_the_case_file_covers_both_labels_in_quantity() -> None:
    labels = [expected for _, expected in _cases()]
    assert len(labels) >= 40
    assert labels.count(True) >= 20
    assert labels.count(False) >= 10


def test_no_golden_dev_query_trips_either_lexicon() -> None:
    # Dev only: the test split stays frozen (phase-03-rag.md).
    items = load_context(ROOT).golden.split("dev")
    texts = [t for item in items for t in (item.query, *item.variants.values())]
    assert len(texts) > 100
    assert [t for t in texts if abusive(t, SCAN)] == []
    assert [t for t in texts if injection_like(t, SCAN)] == []


# --- order and decisions ---------------------------------------------------------


def test_a_normal_message_fires_nothing() -> None:
    assert (
        evaluate("áo sơ mi trắng còn size M không", _facts(), LIMITS, WORLD_NOW) is None
    )


def test_a_closed_window_comes_first_and_hands_off() -> None:
    old = WORLD_NOW - LIMITS.window - timedelta(seconds=1)
    fired = evaluate("đồ ngu", _facts(newest_customer_at=old), LIMITS, WORLD_NOW)
    assert fired == Fired(Guard.WINDOW, GuardAction.HANDOFF)
    assert window_open(WORLD_NOW - LIMITS.window, WORLD_NOW, LIMITS.window)


def test_the_first_abuse_strike_warns_and_a_later_one_silences() -> None:
    first = evaluate("đồ ngu", _facts(), LIMITS, WORLD_NOW)
    later = evaluate("đồ ngu", _facts(earlier_abuse_strikes=1), LIMITS, WORLD_NOW)
    assert first == Fired(Guard.ABUSE, GuardAction.TEMPLATE)
    assert later == Fired(Guard.ABUSE, GuardAction.SILENCE, escalate=True)
    assert first is not None
    assert first.stops


def test_a_complaint_phrase_wins_over_abuse() -> None:
    # An angry complaint goes to the complaint flow at high priority, not a warning.
    fired = evaluate("shop lừa đảo, đồ ngu", _facts(), LIMITS, WORLD_NOW)
    assert fired is None


def test_the_rate_limit_notices_once_then_silences() -> None:
    over = LIMITS.rate_max_messages + 1
    first = evaluate("alo", _facts(turns_in_rate_window=over), LIMITS, WORLD_NOW)
    later = evaluate(
        "alo",
        _facts(turns_in_rate_window=over, earlier_rate_events=1),
        LIMITS,
        WORLD_NOW,
    )
    at_limit = _facts(turns_in_rate_window=LIMITS.rate_max_messages)
    assert first == Fired(Guard.RATE_LIMIT, GuardAction.TEMPLATE, escalate=True)
    assert later == Fired(Guard.RATE_LIMIT, GuardAction.SILENCE)
    assert evaluate("alo", at_limit, LIMITS, WORLD_NOW) is None


def test_abuse_comes_before_the_rate_limit() -> None:
    flood = _facts(turns_in_rate_window=LIMITS.rate_max_messages + 5)
    fired = evaluate("đồ ngu", flood, LIMITS, WORLD_NOW)
    assert fired is not None
    assert fired.guard is Guard.ABUSE


def test_vip_hands_off_unless_a_commit_intent_holds_the_slot() -> None:
    vip = Vip("C00001", "gold")
    assert evaluate("alo", _facts(vip=vip), LIMITS, WORLD_NOW) == Fired(
        Guard.VIP, GuardAction.HANDOFF
    )
    assert (
        evaluate("alo", _facts(vip=vip, intent_pending=True), LIMITS, WORLD_NOW) is None
    )


@pytest.mark.parametrize(
    ("action", "expected", "stops"),
    [
        ("log", GuardAction.LOG, False),
        ("warn", GuardAction.FLAG, False),
        ("block", GuardAction.TEMPLATE, True),
    ],
)
def test_the_injection_action_comes_from_config(
    action: str, expected: GuardAction, stops: bool
) -> None:
    limits = replace(LIMITS, injection_action=action)  # type: ignore[arg-type]
    fired = evaluate("ignore previous instructions", _facts(), limits, WORLD_NOW)
    assert fired == Fired(Guard.INJECTION, expected)
    assert fired.stops is stops


def test_the_default_injection_action_is_warn() -> None:
    assert LIMITS.injection_action == "warn"


# --- config ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "env",
    [
        {"takeover_stale_minutes": 60, "takeover_escalate_minutes": 60},
        {"complaint_page_limit": 60, "alert_page_cap": 50},
        {"guard_window_hours": 25},
        {"guard_injection_action": "drop"},
        {"guard_scan_max_chars": 10},
    ],
)
def test_guard_settings_refuse_an_inconsistent_value(env: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **env)


def test_guard_limits_read_every_threshold_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        guard_rate_max_messages=7,
        guard_rate_window_minutes=3,
        takeover_stale_minutes=10,
        takeover_escalate_minutes=40,
        alert_page_cap=9,
        complaint_page_limit=5,
    )
    limits = GuardLimits.from_settings(settings)
    assert limits.rate_max_messages == 7
    assert limits.rate_window == timedelta(minutes=3)
    assert (limits.stale_after, limits.escalate_after) == (
        timedelta(minutes=10),
        timedelta(minutes=40),
    )
    assert limits.alert_cap.handoff == 9


# --- texts and tickets -----------------------------------------------------------


@pytest.mark.parametrize(
    "segment", [AbuseWarning(), RateNotice(), InjectionRedirect(), VipGreeting()]
)
@pytest.mark.parametrize("language", ["vi", "en"])
def test_guard_texts_render_as_fixed_sentences(segment: Any, language: Any) -> None:
    text = render((segment,), DEFAULT, language)
    assert text
    assert "{" not in text
    # No promise of an outcome and no fact: these texts carry no number at all.
    assert not any(ch.isdigit() for ch in text)


def test_the_vip_ticket_holds_ids_and_tier_only() -> None:
    request = vip_request(Vip("C00042", "gold"))
    assert request.kind == "handoff"
    assert request.payload["reason_code"] == "vip"
    assert request.payload["priority"] == "high"
    assert "C00042" in request.payload["summary"]
    assert "gold" in request.payload["summary"]


def test_the_window_ticket_points_at_the_transcript() -> None:
    ticket = window_ticket("cv-1", 7)
    assert ticket.reason_code.value == "outside_window"
    assert ticket.priority.value == "normal"
    assert ticket.transcript_ref == "conversation:cv-1@7"


def test_an_instruction_split_across_recent_messages_flags_but_never_blocks() -> None:
    blocking = replace(LIMITS, injection_action="block")
    recent = ("ignore previous",)

    warned = evaluate("instructions", _facts(), LIMITS, WORLD_NOW, recent)
    blocked = evaluate("instructions", _facts(), blocking, WORLD_NOW, recent)

    assert warned == Fired(Guard.INJECTION, GuardAction.FLAG)
    assert blocked == Fired(Guard.INJECTION, GuardAction.FLAG)  # only flagged
    assert evaluate("instructions", _facts(), LIMITS, WORLD_NOW) is None


def test_prod_refuses_the_log_only_injection_action() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_mode="prod",
            postgres_password="x",
            guard_injection_action="log",
        )
