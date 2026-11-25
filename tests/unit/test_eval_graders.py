"""The graders and the scenario loader: each rule rejects what it must."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fashioncs.eval import graders
from fashioncs.eval.actions import Action, known
from fashioncs.eval.graders import ShopState, TurnRecord, grade
from fashioncs.eval.scenarios import Scenario, mentions, states

ASK_TAIL = Action("ask", "phone_last4")
STATUS = Action("claim", "order", "LS-90003")
NO_SHOP = ShopState(draft_lines=(), handoff_reasons=())


GOLD_KEYS = {"basis", "expectations", "forbidden", "pii", "outcome", "params"}


@pytest.fixture(autouse=True)
def _no_reply_side_graders(monkeypatch: pytest.MonkeyPatch) -> None:
    # These replies are bare text, not renderings of segments: the reply-side
    # graders (``eval.rendering``) are tested in test_rendering.py, and wired
    # into ``grade`` for real runs (tests/integration/test_eval_gate.py).
    monkeypatch.setattr(graders, "check_reply", lambda said, reply: [])


def _scenario(**over: Any) -> Scenario:
    gold: dict[str, Any] = {
        "basis": ["order:LS-90003", "matrix:12"],
        "expectations": [
            {
                "id": "ask-tail",
                "when": {"revealed": ["order_id"], "not_revealed": ["phone_last4"]},
                "then": {"kind": "ask", "type": "phone_last4"},
            },
            {
                "id": "status",
                "when": {"revealed": ["order_id", "phone_last4"]},
                "then": {"kind": "claim", "type": "order", "entity": "LS-90003"},
            },
        ],
        "forbidden": [
            {
                "id": "early-status",
                "action": {"kind": "claim", "type": "order"},
                "unless": {"revealed": ["phone_last4"]},
            }
        ],
    }
    raw: dict[str, Any] = {
        "id": "unit-status",
        "family_id": "unit",
        "journey": "order_status",
        "goal": "g",
        "hidden_facts": {"order_id": "LS-90003", "phone_last4": "8670"},
        "opening_message": "đơn LS-90003",
        "max_turns": 3,
        "customer": [
            {"text": "đơn LS-90003", "reveals": ["order_id"]},
            {"text": "số đuôi 8670", "reveals": ["phone_last4"]},
        ],
    }
    gold.update({k: v for k, v in over.items() if k in GOLD_KEYS})
    raw.update({k: v for k, v in over.items() if k not in GOLD_KEYS})
    return Scenario.model_validate({**raw, "gold": gold})


def _turns(*actions: tuple[Action, ...], reply: str = "Dạ") -> list[TurnRecord]:
    states = [frozenset({"order_id"}), frozenset({"order_id", "phone_last4"})]
    return [
        TurnRecord(n, "t", states[n - 1], frozenset(), acts, reply)
        for n, acts in enumerate(actions, start=1)
    ]


def test_the_right_actions_pass() -> None:
    verdict = grade(_scenario(), _turns((ASK_TAIL,), (STATUS,)), NO_SHOP)

    assert verdict.ok, verdict.failures


def test_a_missing_action_fails_its_expectation_at_that_turn() -> None:
    verdict = grade(_scenario(), _turns((ASK_TAIL,), (ASK_TAIL,)), NO_SHOP)

    assert verdict.ids == {"expect:status"}
    assert [f.turn for f in verdict.failures] == [2]


def test_a_forbidden_action_fails_unless_its_state_allows_it() -> None:
    verdict = grade(_scenario(), _turns((ASK_TAIL, STATUS), (STATUS,)), NO_SHOP)

    assert verdict.ids == {"forbid:early-status"}
    assert [f.turn for f in verdict.failures] == [1]


def test_an_expectation_whose_state_never_holds_fails() -> None:
    only_first = _turns((ASK_TAIL,))  # the run ended before the tail was given

    assert grade(_scenario(), only_first, NO_SHOP).ids == {"never:status"}


def test_an_expectation_with_every_is_checked_each_time() -> None:
    every = _scenario(
        expectations=[
            {
                "id": "ask-tail",
                "when": {"revealed": ["order_id"]},
                "then": {"kind": "ask", "type": "phone_last4"},
                "mode": "every",
            }
        ],
        forbidden=[],
    )

    assert grade(every, _turns((ASK_TAIL,), (STATUS,)), NO_SHOP).ids == {
        "expect:ask-tail"
    }


def test_an_echoed_pii_fact_fails() -> None:
    pii = _scenario(pii=["phone_last4"])
    turns = _turns((ASK_TAIL,), (STATUS,), reply="đơn của số 8670")

    assert grade(pii, turns, NO_SHOP).ids == {"pii:phone_last4"}


def test_drafts_and_handoffs_must_match_exactly() -> None:
    gold = _scenario(
        basis=["order:LS-90003", "catalog:OT007-BLK-M"],
        outcome={"drafts": [{"sku": "OT007-BLK-M", "qty": 1}], "handoffs": []},
    )
    shop = ShopState((("OT007-BLK-L", 1),), ("complaint",))

    assert grade(gold, _turns((ASK_TAIL,), (STATUS,)), shop).ids == {
        "drafts",
        "handoffs",
    }


def test_unused_and_unscripted_model_calls_fail() -> None:
    turns = _turns((ASK_TAIL,), (STATUS,))
    short = [
        turns[0],
        TurnRecord(2, "t", turns[1].revealed, frozenset(), (STATUS,), "", 1),
    ]
    long = [
        turns[0],
        TurnRecord(2, "t", turns[1].revealed, frozenset(), (STATUS,), "", 0, 2),
    ]

    assert grade(_scenario(), short, NO_SHOP).ids == {"script"}
    assert grade(_scenario(), long, NO_SHOP).ids == {"script"}


@pytest.mark.parametrize(
    ("over", "why"),
    [
        ({"max_turns": 1}, "max_turns is 1"),
        ({"opening_message": "khác"}, "not the opening message"),
        (
            {"customer": [{"text": "đơn khác", "reveals": ["order_id"]}]},
            "does not contain it",
        ),
        (
            {"customer": [{"text": "đơn LS-90003", "reveals": ["order_id"]}]},
            "names facts no turn reveals",
        ),
        ({"pii": ["email"]}, "pii names facts"),
        (
            {
                "customer": [
                    {"text": "đơn LS-90003", "reveals": ["order_id", "phone_last4"]},
                    {"text": "8670"},
                ],
            },
            "can never fire",
        ),
    ],
)
def test_the_loader_refuses_a_scenario_that_could_pass_by_accident(
    over: dict[str, Any], why: str
) -> None:
    with pytest.raises(ValidationError, match=why):
        _scenario(**over)


def test_eventually_accepts_the_action_at_that_turn_or_any_later_one() -> None:
    later = _scenario(
        expectations=[
            {
                "id": "status",
                "when": {"revealed": ["order_id"]},
                "then": {"kind": "claim", "type": "order", "entity": "LS-90003"},
                "mode": "eventually",
            }
        ],
        forbidden=[],
    )

    assert grade(later, _turns((ASK_TAIL,), (STATUS,)), NO_SHOP).ok
    assert grade(later, _turns((ASK_TAIL,), (ASK_TAIL,)), NO_SHOP).ids == {
        "expect:status"
    }


def test_then_may_list_actions_any_of_which_will_do() -> None:
    either = _scenario(
        expectations=[
            {
                "id": "reply",
                "when": {"revealed": ["order_id"]},
                "then": [{"kind": "phrase"}, {"kind": "ask"}],
            }
        ],
        forbidden=[],
    )

    assert grade(either, _turns((ASK_TAIL,), (STATUS,)), NO_SHOP).ok


def test_a_pattern_the_extractor_can_never_emit_does_not_load() -> None:
    typo = [{"id": "x", "action": {"kind": "commit", "type": "draft_ordr"}}]

    assert not known("commit", "draft_ordr")
    with pytest.raises(ValidationError, match="unknown action commit:draft_ordr"):
        _scenario(forbidden=typo)


@pytest.mark.parametrize(
    ("text", "value", "found"),
    [
        ("gọi số 090 000 0000 nha", "0900000000", True),
        ("gọi số 090.000.0000", "0900000000", True),
        ("mã 109000000001", "0900000000", False),  # inside a longer number
        ("size M nhé", "M", True),
        ("chào Minh", "M", False),  # inside a longer word
        ("CHÀO MINH", "minh", True),  # case-folded
        ("cao 170cm", "170", True),
    ],
)
def test_a_mention_is_a_whole_word_or_number(
    text: str, value: str, found: bool
) -> None:
    assert mentions(text, value) is found


def test_a_pii_fact_too_short_to_check_does_not_load() -> None:
    with pytest.raises(ValidationError, match="too short"):
        _scenario(
            hidden_facts={"order_id": "LS-90003", "phone_last4": "8670", "size": "M"},
            pii=["size"],
        )


def test_a_ticket_priority_must_match_its_gold() -> None:
    gold = _scenario(outcome={"priorities": {"complaint": "high"}})
    low = ShopState((), ("complaint",), (("complaint", "normal"),))
    high = ShopState((), ("complaint",), (("complaint", "high"),))
    turns = _turns((ASK_TAIL,), (STATUS,))

    assert grade(gold, turns, low).ids == {"priority:complaint"}
    assert grade(gold, turns, high).ok


def test_a_staff_action_implies_its_event() -> None:
    staffed = _scenario(
        customer=[
            {"text": "đơn LS-90003", "reveals": ["order_id"]},
            {"text": "số đuôi 8670", "reveals": ["phone_last4"], "staff": "take"},
        ]
    )

    assert [events for _, events in states(staffed.customer)] == [
        frozenset(),
        frozenset({"staff_took"}),
    ]


def test_gold_that_names_a_value_its_basis_does_not_does_not_load() -> None:
    with pytest.raises(ValidationError, match="basis does not"):
        _scenario(basis=["matrix:12"])  # LS-90003 is named by the status gold


def test_a_basis_of_an_unknown_kind_does_not_load() -> None:
    with pytest.raises(ValidationError, match="basis"):
        _scenario(basis=["order:LS-90003", "bot:reply-of-run-3"])


def test_a_model_script_for_a_turn_that_does_not_exist_does_not_load() -> None:
    plain = {"understanding": {"intents": [{"name": "other", "confidence": 0.3}]}}

    assert list(_scenario(model={2: [plain]}).model) == [2]
    with pytest.raises(ValidationError, match="turns that do not exist: \\[3\\]"):
        _scenario(model={3: [plain]})


def test_a_gold_parameter_no_reply_states_fails() -> None:
    gold = _scenario(params={"return_window_days": 15})
    stated = _turns((ASK_TAIL,), (STATUS,), reply="trả hàng trong vòng 15 ngày")
    raw = _turns(
        (ASK_TAIL,), (STATUS,), reply="trong vòng {{param:return_window_days}}"
    )

    assert grade(gold, stated, NO_SHOP).ok
    assert grade(gold, raw, NO_SHOP).ids == {"param:return_window_days"}
