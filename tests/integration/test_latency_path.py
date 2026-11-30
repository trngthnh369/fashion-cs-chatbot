"""The latency runner over the real HTTP path (Phase 7.5), keyless: a signed
webhook, the queue, the debounce, the worker and the sender on a real clock,
``FakeLLM`` for the bot and the simulated customer."""

from __future__ import annotations

from dataclasses import replace

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.config import PROJECT_ROOT, Settings
from fashioncs.data.dataset import Dataset
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.engine import create_session_factory
from fashioncs.db.models import OrderLookupAttempt, Turn
from fashioncs.demo import demo_settings
from fashioncs.engine.understanding import EntitiesOutput, Intent, IntentScore
from fashioncs.eval.families import load_family, variants
from fashioncs.eval.latency import SendProfile, load_protocol, measure, results
from fashioncs.eval.scenarios import ScriptedUnderstanding
from fashioncs.eval.simulator import CustomerMove
from fashioncs.eval.tier2 import clear_bot_data
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.llm.fake import FakeLLM

pytestmark = pytest.mark.integration

PROTOCOL_PATH = PROJECT_ROOT / "eval" / "latency_protocol.yaml"
# A fast declared send so the test stays short; the frozen profile is unchanged.
FAST_SEND = SendProfile(p50_ms=20, p95_ms=60)


def _settings(run: str, budgets: dict[str, float], **extra: object) -> Settings:
    """The demo's settings on the behaviour budget (conftest,
    ``BEHAVIOUR_TIMEOUT_S``): these tests check the path, not the tool
    budgets, and a slow shared Docker VM turned a lookup silent."""
    return demo_settings(run, "fashioncs_test").model_copy(update={**budgets, **extra})


def test_the_latency_tests_run_on_the_behaviour_budget(
    behaviour_budgets: dict[str, float],
) -> None:
    used = _settings("budget", behaviour_budgets, ingress_debounce_ms=100)

    assert used.tool_read_timeout_s == behaviour_budgets["tool_read_timeout_s"]
    assert used.tool_write_timeout_s == behaviour_budgets["tool_write_timeout_s"]
    assert used.ingress_debounce_ms == 100
    assert demo_settings("budget", "fashioncs_test").tool_read_timeout_s == 0.5


def _status(**entities: str) -> object:
    return ScriptedUnderstanding(
        intents=(IntentScore(name=Intent.ORDER_STATUS, confidence=0.9),),
        entities=EntitiesOutput(**entities),
    ).output()


async def test_a_quick_burst_is_one_reply_and_every_turn_has_a_span(
    seeded_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    dataset: Dataset,
    behaviour_budgets: dict[str, float],
) -> None:
    settings = _settings("lattest", behaviour_budgets)
    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    family = PROJECT_ROOT / "eval/families/order_status/stranger-wrong-tail.yaml"
    (plain,) = [
        v for v in variants(load_family(family), teencode) if v.variant == "plain"
    ]
    protocol = load_protocol(PROTOCOL_PATH).model_copy(
        update={"send_profile": FAST_SEND}
    )
    bot = FakeLLM(
        script=[
            _status(order_id="LS-90003"),
            _status(order_id="LS-90003", phone_last4="1234"),
        ]
    )
    customer = FakeLLM(
        script=[
            # The last move is sent too, then the conversation ends.
            CustomerMove(message="4 số cuối là 1234", done=True),
        ]
    )

    run = await measure(
        settings,
        create_session_factory(seeded_engine),
        knowledge,
        dataset,
        teencode,
        bot,
        lambda _s: customer,
        [plain],
        protocol,
        burst="two_quick",
        clear=lambda: clear_bot_data(seeded_engine),
    )
    spans = run.spans
    data = results(run, protocol, PROTOCOL_PATH)

    assert len(spans) == 2
    assert spans[0].burst == "two_quick"
    assert spans[0].replies == 1  # the debounce merged the two messages
    assert [s.turn_type for s in spans] == ["order_status", "order_status"]
    assert all(s.seconds > 0 for s in spans)
    assert spans[0].cache == "cold"
    assert data["bursts"]["two_quick"] == [1]
    assert data["blended_p95_s"] >= data["blended_p50_s"] > 0
    assert data["send_profile"].startswith("simulated")
    assert (data["burst"], data["concurrency"], data["silent_turns"]) == (
        "two_quick",
        1,
        0,
    )
    assert replace(spans[0], seconds=0).journey == "order_status"


def _plain(name: str, teencode: object) -> object:
    family = PROJECT_ROOT / "eval" / "families" / "order_status" / f"{name}.yaml"
    (plain,) = [
        v
        for v in variants(load_family(family), teencode)  # type: ignore[arg-type]
        if v.variant == "plain"
    ]
    return plain


async def test_an_owner_family_runs_on_the_owners_psid(
    seeded_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    dataset: Dataset,
    behaviour_budgets: dict[str, float],
) -> None:
    settings = _settings("latowner", behaviour_budgets)
    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    owner = replace(_plain("status-owner-sees-status", teencode), max_turns=1)  # type: ignore[type-var]
    protocol = load_protocol(PROTOCOL_PATH).model_copy(
        update={"send_profile": FAST_SEND}
    )
    sessions = create_session_factory(seeded_engine)

    run = await measure(
        settings,
        sessions,
        knowledge,
        dataset,
        teencode,
        FakeLLM(script=[_status(order_id="LS-90003")]),
        lambda _s: FakeLLM(script=[]),
        [owner],
        protocol,
        clear=lambda: clear_bot_data(seeded_engine),
    )

    (page,) = settings.messenger_page_tokens
    conversation = conversation_id_for("messenger", page, owner.caller_psid)
    async with sessions() as session:
        turns = await session.scalar(
            select(func.count())
            .select_from(Turn)
            .where(Turn.conversation_id == conversation)
        )
        tails = await session.scalar(
            select(func.count()).select_from(OrderLookupAttempt)
        )
    assert len(run.spans) == 1
    assert turns  # the owner's own conversation, so the owner path
    assert tails == 0  # the owner is never asked for a phone tail


async def test_a_burst_past_the_debounce_cap_is_timed_to_its_last_reply(
    seeded_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    dataset: Dataset,
    behaviour_budgets: dict[str, float],
) -> None:
    # Shortened debounce and gap: the same shape as over_the_cap, in seconds.
    # The gap outlasts the loop's tick, so part one is answered before part two
    # arrives (a shorter one is superseded: one reply, which is right too).
    settings = _settings(
        "latcap",
        behaviour_budgets,
        ingress_debounce_ms=100,
        ingress_debounce_greeting_ms=100,
        ingress_debounce_max_ms=200,
    )
    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    plain = replace(_plain("stranger-wrong-tail", teencode), max_turns=1)  # type: ignore[type-var]
    protocol = load_protocol(PROTOCOL_PATH).model_copy(
        update={
            "send_profile": FAST_SEND,
            "bursts": {"single": (), "over_the_cap": (2500,)},
        }
    )
    bot = FakeLLM(script=[_status(order_id="LS-90003")] * 2)

    run = await measure(
        settings,
        create_session_factory(seeded_engine),
        knowledge,
        dataset,
        teencode,
        bot,
        lambda _s: FakeLLM(script=[]),
        [plain],
        protocol,
        burst="over_the_cap",
        clear=lambda: clear_bot_data(seeded_engine),
    )

    (span,) = run.spans
    assert span.replies == 2  # one reply per part: the cap passed between them
    assert span.seconds > 0  # timed from the last post to the last reply
