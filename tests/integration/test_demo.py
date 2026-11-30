"""The offline walk-through: real handler and loop, fake edges, same every run.

Each test starts from cleared bot data (``seeded_engine``), like the other
integration tests: without it a run met whatever the previous test left in
``fashioncs_test`` (a held write, a takeover, order-scoped lookup failures).
"""

from __future__ import annotations

import difflib
import re

import pytest

from fashioncs import demo
from fashioncs.config import Settings
from fashioncs.demo import DemoDrift, ensure_database, run_demo, scenes
from fashioncs.demo import demo_settings as make_settings

pytestmark = pytest.mark.integration

TEST_DB = "fashioncs_test"
# Ids that differ per run by design: drafts and tickets of fresh customers.
PER_RUN = re.compile(r"\b(DR|TK)-[A-Z0-9]+\b")


def _masked(lines: list[str]) -> list[str]:
    return [PER_RUN.sub(r"\1-…", line) for line in lines]


@pytest.fixture(autouse=True)
def _behaviour_budgets(
    monkeypatch: pytest.MonkeyPatch, behaviour_budgets: dict[str, float]
) -> None:
    # The 0.5 s production tool budget races a Docker shared with other
    # projects (conftest, BEHAVIOUR_TIMEOUT_S): a slow query turned a status
    # reply into an unavailable one and the two transcripts differed.
    def budgeted(run: str, database: str = demo.DEMO_DB) -> Settings:
        return make_settings(run, database).model_copy(update=behaviour_budgets)

    monkeypatch.setattr(demo, "demo_settings", budgeted)


def test_the_walk_through_runs_on_the_behaviour_budget(
    behaviour_budgets: dict[str, float],
) -> None:
    used = demo.demo_settings("budget", TEST_DB)

    assert used.tool_read_timeout_s == behaviour_budgets["tool_read_timeout_s"]
    assert used.tool_write_timeout_s == behaviour_budgets["tool_write_timeout_s"]
    assert make_settings("budget", TEST_DB).tool_read_timeout_s == 0.5


@pytest.mark.usefixtures("seeded_engine")
async def test_the_walk_through_is_the_same_on_every_run() -> None:
    # No run ids: each run takes a random one, as `fashioncs demo` does, so
    # runs of earlier test sessions (the database keeps them) never meet.
    first = await run_demo(database=TEST_DB)
    again = await run_demo(database=TEST_DB)  # same database, state kept

    a, b = _masked(first.lines), _masked(again.lines)
    assert a == b, "\n".join(difflib.unified_diff(a, b, "first", "again", lineterm=""))
    text = "\n".join(first.lines)
    # 1: a stranger is asked to verify, then sees the status.
    assert "4 số cuối số điện thoại" in text
    assert "đơn LS-90003 đang được giao" in text
    # 2: the confirm shows the draft, a plain yes sends it to staff.
    assert 'Bạn trả lời "ok"' in text
    assert "đã gửi đơn nháp DR-" in text
    said_by_bot = [line for line in first.lines if not line.startswith("customer >")]
    assert not any("0900000000" in line for line in said_by_bot)  # masked
    # 3 and 4: the complaint goes to staff; the inbox reply silences the bot
    # until the release.
    assert "(no reply: staff have the chat)" in text
    assert text.count("Dạ mình chào bạn ạ!") == 2
    staff = first.lines[
        first.lines.index("== Staff side: alerts and tickets (no customer words) ==")
        + 1 :
    ]
    assert sorted(line.split()[2] for line in staff) == [
        "complaint",
        "draft_order",
        "handoff_opened",
        "handoff_opened",
    ]


def test_every_scene_the_brief_asks_for_is_there() -> None:
    titles = " | ".join(s.title for s in scenes("M", "1234"))

    for topic in ("Order status", "Order capture", "Complaint", "Staff takeover"):
        assert topic in titles


@pytest.mark.parametrize("name", ["fashioncs", "postgres", "billing_test"])
async def test_the_demo_never_writes_to_another_database(name: str) -> None:
    with pytest.raises(ValueError, match="writes only to"):
        await ensure_database(make_settings("x", database=name))


async def test_the_demo_never_writes_to_another_machine() -> None:
    settings = make_settings("x").model_copy(update={"postgres_host": "10.0.0.9"})

    with pytest.raises(ValueError, match="on this machine"):
        await ensure_database(settings)


@pytest.mark.usefixtures("seeded_engine")
async def test_a_drift_from_the_script_is_an_error_not_a_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fashioncs import demo

    # A beat the script thinks needs no model call, where the bot makes one.
    drifted = [demo.Scene("drift", (demo.Say("Shop ơi", None),))]
    monkeypatch.setattr(demo, "scenes", lambda size, tail: drifted)

    with pytest.raises(DemoDrift, match="model calls"):
        await run_demo(database=TEST_DB)


@pytest.mark.usefixtures("seeded_engine")
async def test_a_scripted_turn_that_gets_no_reply_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fashioncs import demo

    # The clock never passes the debounce: the turn waits, no reply comes
    # (as with a deferred turn or a spent budget).
    hello = [
        demo.Scene("held", (demo.Say("Shop ơi", demo._said(demo.Intent.SMALLTALK)),))
    ]
    monkeypatch.setattr(demo, "SETTLE", demo.timedelta(0))
    monkeypatch.setattr(demo, "scenes", lambda size, tail: hello)

    with pytest.raises(DemoDrift, match="no reply"):
        await run_demo(database=TEST_DB)
