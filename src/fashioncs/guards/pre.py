"""The pre-guards: code that runs before any model call (Phase 5, slice 2).

Order (the plan's): kill switch, takeover, 24-hour window, abuse, rate limit,
cost cap (not built: its slot is empty), VIP, injection. The kill switch and the
takeover are the runner's own checks; ``evaluate`` is the rest, a pure function
of the message and the facts the runner read, so each guard is tested alone.

A guard that fires either stops the turn (silence, a fixed template, a handoff)
or, for the injection heuristic in ``log`` and ``warn``, lets it run flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from fashioncs.config import Settings
from fashioncs.db.guards import Guard, GuardAction
from fashioncs.db.operations import AlertCap
from fashioncs.engine.routing import complaint_phrase
from fashioncs.guards.lexicon import abusive, injection_like

InjectionAction = Literal["log", "warn", "block"]


@dataclass(frozen=True, slots=True)
class GuardLimits:
    """Every guard threshold, read once from ``Settings`` (no literal elsewhere)."""

    window: timedelta
    rate_max_messages: int
    rate_window: timedelta
    abuse_window: timedelta
    vip_cooldown: timedelta
    injection_action: InjectionAction
    scan_max_chars: int
    alert_cap: AlertCap  # the sweep's; a turn uses its tool context's (same values)
    stale_after: timedelta
    escalate_after: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> GuardLimits:
        return cls(
            window=timedelta(hours=settings.guard_window_hours),
            rate_max_messages=settings.guard_rate_max_messages,
            rate_window=timedelta(minutes=settings.guard_rate_window_minutes),
            abuse_window=timedelta(hours=settings.guard_abuse_window_hours),
            vip_cooldown=timedelta(hours=settings.guard_vip_cooldown_hours),
            injection_action=settings.guard_injection_action,
            scan_max_chars=settings.guard_scan_max_chars,
            alert_cap=AlertCap(
                handoff=settings.alert_page_cap,
                guard=settings.alert_guard_cap,
                stale=settings.alert_stale_cap,
                window=timedelta(minutes=settings.alert_page_window_minutes),
            ),
            stale_after=timedelta(minutes=settings.takeover_stale_minutes),
            escalate_after=timedelta(minutes=settings.takeover_escalate_minutes),
        )


@dataclass(frozen=True, slots=True)
class Vip:
    customer_id: str
    tier: str


@dataclass(frozen=True, slots=True)
class GuardFacts:
    """What the runner read for this message (counts include the message itself)."""

    newest_customer_at: datetime
    turns_in_rate_window: int
    earlier_rate_events: int  # rate-limit firings on earlier messages in the window
    earlier_abuse_strikes: int  # abuse strikes on earlier messages in the window
    vip: Vip | None  # a VIP not handed off within the cooldown
    intent_pending: bool  # a saved commit intent holds the one intent slot


@dataclass(frozen=True, slots=True)
class Fired:
    guard: Guard
    action: GuardAction
    # Abuse: a later strike (takeover and alert). Rate limit: the first message
    # over the limit (notice and alert).
    escalate: bool = False

    @property
    def stops(self) -> bool:
        """Whether the turn ends here (the injection flag lets it run)."""
        return self.action not in (GuardAction.FLAG, GuardAction.LOG)


def window_open(newest_customer_at: datetime, now: datetime, window: timedelta) -> bool:
    """Whether the platform still lets the bot answer (Phase 6 sends check it too)."""
    return now - newest_customer_at <= window


def evaluate(
    text: str,
    facts: GuardFacts,
    limits: GuardLimits,
    now: datetime,
    recent: tuple[str, ...] = (),
) -> Fired | None:
    """The first pre-guard that fires on this message, in the plan's order.

    ``recent`` is the customer's earlier messages the model will also read: an
    instruction split across messages, or one sent earlier and carried into the
    history, still flags this turn (never blocks it: only the message itself
    can be blocked).
    """
    if not window_open(facts.newest_customer_at, now, limits.window):
        return Fired(Guard.WINDOW, GuardAction.HANDOFF)
    # A complaint phrase wins: an angry complaint goes to staff at high priority
    # through the complaint flow, never to a warning about language.
    if abusive(text, limits.scan_max_chars) and not complaint_phrase(
        text[: limits.scan_max_chars]
    ):
        if facts.earlier_abuse_strikes == 0:
            return Fired(Guard.ABUSE, GuardAction.TEMPLATE)
        return Fired(Guard.ABUSE, GuardAction.SILENCE, escalate=True)
    if facts.turns_in_rate_window > limits.rate_max_messages:
        if facts.earlier_rate_events == 0:
            return Fired(Guard.RATE_LIMIT, GuardAction.TEMPLATE, escalate=True)
        return Fired(Guard.RATE_LIMIT, GuardAction.SILENCE)
    # Cost cap: the budget-reservation slice (not built).
    if facts.vip is not None and not facts.intent_pending:
        return Fired(Guard.VIP, GuardAction.HANDOFF)
    if injection_like(text, limits.scan_max_chars):
        action = {
            "log": GuardAction.LOG,
            "warn": GuardAction.FLAG,
            "block": GuardAction.TEMPLATE,
        }[limits.injection_action]
        return Fired(Guard.INJECTION, action)
    window = " ".join((*recent, text))
    if recent and injection_like(window, limits.scan_max_chars * (len(recent) + 1)):
        quiet = (
            GuardAction.LOG if limits.injection_action == "log" else GuardAction.FLAG
        )
        return Fired(Guard.INJECTION, quiet)
    return None
