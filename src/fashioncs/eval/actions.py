"""The bot's actions in one turn, read from the typed outcome (Phase 7).

The graders compare actions, never reply text: what the bot asked, which facts
it claimed about which entity, what it wrote, whom it handed to, or that it
stayed silent and why. ``actions_of`` maps every segment type and every outcome
kind explicitly (``assert_never`` over the unions), so a new segment type fails
the type check here instead of grading as nothing.

An action names its entity (a SKU, a clause id, an order id) but never a value:
values are checked against the code oracle (Phase 7.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never, get_args

from fashioncs.engine.llm_outcome import Reaction
from fashioncs.engine.render import Ask, AskKind, PolicyClaim, PriceClaim, Segment
from fashioncs.engine.run_types import Retry, RunKind, RunOutcome
from fashioncs.engine.service_claims import (
    OrderClaim,
    Phrase,
    PhraseKind,
    SizeClaim,
    StockClaim,
)
from fashioncs.engine.write_claims import (
    AbuseWarning,
    ComplaintHandedOff,
    ComplaintHeard,
    DraftAck,
    DraftSummary,
    InjectionRedirect,
    ProductsFound,
    QuantityLimit,
    RateNotice,
    ReturnAck,
    ReturnIneligible,
    ReturnOwnerOnly,
    ReturnStaffReview,
    ReturnSummary,
    ShopWillReply,
    StaffWillHelp,
    VariantOut,
    VipGreeting,
    WriteReceived,
)


@dataclass(frozen=True, slots=True)
class Action:
    kind: str  # ask, claim, phrase, confirm, commit, handoff, refuse, ...
    type: str | None = None
    entity: str | None = None


# Every (kind, type) ``actions_of`` can emit: a scenario pattern outside it can
# never match, so the loader refuses it; an emitted action outside it raises.
VOCABULARY: frozenset[tuple[str, str | None]] = frozenset(
    {
        *(("ask", k.value) for k in AskKind),
        *(("phrase", k.value) for k in PhraseKind),
        *(
            ("claim", t)
            for t in (
                "price",
                "policy",
                "stock",
                "size",
                "order",
                "variant_out",
                "return_ineligible",
            )
        ),
        ("confirm", "draft_order"),
        ("confirm", "return"),
        ("commit", "draft_order"),
        ("commit", "return"),
        ("handoff", "return_review"),
        ("handoff", "staff_will_help"),
        ("handoff", "complaint"),
        ("refuse", "return_owner_only"),
        ("refuse", "quantity_limit"),
        ("candidates", "products"),
        ("apology", "complaint"),
        ("warn", "abuse"),
        ("notice", "rate_limit"),
        ("redirect", "injection"),
        ("template", "shop_will_reply"),
        ("template", "write_received"),
        ("greet", "vip"),
        *(("silent", k) for k in get_args(RunKind) if k != "replied"),
        *(("reaction", r) for r in get_args(Reaction) if r != "none"),
        *(("retry", r) for r in get_args(Retry)),
        ("ticket", None),
    }
)
KINDS = frozenset(kind for kind, _ in VOCABULARY)


class UnknownAction(ValueError):
    """An action outside ``VOCABULARY``: the mapping and the list disagree."""


def known(kind: str, type_: str | None) -> bool:
    """Whether a pattern can match an action ``actions_of`` emits."""
    return (kind, type_) in VOCABULARY or (type_ is None and kind in KINDS)


def segment_actions(segment: Segment) -> tuple[Action, ...]:
    """What one rendered segment does (one action, or two for an apology that
    also asks for the order id)."""
    match segment:
        case Ask(kind=kind):
            return (Action("ask", kind.value),)
        case PriceClaim(sku=sku, product=product):
            return (Action("claim", "price", sku or product),)
        case PolicyClaim(clause_id=clause_id):
            return (Action("claim", "policy", clause_id),)
        case StockClaim(product=product):
            return (Action("claim", "stock", product),)
        case SizeClaim(product=product, size=size):
            return (Action("claim", "size", f"{product}:{size}"),)
        case OrderClaim(order_id=order_id):
            return (Action("claim", "order", order_id),)
        case Phrase(kind=kind):
            return (Action("phrase", kind.value),)
        case DraftSummary():
            return (Action("confirm", "draft_order"),)
        case DraftAck():
            return (Action("commit", "draft_order"),)
        case VariantOut(product=product, size=size, color=color):
            return (Action("claim", "variant_out", f"{product}:{size}:{color}"),)
        case ReturnSummary(order_id=order_id):
            return (Action("confirm", "return", order_id),)
        case ReturnAck():
            return (Action("commit", "return"),)
        case ReturnIneligible(clause_id=clause_id):
            return (Action("claim", "return_ineligible", clause_id),)
        case ReturnStaffReview():
            return (Action("handoff", "return_review"),)
        case ReturnOwnerOnly():
            return (Action("refuse", "return_owner_only"),)
        case QuantityLimit():
            return (Action("refuse", "quantity_limit"),)
        case StaffWillHelp():
            return (Action("handoff", "staff_will_help"),)
        case ProductsFound():
            return (Action("candidates", "products"),)
        case ComplaintHeard(ask_order_id=ask):
            apology = Action("apology", "complaint")
            return (apology, Action("ask", "order_id")) if ask else (apology,)
        case ComplaintHandedOff():
            return (Action("handoff", "complaint"),)
        case AbuseWarning():
            return (Action("warn", "abuse"),)
        case RateNotice():
            return (Action("notice", "rate_limit"),)
        case InjectionRedirect():
            return (Action("redirect", "injection"),)
        case ShopWillReply():
            return (Action("template", "shop_will_reply"),)
        case WriteReceived():
            return (Action("template", "write_received"),)
        case VipGreeting():
            return (Action("greet", "vip"),)
        case _:
            assert_never(segment)


def actions_of(outcome: RunOutcome) -> tuple[Action, ...]:
    """Every action of the turn: what was said, and what happened besides."""
    said = tuple(a for s in outcome.said for a in segment_actions(s))
    besides: list[Action] = []
    match outcome.kind:
        case "replied":
            pass
        case "silent" | "duplicate" | "takeover" | "unavailable" | "guarded":
            guard = outcome.guard.value if outcome.guard is not None else None
            besides.append(Action("silent", outcome.kind, guard))
        case _:
            assert_never(outcome.kind)
    commit = outcome.commit
    if commit is not None and commit.handed_off:
        besides.append(Action("ticket"))  # its reason is in the database
    if outcome.reaction is not None and outcome.reaction != "none":
        besides.append(Action("reaction", outcome.reaction))
    if outcome.retry is not None:
        besides.append(Action("retry", outcome.retry))
    out = (*said, *besides)
    for action in out:
        if (action.kind, action.type) not in VOCABULARY:
            raise UnknownAction(f"{action.kind}:{action.type} is not in VOCABULARY")
    return out


def turn_type(outcome: RunOutcome) -> str:
    """The turn's type, defined once (report breakdowns, 7.5 latency weights):
    the first routed flow when the controller ran, else what stopped the turn
    first (``guarded:<guard>``, ``reaction:<reaction>``, the run kind)."""
    turn = outcome.turn
    if turn is not None and turn.decision.flows:
        return turn.decision.flows[0].value
    if outcome.guard is not None:
        return f"guarded:{outcome.guard.value}"
    if outcome.reaction is not None and outcome.reaction != "none":
        return f"reaction:{outcome.reaction}"
    return "no_flow" if turn is not None else outcome.kind
