"""The ``route`` node: intents plus state to flows, in code.

Rules:

- no model reading, or no intent at ``MIN_CONFIDENCE``: ask the customer to
  rephrase rather than guess a flow;
- small talk next to a real request is dropped (the request is the answer);
- at most ``MAX_FLOWS`` flows per reply, best first; the rest become one
  ``MORE_TOPICS`` ask so nothing the customer asked is silently ignored;
- a message with no confident request that answers the question a flow just
  asked (a size, a color, an order id, a phone tail, a measurement) goes back to
  that flow: the model need not re-read the intent of a one-word reply;
- a complaint (the intent, or a negative sentiment corroborated by a complaint
  phrase in the customer's own words) is routed first, so it is never deferred
  and its handoff is the turn's write.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from fashioncs.engine.memory import Pending
from fashioncs.engine.render import Ask, AskKind
from fashioncs.engine.understanding import Intent, Understanding
from fashioncs.knowledge.normalize import NEGATIONS, tokens

MIN_CONFIDENCE = 0.6
MAX_FLOWS = 2


class Flow(StrEnum):
    PRODUCT_INFO = "product_info"
    STOCK_CHECK = "stock_check"
    SIZE_ADVICE = "size_advice"
    ORDER_CAPTURE = "order_capture"
    ORDER_STATUS = "order_status"
    RETURN_EXCHANGE = "return_exchange"
    POLICY_FAQ = "policy_faq"
    COMPLAINT = "complaint"
    SMALLTALK_OFFTOPIC = "smalltalk_offtopic"
    GENERAL_FALLBACK = "general_fallback"


FLOW_OF: dict[Intent, Flow] = {
    Intent.PRODUCT_INFO: Flow.PRODUCT_INFO,
    Intent.STOCK_CHECK: Flow.STOCK_CHECK,
    Intent.SIZE_ADVICE: Flow.SIZE_ADVICE,
    Intent.ORDER_CAPTURE: Flow.ORDER_CAPTURE,
    Intent.ORDER_STATUS: Flow.ORDER_STATUS,
    Intent.RETURN_EXCHANGE: Flow.RETURN_EXCHANGE,
    Intent.POLICY_FAQ: Flow.POLICY_FAQ,
    Intent.COMPLAINT: Flow.COMPLAINT,
    Intent.SMALLTALK: Flow.SMALLTALK_OFFTOPIC,
    # In scope but no fixed flow fits: the scoped read-only tool loop.
    Intent.OTHER: Flow.GENERAL_FALLBACK,
}
_CHATTER = frozenset({Intent.SMALLTALK, Intent.OTHER})
# Folded phrases that corroborate a negative sentiment as a complaint. Each must
# stay a complaint once folded: "thai do" (also a neutral "thái độ"), "chan qua"
# (bored) and "qua te"/"te qua" ("té quá") are left out on purpose.
COMPLAINT_PHRASES: tuple[tuple[str, ...], ...] = tuple(
    tuple(p.split())
    for p in (
        "khieu nai", "phan nan", "that vong", "buc xuc", "buc minh", "lua dao",
        "rat te", "te hai", "khong hai long", "phuc vu kem", "kem chat luong",
        "complain", "complaint", "disappointed", "terrible", "awful", "scam",
        "unacceptable",
    )
)  # fmt: skip
# A negation just before a phrase cancels it ("không thất vọng", "not terrible").
NEGATION_REACH = 2
NEGATING = NEGATIONS | {"not", "no", "never", "isnt", "wasnt", "dont"}


def complaint_phrase(text: str) -> bool:
    """Whether the customer's own words carry a complaint phrase (folded)."""
    words = tokens(text)
    for phrase in COMPLAINT_PHRASES:
        n = len(phrase)
        for i in range(len(words) - n + 1):
            if tuple(words[i : i + n]) != phrase:
                continue
            before = words[max(0, i - NEGATION_REACH) : i]
            if not any(w in NEGATING for w in before):
                return True
    return False


def _complains(u: Understanding, confident: list[Intent]) -> bool:
    if Intent.COMPLAINT in confident:
        return True
    return u.sentiment == "negative" and complaint_phrase(u.text)


def _answers(ask: str, u: Understanding) -> bool:
    """Whether this message answers a pending question of kind ``ask``."""
    e = u.entities
    contact = any(v is not None for v in (e.name, e.phone, e.address, e.quantity))
    changes = (
        contact
        or u.names_product
        or e.size is not None
        or e.color is not None
        or e.order_id is not None
    )
    reply = u.affirmation is not None or changes
    checks = {
        AskKind.ORDER_DETAILS: contact,
        AskKind.ORDER_ADDRESS: e.address is not None,
        # While a confirm is pending, any message without a confident request is
        # about the draft ("giao nhanh nha"): the flow commits only on a plain yes
        # and shows the draft again otherwise.
        AskKind.CONFIRM_ORDER: True,
        AskKind.RECONFIRM: True,
        AskKind.CONFIRM_RETURN: True,
        AskKind.ORDER_CHANGE: reply,
        # The flow reads these from the words and asks again when it finds none.
        AskKind.RETURN_ITEM: True,
        AskKind.RETURN_REASON: True,
        AskKind.RETURN_CONDITION: True,
        AskKind.WHICH_SIZE: e.size is not None,
        AskKind.WHICH_COLOR: e.color is not None,
        AskKind.WHICH_PRODUCT: u.names_product,
        AskKind.DESCRIBE_PRODUCT: u.names_product,
        AskKind.ORDER_ID: e.order_id is not None,
        AskKind.PHONE_LAST4: e.phone_last4 is not None,
        AskKind.ORDER_NOT_VERIFIED: e.order_id is not None or e.phone_last4 is not None,
        AskKind.BODY_MEASURES: any(
            v is not None for v in (e.height_cm, e.weight_kg, e.usual_size, e.size)
        ),
    }
    return checks.get(AskKind(ask), False)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    flows: tuple[Flow, ...]
    asks: tuple[Ask, ...]
    reason: str


def route(u: Understanding, pending: Pending | None = None) -> RouteDecision:
    if u.source == "fallback":
        return RouteDecision((), (Ask(AskKind.REPHRASE),), "understanding_failed")
    confident = [i.name for i in u.intents if i.confidence >= MIN_CONFIDENCE]
    if _complains(u, confident):
        confident = [Intent.COMPLAINT, *(i for i in confident if i != Intent.COMPLAINT)]
    requests_now = [i for i in confident if i not in _CHATTER]
    if not requests_now and pending is not None and _answers(pending.ask, u):
        answered = tuple(Flow(f) for f in pending.flows)[:MAX_FLOWS]
        return RouteDecision(answered, (), "answers_pending")
    if not confident:
        return RouteDecision((), (Ask(AskKind.REPHRASE),), "low_confidence")
    requests = [i for i in confident if i not in _CHATTER] or confident[:1]
    flows: list[Flow] = []
    for intent in requests:
        flow = FLOW_OF[intent]
        if flow not in flows:
            flows.append(flow)
    handled, deferred = flows[:MAX_FLOWS], flows[MAX_FLOWS:]
    asks: tuple[Ask, ...] = ()
    if deferred:
        topics = tuple(i for i in requests if FLOW_OF[i] in deferred)
        asks = (Ask(AskKind.MORE_TOPICS, topics=topics),)
    return RouteDecision(tuple(handled), asks, "routed")
