"""The ``route`` node: intents plus state to flows, in code.

Rules:

- no model reading, or no intent at ``MIN_CONFIDENCE``: ask the customer to
  rephrase rather than guess a flow;
- small talk next to a real request is dropped (the request is the answer);
- at most ``MAX_FLOWS`` flows per reply, best first; the rest become one
  ``MORE_TOPICS`` ask so nothing the customer asked is silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from fashioncs.engine.render import Ask, AskKind
from fashioncs.engine.understanding import Intent, Understanding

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
    Intent.OTHER: Flow.SMALLTALK_OFFTOPIC,
}
_CHATTER = frozenset({Intent.SMALLTALK, Intent.OTHER})


@dataclass(frozen=True, slots=True)
class RouteDecision:
    flows: tuple[Flow, ...]
    asks: tuple[Ask, ...]
    reason: str


def route(u: Understanding) -> RouteDecision:
    if u.source == "fallback":
        return RouteDecision((), (Ask(AskKind.REPHRASE),), "understanding_failed")
    confident = [i.name for i in u.intents if i.confidence >= MIN_CONFIDENCE]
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
