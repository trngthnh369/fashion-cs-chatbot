"""Order status and small talk: flows that resolve no product.

``order_status`` branches only on what ``get_order_status`` exposes: an unknown
order and a wrong phone tail get the same reply (the tool returns the same error),
so a stranger learns nothing about which order ids exist. The phone tail reaches
the tool only from the customer's current message (``engine.understanding``) and
is never echoed or logged here.
"""

from __future__ import annotations

import structlog

from fashioncs.engine.gateway import FlowResult, ToolGateway
from fashioncs.engine.memory import Focus
from fashioncs.engine.render import Ask, AskKind
from fashioncs.engine.routing import Flow
from fashioncs.engine.service_claims import (
    ORDER_STATUS_LABELS,
    OrderClaim,
    Phrase,
    PhraseKind,
)
from fashioncs.engine.understanding import Intent, Understanding
from fashioncs.tools.authz import VERIFY_FAILED, VERIFY_REQUIRED
from fashioncs.tools.base import ErrorCode, Ok
from fashioncs.tools.order_status import OrderStatusInput

log = structlog.get_logger(__name__)


def _asked(flow: Flow, kind: AskKind) -> FlowResult:
    return FlowResult(flow, (Ask(kind),), "asked")


def _unavailable(flow: Flow, reason: str) -> FlowResult:
    log.warning("flow_unavailable", flow=flow.value, reason=reason)
    return FlowResult(flow, (), "unavailable")


async def order_status(
    u: Understanding, tools: ToolGateway, focus: Focus | None
) -> FlowResult:
    flow = Flow.ORDER_STATUS
    order_id = u.entities.order_id
    if order_id is None:
        return _asked(flow, AskKind.ORDER_ID)
    found = await tools.get_order_status(
        OrderStatusInput(order_id=order_id, phone_last4=u.entities.phone_last4)
    )
    if isinstance(found, Ok):
        status = found.data
        if status.status not in ORDER_STATUS_LABELS["vi"]:
            return _unavailable(flow, f"order_status_unlabelled:{status.status}")
        claim = OrderClaim(
            order_id=status.order_id,
            status=status.status,
            eta=status.eta,
            carrier=status.carrier,
            tracking_code=status.tracking_code,
        )
        return FlowResult(flow, (claim,), "answered")
    if found.code is ErrorCode.FORBIDDEN and found.message == VERIFY_REQUIRED:
        return _asked(flow, AskKind.PHONE_LAST4)
    if found.code is ErrorCode.FORBIDDEN and found.message == VERIFY_FAILED:
        return _asked(flow, AskKind.ORDER_NOT_VERIFIED)
    if found.code is ErrorCode.INVALID_INPUT:
        return _asked(flow, AskKind.ORDER_ID)
    # Suspended verification, the requester's rate limit, an outage: staff's turn.
    return _unavailable(flow, f"get_order_status:{found.code}")


async def smalltalk_offtopic(
    u: Understanding, tools: ToolGateway, focus: Focus | None
) -> FlowResult:
    """A greeting gets the greeting line; anything off topic gets the scope line."""
    top = u.intents[0].name if u.intents else Intent.OTHER
    kind = PhraseKind.GREETING if top is Intent.SMALLTALK else PhraseKind.OFF_TOPIC
    return FlowResult(Flow.SMALLTALK_OFFTOPIC, (Phrase(kind),), "answered")
