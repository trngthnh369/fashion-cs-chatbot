"""The drafts a write flow builds over several turns: an order, a return.

Code-made values only: SKUs and prices from the tools, contact fields the
customer typed (grounded by ``understand``), the quote that was shown. Each draft
has a ``version`` that code bumps whenever its content changes; a "yes" commits
only the version that was shown (``shown``), and the write tool checks the same
number at its commit point (``conversations.draft_version``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fashioncs.domain.shipping import Method
from fashioncs.tools.returns import ReturnReason

# Aborted commits (a newer message or a moved quote) after which the bot stops
# re-asking and hands the draft to staff (engine/runner.py).
MAX_ABORTS = 2


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DraftLine(_Frozen):
    sku: str
    style_code: str  # a size or color change resolves against this product
    product: str
    size: str
    color: str
    qty: int = Field(ge=1)
    list_price: int = Field(ge=0)
    final_price: int = Field(ge=0)  # per unit, after promotions, as shown


class Quote(_Frozen):
    """What the customer was shown in the confirm, for ``version``."""

    version: int
    shipping_fee: int
    total: int
    free_shipping: bool


class OrderDraft(_Frozen):
    version: int = 0
    lines: tuple[DraftLine, ...] = ()
    name: str | None = None
    phone: str | None = None
    street: str | None = None
    ward: str | None = None
    city: str | None = None
    method: Method = Method.STANDARD
    pickup_store: str | None = None
    quote: Quote | None = None
    aborts: int = 0

    def changed(self, **fields: object) -> OrderDraft:
        """A new version with ``fields`` replaced; a no-op change keeps the version."""
        if all(getattr(self, k) == v for k, v in fields.items()):
            return self
        return self.model_copy(
            update={**fields, "version": self.version + 1, "quote": None}
        )


# ``handoff``: a ticket for staff with no draft behind it (the complaint flow).
CommitKind = Literal["draft_order", "return_request", "handoff"]


class CommitRequest(_Frozen):
    """A flow's request to write: a draft after an explicit "yes" to the version
    shown, or a ``handoff`` ticket (the complaint flow, no draft and no "yes").

    ``payload`` is the write tool's input without the idempotency key (the runner
    derives it from the conversation id); the tool's schema validates it again.
    """

    kind: CommitKind
    payload: dict[str, Any]
    version: int


class ReturnDraft(_Frozen):
    version: int = 0
    order_id: str
    sku: str | None = None
    item_label: str | None = None
    qty: int = 1
    reason: ReturnReason | None = None
    used: bool | None = None
    tags_attached: bool | None = None
    shown: int | None = None  # the version whose confirm was shown
    aborts: int = 0

    def changed(self, **fields: object) -> ReturnDraft:
        if all(getattr(self, k) == v for k, v in fields.items()):
            return self
        return self.model_copy(
            update={**fields, "version": self.version + 1, "shown": None}
        )
