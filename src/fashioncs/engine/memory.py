"""What one turn hands to the next: register, product in focus, pending question.

The controller takes a ``Memory`` in and returns the next one in the outcome, the
way a persisted conversation state will (``load_state`` / ``persist`` are not
built yet). It holds only code-made values: the register code chose, a product a
tool returned, and the question a flow asked.

- ``focus``: the product the last product flow resolved; a later message that
  names no product ("còn size M không?") is about it.
- ``pending``: the question the flows just asked; a reply that answers it ("M",
  "1234") goes back to every flow that asked it, even when the model reads no
  new intent. It lives one turn: any turn that does not ask again clears it.
- ``slots``: values the customer gave that a later turn still needs (an order
  id, height, weight, usual size, fit), so "1m65" then "55kg" adds up. The phone
  tail is never kept: each verification attempt comes from the message itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fashioncs.domain.sizing import FitPref
from fashioncs.engine.drafts import OrderDraft, ReturnDraft
from fashioncs.engine.register import DEFAULT, Register


@dataclass(frozen=True, slots=True)
class Focus:
    style_code: str
    name: str


@dataclass(frozen=True, slots=True)
class Pending:
    flows: tuple[str, ...]  # ``engine.routing.Flow`` values, in routing order
    ask: str  # an ``engine.render.AskKind`` value


@dataclass(frozen=True, slots=True)
class Slots:
    order_id: str | None = None
    height_cm: int | None = None
    weight_kg: int | None = None
    usual_size: str | None = None
    fit_pref: FitPref | None = None


SLOT_FIELDS = ("order_id", "height_cm", "weight_kg", "usual_size", "fit_pref")


@dataclass(frozen=True, slots=True)
class Memory:
    register: Register = field(default=DEFAULT)
    focus: Focus | None = None
    pending: Pending | None = None
    slots: Slots = field(default_factory=Slots)
    # Write-flow drafts (engine/drafts.py); kept until committed or abandoned.
    order: OrderDraft | None = None
    ret: ReturnDraft | None = None


EMPTY = Memory()
