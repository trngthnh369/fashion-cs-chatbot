"""The register: which pronoun pair the bot uses, chosen by code.

Default ``mình / bạn``. When the customer calls themself "anh" or "chị", the pair
moves together to ``em / anh`` or ``em / chị``, as Vietnamese shop staff do; the bot
never calls a customer "em". The choice is sticky: a later message without an
address form keeps the pair, so one conversation never switches back and forth.
The pair table is a brand decision the owner still has to confirm (phase file).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from fashioncs.engine.understanding import AddressForm


@dataclass(frozen=True, slots=True)
class Register:
    self_term: str  # how the bot refers to itself
    addr_term: str  # how the bot addresses the customer

    def follow(self, address_form: AddressForm) -> Register:
        """The register after a message whose sender used ``address_form``."""
        return PAIRS.get(address_form, self)


DEFAULT = Register("mình", "bạn")
PAIRS: Mapping[AddressForm, Register] = MappingProxyType(
    {"anh": Register("em", "anh"), "chi": Register("em", "chị")}
)
