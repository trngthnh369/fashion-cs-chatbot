"""Shared input field types for tool schemas.

Patterns use ``[0-9]``, never ``\\d``: ``\\d`` also matches non-ASCII digits
(Arabic-Indic, full-width), which would reach comparisons and lookups that only
understand ASCII. Codes are trimmed and upper-cased before validation, so "sm001"
and " SM001 " name the same style.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BeforeValidator, Field

CODE_PATTERN = r"^[A-Z0-9-]{1,32}$"
ORDER_ID_PATTERN = r"^LS-[0-9]{5}$"
PHONE_LAST4_PATTERN = r"^[0-9]{4}$"
VN_MOBILE_PATTERN = r"^0[0-9]{9}$"


def normalise_code(value: object) -> object:
    """Trim and upper-case strings; leave anything else for the type check."""
    return value.strip().upper() if isinstance(value, str) else value


Code = Annotated[str, BeforeValidator(normalise_code), Field(pattern=CODE_PATTERN)]
OrderId = Annotated[
    str, BeforeValidator(normalise_code), Field(pattern=ORDER_ID_PATTERN)
]
SizeCode = Annotated[
    str, BeforeValidator(normalise_code), Field(pattern=r"^[A-Z0-9]{1,8}$")
]
PhoneLast4 = Annotated[str, Field(pattern=PHONE_LAST4_PATTERN)]
VnMobile = Annotated[str, Field(pattern=VN_MOBILE_PATTERN)]
