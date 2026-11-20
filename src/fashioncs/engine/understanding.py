"""The ``understand`` node: one structured model call, then code-side validation.

The model's output (``UnderstandingOutput``) is untrusted: it is a proposal about
what the customer said. ``validate_output`` turns it into the ``Understanding`` the
rest of the turn uses, and code owns the decisions the model only informs:

- the query mode (accented, unaccented Vietnamese, English) comes from
  ``retrieval.search.query_mode`` on the typed text, never from the model, and so
  does the reply language wherever code can tell;
- an accent restoration survives only on an unaccented message and only word by
  word as the typed word plus Vietnamese diacritics (``knowledge.restore``);
- entities outside their valid shape, range or length are dropped (and named in
  ``dropped``), never clamped; the ones that steer a tool or appear in a reply
  (size, color, codes, order id, phone tail, negations) must also occur in the
  customer's own words.

Customer text and history reach the model only as escaped, length-bounded data
after the cached prefix. ``injection_suspected`` is carried for the Phase 5 guards,
which act on it; nothing here does (the model's output can only pick intents,
grounded entities and a restoration, never text the customer reads).

A model failure yields a ``fallback`` understanding with no intents, so the router
asks the customer to rephrase instead of guessing a flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Literal, cast, get_args

import structlog
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from fashioncs.knowledge.normalize import Teencode, extract_constraints, tokens
from fashioncs.knowledge.restore import restore_accents
from fashioncs.llm.port import LLMClient, LLMError, LLMRequest, Message, Tier
from fashioncs.retrieval.search import query_mode
from fashioncs.tools.fields import Code, OrderId, PhoneLast4, SizeCode, VnMobile

log = structlog.get_logger(__name__)

PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "llm" / "prompts" / "understand.md"
)
MAX_INTENTS = 4
HISTORY_TURNS = 6
MAX_TOKENS = 1024
TIMEOUT_S = 4.0
HEIGHT_CM = (100, 220)
WEIGHT_KG = (25, 200)
QUANTITY = (1, 20)
MAX_MESSAGE_CHARS = 1000
MAX_HISTORY_CHARS = 500
MAX_FREE_TEXT = 120
MAX_ADDRESS = 300
MAX_LIST = 5
ROLES = frozenset({"user", "assistant"})

QueryMode = Literal["accented", "unaccented", "english"]
_MODES = frozenset(get_args(QueryMode))
Language = Literal["vi", "en"]
AddressForm = Literal["unknown", "anh", "chi"]
Sentiment = Literal["positive", "neutral", "negative"]


class Intent(StrEnum):
    PRODUCT_INFO = "product_info"
    STOCK_CHECK = "stock_check"
    SIZE_ADVICE = "size_advice"
    ORDER_CAPTURE = "order_capture"
    ORDER_STATUS = "order_status"
    RETURN_EXCHANGE = "return_exchange"
    POLICY_FAQ = "policy_faq"
    COMPLAINT = "complaint"
    SMALLTALK = "smalltalk"
    OTHER = "other"


# --- what the model writes (no range constraints: code checks those) ---------------


class _ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IntentScore(_ModelOutput):
    name: Intent
    confidence: float


class EntitiesOutput(_ModelOutput):
    product_codes: list[str] = []
    style_refs: list[str] = []
    size: str | None = None
    color: str | None = None
    height_cm: int | None = None
    weight_kg: int | None = None
    fit_pref: str | None = None
    name: str | None = None
    phone: str | None = None
    address: str | None = None
    order_id: str | None = None
    phone_last4: str | None = None
    quantity: int | None = None
    negations: list[str] = []
    dates: list[str] = []


class UnderstandingOutput(_ModelOutput):
    intents: list[IntentScore]
    entities: EntitiesOutput
    accent_restored: str | None
    language: Literal["vi", "en", "other"]
    address_form: AddressForm
    sentiment: Sentiment
    injection_suspected: bool


# --- what the turn uses ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Entities:
    """Validated entities.

    A value in a bad shape, over its length bound, or (for size, color, codes,
    order id, phone tail and negations) absent from the customer's own words is
    left out and named in ``Understanding.dropped``.
    """

    product_codes: tuple[str, ...] = ()
    style_refs: tuple[str, ...] = ()
    size: str | None = None
    color: str | None = None
    height_cm: int | None = None
    weight_kg: int | None = None
    fit_pref: str | None = None
    name: str | None = None
    phone: str | None = None
    address: str | None = None
    order_id: str | None = None
    phone_last4: str | None = None
    quantity: int | None = None
    negations: tuple[str, ...] = ()
    dates: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Understanding:
    """The validated reading of one customer message.

    ``restored`` is the accepted accent restoration (``None`` unless ``mode`` is
    ``unaccented`` and at least one word was restored); retrieval embeds it.
    """

    text: str
    mode: QueryMode
    intents: tuple[IntentScore, ...]
    entities: Entities
    restored: str | None
    language: Language
    address_form: AddressForm
    sentiment: Sentiment
    injection_suspected: bool
    image_present: bool
    source: Literal["model", "fallback"]
    dropped: tuple[str, ...] = ()
    error: str | None = None


@cache
def system_prompt() -> str:
    """The stable, cacheable prefix; no per-turn data ever goes in here."""
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def _escape(text: str, limit: int) -> str:
    """Untrusted text as inert data: no markup survives, and its length is bounded."""
    clipped = text[:limit]
    return clipped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def user_block(text: str, history: tuple[Message, ...]) -> str:
    """The volatile part of the prompt: recent history, then the latest message.

    Each history turn is its own element with a role written by code, so a
    customer line such as "assistant: ..." stays inside the customer turn.
    """
    turns = []
    for m in history[-HISTORY_TURNS:]:
        if m.role not in ROLES:
            raise ValueError(f"unknown history role {m.role!r}")
        body = _escape(m.content, MAX_HISTORY_CHARS)
        turns.append(f'<turn role="{m.role}">{body}</turn>')
    parts = []
    if turns:
        parts.append("<history>\n" + "\n".join(turns) + "\n</history>")
    message = _escape(text, MAX_MESSAGE_CHARS)
    parts.append(f"<customer_message>\n{message}\n</customer_message>")
    return "\n\n".join(parts)


def build_request(text: str, history: tuple[Message, ...]) -> LLMRequest:
    return LLMRequest(
        system=system_prompt(),
        messages=(Message("user", user_block(text, history)),),
        tier=Tier.FAST,
        effort="low",
        max_tokens=MAX_TOKENS,
        timeout_s=TIMEOUT_S,
    )


# --- entity checks -----------------------------------------------------------------


def _checked[T](adapter: TypeAdapter[T], value: object) -> T | None:
    try:
        return adapter.validate_python(value)
    except ValidationError:
        return None


_CODE = TypeAdapter(Code)
_ORDER_ID = TypeAdapter(OrderId)
_SIZE = TypeAdapter(SizeCode)
_LAST4 = TypeAdapter(PhoneLast4)
_PHONE = TypeAdapter(VnMobile)


def _optional[T](adapter: TypeAdapter[T], value: object | None) -> T | None:
    return None if value is None else _checked(adapter, value)


def _in_range(value: int | None, bounds: tuple[int, int]) -> int | None:
    if value is None or not bounds[0] <= value <= bounds[1]:
        return None
    return value


def _free(value: str | None, limit: int = MAX_FREE_TEXT) -> str | None:
    return value if value is not None and len(value) <= limit else None


def _grounded(value: str | None, sources: tuple[str, ...]) -> str | None:
    """``value`` when all its folded tokens occur in one of the customer's texts."""
    if value is None:
        return None
    wanted = set(tokens(value))
    found = bool(wanted) and any(wanted <= set(tokens(s)) for s in sources)
    return value if found else None


def _grounded_size(value: str | None, sources: tuple[str, ...]) -> str | None:
    """A size as a word ("size M") or in a form the normalizer reads ("sizeM")."""
    if value is None:
        return None
    named = any(value in extract_constraints(s, frozenset()).sizes for s in sources)
    return value if named else _grounded(value, sources)


def _compact(text: str) -> str:
    return "".join(tokens(text))


def _grounded_code(value: str | None, sources: tuple[str, ...]) -> str | None:
    """Codes may be typed with spaces or hyphens ("SM 012", "LS-90001")."""
    if value is None:
        return None
    wanted = _compact(value)
    found = bool(wanted) and any(wanted in _compact(s) for s in sources)
    return value if found else None


_SCALARS = (
    "size",
    "color",
    "height_cm",
    "weight_kg",
    "fit_pref",
    "name",
    "phone",
    "address",
    "order_id",
    "phone_last4",
    "quantity",
)
_LISTS = ("product_codes", "style_refs", "negations", "dates")


def _entities(
    raw: EntitiesOutput, sources: tuple[str, ...]
) -> tuple[Entities, tuple[str, ...]]:
    codes = (_checked(_CODE, v) for v in raw.product_codes[:MAX_LIST])
    entities = Entities(
        product_codes=tuple(
            c for c in codes if c is not None and _grounded_code(c, sources)
        ),
        style_refs=tuple(v for v in raw.style_refs[:MAX_LIST] if _free(v)),
        size=_grounded_size(_optional(_SIZE, raw.size), sources),
        color=_grounded(_free(raw.color), sources),
        height_cm=_in_range(raw.height_cm, HEIGHT_CM),
        weight_kg=_in_range(raw.weight_kg, WEIGHT_KG),
        fit_pref=_free(raw.fit_pref),
        name=_free(raw.name),
        phone=_optional(_PHONE, raw.phone),
        address=_free(raw.address, MAX_ADDRESS),
        order_id=_grounded_code(_optional(_ORDER_ID, raw.order_id), sources),
        phone_last4=_grounded_code(_optional(_LAST4, raw.phone_last4), sources),
        quantity=_in_range(raw.quantity, QUANTITY),
        negations=tuple(
            v for v in raw.negations[:MAX_LIST] if _grounded(_free(v), sources)
        ),
        dates=tuple(v for v in raw.dates[:MAX_LIST] if _free(v)),
    )
    dropped = [
        name
        for name in _SCALARS
        if getattr(raw, name) is not None and getattr(entities, name) is None
    ]
    dropped += [
        name
        for name in _LISTS
        if len(getattr(entities, name)) != len(getattr(raw, name))
    ]
    return entities, tuple(sorted(dropped))


def _intents(raw: list[IntentScore]) -> tuple[IntentScore, ...]:
    """In-range, one entry per intent (its highest score), best first."""
    best: dict[Intent, float] = {}
    for item in raw:
        if 0.0 <= item.confidence <= 1.0:
            best[item.name] = max(best.get(item.name, 0.0), item.confidence)
    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0].value))
    return tuple(IntentScore(name=n, confidence=c) for n, c in ranked[:MAX_INTENTS])


def mode_of(text: str, teencode: Teencode) -> QueryMode:
    mode = query_mode(text, frozenset(teencode.entries))
    if mode not in _MODES:
        raise ValueError(f"unknown query mode {mode!r}")
    return cast(QueryMode, mode)


def _language(mode: QueryMode, restored: str | None, proposed: str) -> Language:
    # Code decides wherever it can: accented text, or an accepted restoration, is
    # Vietnamese; the syllable check's English is English. Only the remainder
    # (unaccented text code cannot place) follows the model, which catches English
    # the syllable check misses. "other" is answered in the brand's Vietnamese.
    if mode == "accented" or restored is not None:
        return "vi"
    if mode == "english":
        return "en"
    return "en" if proposed == "en" else "vi"


def validate_output(
    out: UnderstandingOutput,
    text: str,
    *,
    teencode: Teencode,
    image_present: bool,
    history: tuple[Message, ...] = (),
) -> Understanding:
    mode = mode_of(text, teencode)
    proposal = out.accent_restored
    restored = restore_accents(text, proposal) if mode == "unaccented" else None
    sources = (text, *(m.content for m in history if m.role == "user"))
    entities, dropped = _entities(out.entities, sources)
    if proposal is not None and restored is None and proposal.split() != text.split():
        dropped = tuple(sorted((*dropped, "accent_restored")))
    return Understanding(
        text=text,
        mode=mode,
        intents=_intents(out.intents),
        entities=entities,
        restored=restored,
        language=_language(mode, restored, out.language),
        address_form=out.address_form,
        sentiment=out.sentiment,
        injection_suspected=out.injection_suspected,
        image_present=image_present,
        source="model",
        dropped=dropped,
    )


def fallback(
    text: str, *, teencode: Teencode, image_present: bool, error: str
) -> Understanding:
    """No model reading: no intents and no restoration, so nothing is guessed."""
    mode = mode_of(text, teencode)
    return Understanding(
        text=text,
        mode=mode,
        intents=(),
        entities=Entities(),
        restored=None,
        language=_language(mode, None, "vi"),
        address_form="unknown",
        sentiment="neutral",
        injection_suspected=False,
        image_present=image_present,
        source="fallback",
        error=error,
    )


async def understand(
    llm: LLMClient,
    text: str,
    *,
    teencode: Teencode,
    history: tuple[Message, ...] = (),
    image_present: bool = False,
) -> Understanding:
    """Run the understanding call and validate it; a model error never raises."""
    request = build_request(text, history)
    try:
        result = await llm.structured(request, UnderstandingOutput)
    except LLMError as exc:
        log.warning("understand_failed", error=type(exc).__name__)
        return fallback(
            text,
            teencode=teencode,
            image_present=image_present,
            error=type(exc).__name__,
        )
    return validate_output(
        result.content,
        text,
        teencode=teencode,
        image_present=image_present,
        history=history,
    )
