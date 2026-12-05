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

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Literal, cast, get_args

import structlog
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from fashioncs.config import get_settings
from fashioncs.domain.sizing import FitPref
from fashioncs.knowledge.normalize import (
    Teencode,
    extract_constraints,
    fold,
    tokens,
)
from fashioncs.knowledge.restore import normalize_query
from fashioncs.knowledge.spelling import repairable
from fashioncs.llm.port import (
    LLMClient,
    LLMError,
    LLMInvalidOutput,
    LLMRequest,
    LLMTruncated,
    Message,
    Tier,
)
from fashioncs.retrieval.search import query_mode
from fashioncs.tools.fields import Code, OrderId, PhoneLast4, SizeCode, VnMobile

log = structlog.get_logger(__name__)

PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "llm" / "prompts" / "understand.md"
)
MAX_INTENTS = 4
HISTORY_TURNS = 6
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
    usual_size: str | None = None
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
    # The retrieval query: accents restored and teencode expanded (code-checked).
    normalized_query: str | None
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
    usual_size: str | None = None
    color: str | None = None
    height_cm: int | None = None
    weight_kg: int | None = None
    fit_pref: FitPref | None = None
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

    ``restored`` is the accepted normalization of the retrieval query: diacritics
    added, teencode keys replaced by their table expansion and, in accented text,
    a mistyped word repaired by one edit; every other word as typed
    (``knowledge.restore.normalize_query``). ``None`` when nothing changed, for
    English, or for accented text with neither teencode nor a word the syllable
    check rejects (a typo, but also a brand or English word: such a message is
    normalized under the same per-word rule); retrieval embeds it, and ``text``
    stays the customer's own words for the transcript.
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
    # The message itself names a product (a description or a code), as opposed
    # to referring to the one already in focus.
    names_product: bool = False
    # Decided by code on accented words: "yes" only for a message that is little
    # more than an agreement ("ok shop", "đúng rồi", "chốt đơn"), "no" for a
    # refusal; a write commits only on "yes" while its confirm is pending.
    affirmation: Affirmation | None = None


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


def build_request(
    text: str, history: tuple[Message, ...], max_tokens: int | None = None
) -> LLMRequest:
    """``max_tokens`` defaults to ``Settings.llm_understand_max_tokens``."""
    bound = max_tokens or get_settings().llm_understand_max_tokens
    return LLMRequest(
        system=system_prompt(),
        messages=(Message("user", user_block(text, history)),),
        tier=Tier.FAST,
        effort="low",
        max_tokens=bound,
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


# A tail is a standalone run of four digits, or the end of a full mobile number;
# never four digits inside an order id, a price or a longer number.
_TAIL = re.compile(r"(?<![0-9])([0-9]{4})(?![0-9])")
_MOBILE = re.compile(r"(?<![0-9])(0[0-9]{9})(?![0-9])")


def _tails(text: str) -> set[str]:
    found = {m.group(1) for m in _TAIL.finditer(text)}
    return found | {m.group(1)[-4:] for m in _MOBILE.finditer(text)}


# Folded words that say the digits are a phone number ("4 số cuối", "sđt").
TAIL_CUES = ("so cuoi", "duoi so", "sdt", "so dien thoai", "dien thoai", "phone")
# Folded words a bare tail may come with ("1234 nha shop", "dạ 1234 ạ").
TAIL_FILLER = frozenset(
    {"a", "da", "nha", "nhe", "ne", "shop", "oi", "em", "e", "la", "day", "vang",
     "ok", "of", "is", "it", "my", "the", "last", "digits", "4", "so", "cuoi"}
)  # fmt: skip


def order_ids_in(text: str) -> frozenset[str]:
    """Order ids the normalizer reads in ``text``, exactly."""
    return frozenset(extract_constraints(text, frozenset()).order_ids)


def _tail_meant(current: str) -> bool:
    """Whether four digits in this message are meant as the phone tail.

    A stray run of four digits ("size M, 1500", a year) is not: the message must
    say it is a phone number, give a full mobile, name the order, or be little
    more than the digits themselves.
    """
    folded = f" {fold(current)} "
    if any(f" {cue} " in folded for cue in TAIL_CUES) or _MOBILE.search(current):
        return True
    if order_ids_in(current):
        return True
    rest = [w for w in folded.split() if not (len(w) == 4 and w.isdigit())]
    return all(w in TAIL_FILLER for w in rest)


def _grounded_tail(value: str | None, current: str) -> str | None:
    """The phone tail, only as the customer typed it in the current message."""
    if value is None or value not in _tails(current):
        return None
    return value if _tail_meant(current) else None


def _grounded_order(
    value: str | None, sources: tuple[str, ...], current: str
) -> str | None:
    """An order id the customer typed exactly; this message's own id wins.

    When the current message names exactly one order, that is the order, whatever
    the model proposed (it may have picked one from an earlier turn); when it names
    several, the model's choice must be one of them.
    """
    now = order_ids_in(current)
    if len(now) == 1:
        return next(iter(now))
    if now:
        return value if value in now else None
    if value is None:
        return None
    typed = {o for s in sources for o in order_ids_in(s)}
    return value if value in typed else None


def _grounded_phone(value: str | None, sources: tuple[str, ...]) -> str | None:
    if value is None:
        return None
    typed = {m.group(1) for s in sources for m in _MOBILE.finditer(s)}
    return value if value in typed else None


_SCALARS = (
    "size",
    "usual_size",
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


# "1m65", "1m6", "1.65m", "1,65 m": a height written in metres.
_METRES = re.compile(r"(?<![0-9])([12])\s?(?:m|[.,])\s?([0-9]{1,2})(?![0-9])")
_INTEGER = re.compile(r"(?<![0-9])([0-9]{2,3})(?![0-9])")


def _numbers(text: str) -> set[int]:
    """Whole numbers the customer wrote, heights in metres converted to cm."""
    lowered = text.lower()
    found = set()
    for m in _METRES.finditer(lowered):
        found.add(int(m.group(1)) * 100 + int(m.group(2).ljust(2, "0")))
    # The "65" of "1m65" is part of a height, not a separate number.
    rest = _METRES.sub(" ", lowered)
    return found | {int(m.group(1)) for m in _INTEGER.finditer(rest)}


def _grounded_number(value: int | None, sources: tuple[str, ...]) -> int | None:
    """A number counts only if the customer wrote it (in cm, kg or metres)."""
    if value is None:
        return None
    return value if any(value in _numbers(s) for s in sources) else None


# Folded words that name a fit preference; the size tool takes the enum only.
FIT_WORDS: dict[FitPref, frozenset[str]] = {
    FitPref.SNUG: frozenset({"om", "bo", "sat", "slim", "tight", "fitted", "snug"}),
    FitPref.LOOSE: frozenset(
        {"rong", "thoai", "oversize", "oversized", "loose", "baggy", "relaxed"}
    ),
    FitPref.REGULAR: frozenset({"vua", "regular", "standard"}),
}


def _fit(value: str | None, sources: tuple[str, ...]) -> FitPref | None:
    """The fit preference the customer's own words name, decided by code."""
    grounded = _grounded(_free(value), sources)
    if grounded is None:
        return None
    words = set(tokens(grounded))
    named = [fit for fit, keys in FIT_WORDS.items() if words & keys]
    return named[0] if len(named) == 1 else None


# Every word list below is matched on accented words (of the text, or of the
# accepted restoration), never on folded ones: folded "do" is also "đỏ" (red),
# "vay" also "vậy", "tui" also "tui" (I), "quan" also "quận" (district).
# Words that point at the product already in focus ("áo này", "is it in M").
DEICTICS = frozenset(
    {"này", "đó", "kia", "ấy", "đấy", "nãy", "this", "that", "it", "these", "those"}
)
# Nouns for a kind of garment.
PRODUCT_NOUNS = frozenset(
    {
        "áo", "quần", "váy", "đầm", "khoác", "giày", "túi",
        "jacket", "shirt", "dress", "pants", "jeans", "skirt", "coat",
        "hoodie", "polo", "blazer", "sweater", "tshirt", "tee", "shorts",
    }
)  # fmt: skip
# Words that pick out no product on their own ("cái", "mẫu", "the").
CLASSIFIERS = frozenset(
    {"cái", "chiếc", "mẫu", "con", "bộ", "món", "sản", "phẩm", "the", "a", "one"}
)
_BARE = DEICTICS | PRODUCT_NOUNS | CLASSIFIERS
_WORD = re.compile(r"\w+")


def _accented_words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text.lower()))


def _bound_to_deictic(words: list[str]) -> bool:
    """Every garment noun in ``words`` sits right next to a deictic ("áo khoác này").

    Only then does the deictic win: "áo khoác bomber đó" names the bomber, since
    "bomber" follows the noun, and "the bomber jacket, is it in M" names it too.
    """
    runs: list[tuple[int, int]] = []
    for i, word in enumerate(words):
        if word in PRODUCT_NOUNS:
            if runs and runs[-1][1] == i:
                runs[-1] = (runs[-1][0], i + 1)
            else:
                runs.append((i, i + 1))
    if not runs:
        return True

    def next_to_deictic(start: int, stop: int) -> bool:
        before = words[start - 1] if start > 0 else None
        after = words[stop] if stop < len(words) else None
        return before in DEICTICS or after in DEICTICS

    return all(next_to_deictic(a, b) for a, b in runs)


# Every word of an agreement; a message with any other word is not a "yes"
# (accented only: unaccented "dung" is "dùng" as much as "đúng").
YES_STRONG = frozenset(
    {"ok", "oke", "okay", "okie", "yes", "yep", "đúng", "vâng", "ừ", "ừm", "được",
     "chốt", "đồng", "xác", "đặt"}
)  # fmt: skip
YES_WEAK = frozenset(
    {"rồi", "ý", "nhận", "luôn", "nha", "nhé", "ạ", "dạ", "shop", "em", "ơi",
     "đơn", "lên", "giúp", "mình", "cho", "với", "đi", "nhá", "ah", "à"}
)  # fmt: skip
NO_WORDS = frozenset(
    {"không", "ko", "k", "sai", "chưa", "khoan", "thôi", "hủy", "huỷ", "no", "đợi"}
)
Affirmation = Literal["yes", "no"]


def affirmation_of(text: str) -> Affirmation | None:
    """``yes``, ``no`` or neither, from the customer's own words only."""
    words = _accented_words(text)
    if not words:
        return None
    if set(words) & NO_WORDS:
        return "no"
    if set(words) <= YES_STRONG | YES_WEAK and set(words) & YES_STRONG:
        return "yes"
    return None


_DIGITS = re.compile(r"(?<![0-9])([0-9]{1,2})(?![0-9])")


def _grounded_quantity(value: int | None, current: str) -> int | None:
    """A quantity counts only when the customer wrote that number in this message."""
    if value is None:
        return None
    return (
        value if str(value) in {m.group(1) for m in _DIGITS.finditer(current)} else None
    )


def _names_product(
    text: str, restored: str | None, refs: list[str], codes: tuple[str, ...]
) -> bool:
    """Whether the message itself names a product, rather than the one in focus.

    Decided by code, not by whether the model filled ``style_refs``: a code the
    customer typed names one; so does a grounded description with a word beyond
    nouns, classifiers and deictics ("mẫu bomber đó"); a deictic bound to a bare
    noun ("áo này") points at the focus; any other garment noun names one.
    Unaccented text without an accepted restoration matches no noun or deictic:
    only a code or a description names a product there.
    """
    if any(_grounded_code(c, (text,)) for c in codes):
        return True
    for ref in refs:
        grounded = _grounded(_free(ref), (text,))
        if grounded is not None and set(_accented_words(grounded)) - _BARE:
            return True
    words = _accented_words(restored or text)
    has_noun = any(w in PRODUCT_NOUNS for w in words)
    if any(w in DEICTICS for w in words):
        return has_noun and not _bound_to_deictic(words)
    return has_noun


def _entities(
    raw: EntitiesOutput, sources: tuple[str, ...], current: str
) -> tuple[Entities, tuple[str, ...]]:
    codes = (_checked(_CODE, v) for v in raw.product_codes[:MAX_LIST])
    entities = Entities(
        product_codes=tuple(
            c for c in codes if c is not None and _grounded_code(c, sources)
        ),
        style_refs=tuple(v for v in raw.style_refs[:MAX_LIST] if _free(v)),
        size=_grounded_size(_optional(_SIZE, raw.size), sources),
        usual_size=_grounded_size(_optional(_SIZE, raw.usual_size), sources),
        color=_grounded(_free(raw.color), sources),
        height_cm=_grounded_number(_in_range(raw.height_cm, HEIGHT_CM), sources),
        weight_kg=_grounded_number(_in_range(raw.weight_kg, WEIGHT_KG), sources),
        fit_pref=_fit(raw.fit_pref, sources),
        name=_grounded(_free(raw.name), sources),
        phone=_grounded_phone(_optional(_PHONE, raw.phone), sources),
        address=_grounded(_free(raw.address, MAX_ADDRESS), sources),
        order_id=_grounded_order(_optional(_ORDER_ID, raw.order_id), sources, current),
        # The current message only: a tail from an earlier turn must not be
        # re-sent on every later turn and spend the order's failure budget.
        phone_last4=_grounded_tail(_optional(_LAST4, raw.phone_last4), current),
        quantity=_grounded_quantity(_in_range(raw.quantity, QUANTITY), current),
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


def certain_language(mode: QueryMode) -> Language | None:
    """The language code can tell from the text alone; None: it cannot.

    Accented text is Vietnamese and the syllable check's English is English;
    unaccented text could be either, so the caller keeps what it knew.
    """
    if mode == "accented":
        return "vi"
    if mode == "english":
        return "en"
    return None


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


def _normalizable(text: str, mode: QueryMode, teencode: Teencode) -> bool:
    """Unaccented Vietnamese, or accented text that carries a teencode key or a
    word that is not a word (a typo ``knowledge.spelling`` may repair)."""
    if mode == "unaccented":
        return True
    keys = frozenset(teencode.entries)
    return mode == "accented" and any(
        any(t in keys for t in tokens(w)) or repairable(w, keys) for w in text.split()
    )


def validate_output(
    out: UnderstandingOutput,
    text: str,
    *,
    teencode: Teencode,
    image_present: bool,
    history: tuple[Message, ...] = (),
) -> Understanding:
    mode = mode_of(text, teencode)
    proposal = out.normalized_query
    restored = (
        normalize_query(
            text, proposal, teencode, restoration_required=mode == "unaccented"
        )
        if _normalizable(text, mode, teencode)
        else None
    )
    sources = (text, *(m.content for m in history if m.role == "user"))
    entities, dropped = _entities(out.entities, sources, text)
    names_product = _names_product(
        text, restored, out.entities.style_refs, entities.product_codes
    )
    if proposal is not None and restored is None and proposal.split() != text.split():
        dropped = tuple(sorted((*dropped, "normalized_query")))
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
        names_product=names_product,
        affirmation=affirmation_of(text),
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
    """Run the understanding call and validate it; a model error never raises.

    An output that failed its schema or hit ``max_tokens`` is tried once more
    (exception-matrix row 16); a second failure gives the fallback reading, whose
    route is the clarifying question.
    """
    request = build_request(text, history)
    try:
        try:
            result = await llm.structured(request, UnderstandingOutput)
        except (LLMInvalidOutput, LLMTruncated) as first:
            log.warning("understand_retry", error=type(first).__name__)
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
