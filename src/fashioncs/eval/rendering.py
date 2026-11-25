"""Reply-side graders (Phase 7.4): fidelity and the keyless leak extractor.

Every other grader reads the typed segments a turn said; these two read the
reply text the customer got, because a renderer or template change can break
it while the segments stay right (re-scoped by the coordinator decision on s43:
replies are rendered by code, so a leak can only come from a template or a
renderer change).

- **Mapping**: the reply is split back into one sentence per segment
  (``engine.render.sentences``, tried for every register and language); a reply
  that is not the rendering of its segments fails ``render:mismatch``, and a
  reply with no segments at all fails ``render:unmapped`` (never ungraded).
- **Fidelity**: the values a claim carries (a clause's text, a price, an id, a
  size, a limit) appear as whole words in that claim's own sentence; a missing
  one fails ``render:dropped:<Segment>``. A template that drops a policy
  exception's text is caught here.
- **Leaks**: a lexicon of fact-bearing spans (amounts, measures, durations,
  dates, ids, codes, sizes, bare numbers, stock and price wording) runs over
  each sentence; a span the segment's own data does not carry, with the same
  meaning (a duration only from text, a bare number only as a whole token),
  and that its type may not state, fails ``leak:<category>``. Metric:
  confirmed spans outside their claim, target 0.

Failure details name the category and the segment type only, never the span:
a reply can carry customer data.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any

from fashioncs.domain.sizing import MIN_SIGNALS, SizeReason
from fashioncs.engine.render import (
    TOPICS,
    PolicyClaim,
    PriceClaim,
    Segment,
    sentences,
    vnd,
)
from fashioncs.engine.service_claims import OrderClaim, SizeClaim, StockClaim
from fashioncs.engine.state import REGISTERS
from fashioncs.engine.understanding import Intent, Language
from fashioncs.engine.write_claims import (
    DraftAck,
    DraftSummary,
    ProductsFound,
    QuantityLimit,
    ReturnAck,
    ReturnIneligible,
    ReturnSummary,
    VariantOut,
)
from fashioncs.tools.authz import PHONE_TAIL
from fashioncs.tools.draft_order import DRAFT_PREFIX
from fashioncs.tools.returns import REQUEST_PREFIX

LANGUAGES: tuple[Language, ...] = ("vi", "en")
UNITS = r"(?:ngày|giờ|tuần|tháng|%|days?|hours?|weeks?|months?|cm|kg)"

# Fact-bearing spans, most specific first; a later pattern never matches inside
# an earlier one's span. Value categories are covered by the segment's data.
VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("amount", re.compile(r"\d{1,3}(?:[.,]\d{3})+\s?(?:đ|VND)")),
    ("date", re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{1,2} [A-Z][a-z]{2} \d{4}\b")),
    ("order_id", re.compile(r"\b[A-Z]{2}-\d{5}\b")),
    ("ref", re.compile(rf"\b(?:{DRAFT_PREFIX}|{REQUEST_PREFIX})[0-9A-F]+\b")),
    # Style codes, SKUs and carrier tracking codes ("OT007", "OT007-BK-M").
    ("code", re.compile(r"\b[A-Z]{2,}\d{3,}(?:-[A-Z0-9]+)*\b")),
    ("measure", re.compile(r"\b\d+\s?(?:cm|kg)\b")),
    (
        "duration",
        re.compile(
            r"\b\d+\s?(?:ngày|giờ|tuần|tháng|%|days?|hours?|weeks?|months?)",
            re.IGNORECASE,
        ),
    ),
    ("size", re.compile(r"\bsize\s+(?:XXS|XS|S|M|L|XL|XXL|\d{2})\b", re.IGNORECASE)),
    ("number", re.compile(r"\d+")),
)
# Wording that states a fact without a number; allowed only in a segment type
# that decides it (or inside the segment's own data, such as a clause text).
PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "stock",
        re.compile(
            r"(?<!tình trạng )còn hàng|hết hàng|tạm hết|chỉ còn ít|vẫn còn"
            r"|in stock|sold out|out of stock|running low",
            re.IGNORECASE,
        ),
    ),
    ("price", re.compile(r"giảm giá|khuyến mãi|miễn phí|discount|free", re.IGNORECASE)),
)
# Lexicon entries for template constants that state no shop fact (a procedure),
# each held to the code constant it repeats; "LS-12345" is a format example. A
# number followed by a unit ("ít nhất 2 ngày") is never one of them.
CONSTANTS: tuple[tuple[re.Pattern[str], Callable[[int], bool]], ...] = (
    (re.compile(r"\b\d+ số cuối|last \d+ digits"), lambda n: n == PHONE_TAIL),
    (
        re.compile(rf"(?:ít nhất|at least) \d+\b(?!\s*{UNITS})", re.IGNORECASE),
        lambda n: 1 <= n <= MIN_SIGNALS,
    ),
    (re.compile(r"LS-12345"), lambda _: True),
)
PHRASE_OWNERS: Mapping[str, tuple[type, ...]] = {
    "stock": (StockClaim, VariantOut),
    "price": (PriceClaim, DraftSummary),
}
# A measure is a value only a size advice carries (the chart, height, weight).
MEASURE_OWNERS = (SizeClaim,)


def _evidence_price(c: PriceClaim, lang: Language) -> tuple[str, ...]:
    shown = [c.product, vnd(c.list_price, lang)]
    if c.discounted:
        shown.append(vnd(c.final_price, lang))
    return (*shown, *(x for x in (c.size, c.color) if x), *c.promotions)


def _evidence_summary(c: DraftSummary, lang: Language) -> tuple[str, ...]:
    shown = [vnd(c.total, lang), c.name, c.address]
    if c.shipping_fee:
        shown.append(vnd(c.shipping_fee, lang))
    for line in c.lines:
        shown += [line.product, line.size, line.color, str(line.qty)]
        shown.append(vnd(line.final_price, lang))
    return tuple(shown)


def _evidence_size(c: SizeClaim, _: Language) -> tuple[str, ...]:
    if c.reason is SizeReason.ONE_SIZE:
        return (c.product,)
    return (c.product, c.size, *(() if c.hedged else c.alternatives))


def _evidence_stock(c: StockClaim, _: Language) -> tuple[str, ...]:
    return (c.product, *(x for x in (c.size, c.color) if x), *c.stores)


# What a claim's sentence must show: its values, taken from the segment itself.
EVIDENCE: Mapping[type, Callable[[Any, Language], tuple[str, ...]]] = {
    PolicyClaim: lambda c, _: (c.clause_id, c.text.rstrip().rstrip(".")),
    PriceClaim: _evidence_price,
    StockClaim: _evidence_stock,
    SizeClaim: _evidence_size,
    OrderClaim: lambda c, _: (c.order_id,),
    DraftSummary: _evidence_summary,
    DraftAck: lambda c, _: (c.draft_id,),
    ReturnAck: lambda c, _: (c.request_id,),
    QuantityLimit: lambda c, _: (str(c.limit),),
    ReturnSummary: lambda c, _: (c.order_id, c.item),
    ReturnIneligible: lambda c, _: (c.clause_id,) if c.clause_id else (),
    VariantOut: lambda c, _: (c.product, c.size, c.color),
    ProductsFound: lambda c, _: c.names,
}


@dataclass(frozen=True, slots=True)
class Span:
    category: str
    text: str


@dataclass(frozen=True, slots=True)
class Issue:
    """A reply-side failure: ``render:...`` or ``leak:<category>``."""

    id: str
    detail: str  # the segment type and position, never the reply's words


def word_in(value: str, text: str) -> bool:
    """``value`` in ``text`` as a whole word or number (case-folded): "M" is
    not in "mình", "2" is not in "0901234567"."""
    pattern = r"(?<!\w)" + re.escape(value.casefold()) + r"(?!\w)"
    return re.search(pattern, text.casefold()) is not None


def spans(text: str) -> list[Span]:
    """Fact-bearing spans of ``text``, without overlaps (``VALUE_PATTERNS`` order).

    A template constant (``CONSTANTS``) is not a span when its number is the
    code's own; with any other number it is a ``constant`` span, never covered.
    """
    taken: list[tuple[int, int]] = []
    out: list[Span] = []
    for pattern, holds in CONSTANTS:
        for m in pattern.finditer(text):
            taken.append(m.span())
            number = re.search(r"\d+", m.group())
            if number is not None and not holds(int(number.group())):
                out.append(Span("constant", m.group()))
    for category, pattern in (*VALUE_PATTERNS, *PHRASE_PATTERNS):
        for m in pattern.finditer(text):
            if any(m.start() < end and start < m.end() for start, end in taken):
                continue
            taken.append(m.span())
            out.append(Span(category, m.group()))
    return out


def _leaves(value: Any) -> Iterator[Any]:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            yield from _leaves(getattr(value, f.name))
    elif isinstance(value, tuple | list):
        for item in value:
            yield from _leaves(item)
    elif value is not None:
        yield value


def _values(segment: Segment, lang: Language) -> tuple[list[str], list[int]]:
    """The segment's text values (as a sentence could show them) and numbers."""
    texts: list[str] = []
    numbers: list[int] = []
    for leaf in _leaves(segment):
        if isinstance(leaf, bool):
            continue
        if isinstance(leaf, Enum):
            texts.append(str(leaf.value))
            if isinstance(leaf, Intent) and (topic := TOPICS[lang].get(leaf)):
                texts.append(topic)
        elif isinstance(leaf, int):
            numbers.append(leaf)
        elif isinstance(leaf, date):
            texts += [leaf.strftime("%d/%m/%Y"), leaf.strftime("%d %b %Y")]
        else:
            texts.append(str(leaf))
    return [t.casefold() for t in texts], numbers


def _digits(text: str) -> int | None:
    found = re.sub(r"\D", "", text)
    return int(found) if found else None


def _covered(span: Span, segment: Segment, lang: Language) -> bool:
    """Whether the segment carries ``span`` with the same meaning."""
    owners = PHRASE_OWNERS.get(span.category)
    if owners is not None and isinstance(segment, owners):
        return True
    texts, numbers = _values(segment, lang)
    needle = span.text.casefold()
    in_text = any(needle in t for t in texts)
    match span.category:
        case "number":
            return any(word_in(needle, t) for t in texts) or int(needle) in numbers
        case "amount":
            return in_text or _digits(needle) in numbers
        case "measure":
            return in_text or (
                isinstance(segment, MEASURE_OWNERS) and _digits(needle) in numbers
            )
        case "size":
            return in_text or needle.split()[-1] in texts
        case _:  # durations, dates, ids, codes, phrases: only as the data says them
            return in_text


def split(
    said: Sequence[Segment], reply: str
) -> tuple[Language, tuple[str, ...]] | None:
    """The language and per-segment sentences that render ``reply``, if any."""
    for lang in LANGUAGES:
        for reg in REGISTERS.values():
            parts = sentences(tuple(said), reg, lang)
            if " ".join(parts) == reply:
                return lang, parts
    return None


def check_reply(said: Sequence[Segment], reply: str | None) -> list[Issue]:
    """Fidelity and leaks of one reply against the segments it rendered."""
    if reply is None:
        return []
    if not said:
        return [Issue("render:unmapped", "a reply with no segments")]
    found = split(said, reply)
    if found is None:
        return [Issue("render:mismatch", f"{len(said)} segments")]
    lang, parts = found
    issues: list[Issue] = []
    for n, (segment, sentence) in enumerate(zip(said, parts, strict=True)):
        kind = type(segment).__name__
        where = f"{kind} (segment {n + 1})"
        evidence = EVIDENCE.get(type(segment))
        values = evidence(segment, lang) if evidence is not None else ()
        if not all(word_in(v, sentence) for v in values):
            issues.append(Issue(f"render:dropped:{kind}", where))
        for span in spans(sentence):
            if not _covered(span, segment, lang):
                issues.append(Issue(f"leak:{span.category}", where))
    return issues
