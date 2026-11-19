"""structlog JSON logging with per-turn context and a PII mask.

``trace_id``, ``conversation_id`` and ``turn_id`` are bound through contextvars so
every log line inside a turn carries them without threading arguments through.

The PII processor is a Phase 0 stub that masks Vietnamese phone numbers in log
values; full redaction (names, addresses, emails) lands in Phase 5. It covers
structlog output only: stdlib loggers (alembic, sqlalchemy) bypass it.
"""

from __future__ import annotations

import io
import logging
import re
import sys
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from typing import Any, TextIO

import structlog

# Vietnamese phone numbers: +84 / 0084 / 84 / 0 prefix, then 9 digits, with short
# runs of separators (space . - parentheses) between digits. "/" is not a separator
# and a match may not run into ":", so dates and times ("09/11/2026 10:30",
# "09-11-2026 10:30") are not mistaken for phone numbers.
_SEP = r"[\s.()\-]{0,3}"
_VN_PHONE = re.compile(
    rf"(?<![\d:])(?:\+84|0084|84|0){_SEP}(?:\d{_SEP}){{8}}\d(?![\d:])"
)
PHONE_MASK = "[phone]"
_PRIMITIVES = (str, bool, float, type(None))


def mask_phones(text: str) -> str:
    """Replace Vietnamese phone numbers in ``text`` with a fixed mask."""
    return _VN_PHONE.sub(PHONE_MASK, text)


def _redact(value: Any) -> Any:
    """Mask phones anywhere in a log value; never raises."""
    if isinstance(value, str):
        return mask_phones(value)
    if isinstance(value, _PRIMITIVES):
        return value
    if isinstance(value, int):
        masked = mask_phones(str(value))
        return value if masked == str(value) else masked
    # Exact container types only: subclasses (NamedTuple, custom lists) may not
    # accept an iterable in their constructor, so they fall through to str().
    if type(value) is dict:
        return {k: _redact(v) for k, v in value.items()}
    if type(value) in (list, tuple, set, frozenset):
        return [_redact(v) for v in value]
    # Unknown objects (exceptions, models) would be rendered with repr by the JSON
    # renderer, unmasked; render them here instead.
    return mask_phones(str(value))


def redact_pii(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: mask PII in every value, nested ones included."""
    for key, value in list(event_dict.items()):
        event_dict[key] = _redact(value)
    return event_dict


def _utf8_stdout() -> TextIO:
    # Vietnamese text in a JSON line must not crash on a cp1252 Windows console.
    stream = sys.stdout
    if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower() != "utf-8":
        stream.reconfigure(encoding="utf-8")
    return stream


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    """Configure structlog to emit one JSON object per line."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            redact_pii,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level]
        ),
        logger_factory=structlog.PrintLoggerFactory(stream or _utf8_stdout()),
        cache_logger_on_first_use=False,
    )


@contextmanager
def turn_context(
    *, trace_id: str, conversation_id: str, turn_id: str
) -> Iterator[None]:
    """Bind turn identifiers for every log line emitted inside the block."""
    tokens = structlog.contextvars.bind_contextvars(
        trace_id=trace_id, conversation_id=conversation_id, turn_id=turn_id
    )
    try:
        yield
    finally:
        structlog.contextvars.reset_contextvars(**tokens)
