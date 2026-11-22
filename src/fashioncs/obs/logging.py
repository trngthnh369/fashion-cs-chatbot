"""structlog JSON logging under an allowlist, with per-turn context.

``trace_id``, ``conversation_id`` and ``turn_id`` are bound through contextvars so
every log line inside a turn carries them without threading arguments through.

Logs carry ids, hashes, codes, counts and timings, never message text, a name,
a phone or an address (phase-05 "Data boundaries"). The guarantee rests on the
keys; the value check is the backstop:

- **Keys:** only the keys in ``LOG_KEYS`` keep their value; any other key is
  logged as ``[redacted]``. Every key there is filled from code (an id, a code,
  a count), never from customer text; a test checks every log call in ``src``
  against the list, so a new key is added on purpose and reviewed.
- **Values:** a string must be a short ASCII token (an id, a code, a hash).
  Accented or multi-word text is ``[redacted]``, and a phone number or an email
  inside a token is masked. One unaccented word still passes, which is why the
  keys, not the values, carry the guarantee. Containers are checked item by
  item; anything else (an exception, a model) is redacted.
- **Exceptions:** the type and the frames (file, line, function), never the
  message: pydantic and SQLAlchemy messages embed the values they rejected. A
  pydantic validation error (a bad setting, a bad payload) also names its failed
  fields and error types, never their values.

Records from the standard library (SQLAlchemy, httpx, the Anthropic SDK) pass
through the same chain with their logger name and level only; their messages
are dropped. Redaction never raises: a failure emits a fixed event instead.
"""

from __future__ import annotations

import io
import logging
import re
import sys
import traceback
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

import structlog
from pydantic import ValidationError

# Vietnamese phone numbers: +84 / 0084 / 84 / 0 prefix, then 9 digits, with short
# runs of separators (space . - parentheses) between digits. "/" is not a separator
# and a match may not run into ":", so dates and times ("09/11/2026 10:30",
# "09-11-2026 10:30") are not mistaken for phone numbers.
_SEP = r"[\s.()\-]{0,3}"
_PHONE_BODY = rf"(?:\+84|0084|84|0){_SEP}(?:\d{_SEP}){{8}}\d"
_VN_PHONE = re.compile(rf"(?<![\d:]){_PHONE_BODY}(?![\d:])")
# Inside a log token (an id, a hash) a phone stands on its own: digits that run
# into letters belong to a hex digest or an id, and masking them would break the
# id (and make a keyed hash look like a leak at random).
_TOKEN_PHONE = re.compile(rf"(?<![0-9A-Za-z:]){_PHONE_BODY}(?![0-9A-Za-z:])")
PHONE_MASK = "[phone]"
EMAIL_MASK = "[email]"
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
REDACTED = "[redacted]"
REDACTION_FAILED = "log_redaction_failed"
STDLIB_EVENT = "stdlib_log"

# An id, a code, a hash, a model or file name: no spaces, no letters outside ASCII.
_TOKEN = re.compile(r"[A-Za-z0-9_.:/@+=\-]{0,128}")
_EVENT = re.compile(r"[a-z][a-z0-9_.]{0,63}")
# A frame as ``_frames`` writes it: file:line:function, ``<lambda>`` included.
_FRAME = re.compile(r"[A-Za-z0-9_.\-]{1,96}:\d{1,7}:<?[A-Za-z0-9_]{1,64}>?")
MAX_ITEMS = 20
MAX_FRAMES = 8

# Every key a log line may carry with its value. Each is an id, a code, a count, a
# timing or a flag; none is filled from customer text (phase-05 allowlist).
LOG_KEYS = frozenset(
    {
        # structlog and the turn context
        "event",
        "level",
        "timestamp",
        "trace_id",
        "conversation_id",
        "turn_id",
        "exception",
        "logger",
        # the fields the code logs (checked by tests/unit/test_logging.py)
        "action",
        "at",
        "attempts",
        "build_id",
        "by",
        "cache_read_tokens",
        "cache_write_tokens",
        "candidate",
        "capped",
        "cells",
        "checked",
        "client",
        "code",
        "collapsed",
        "commit",
        "conditions",
        "cooldown_s",
        "disabled",
        "error",
        "errors",
        "escalated",
        "drafts",
        "failures",
        "forced",
        "flow",
        "guard",
        "held",
        "inbound_seq",
        "input_hash",
        "input_tokens",
        "job",
        "kept",
        "kept_chars",
        "kind",
        "latency_ms",
        "length",
        "model",
        "new",
        "output_tokens",
        "queued",
        "reaction",
        "reason",
        "request_id",
        "rows",
        "scope",
        "served_model",
        "stale",
        "states",
        "status",
        "stop_reason",
        "ticket_id",
        "tool",
        "tool_calls",
        "typed_chars",
        "why",
    }
)


def mask_phones(text: str) -> str:
    """Replace Vietnamese phone numbers in ``text`` with a fixed mask."""
    return _VN_PHONE.sub(PHONE_MASK, text)


def _scalar(value: Any) -> Any:
    if value is None or isinstance(value, bool | float):
        return value
    if isinstance(value, int):
        return value if mask_phones(str(value)) == str(value) else PHONE_MASK
    if isinstance(value, str):
        if _TOKEN.fullmatch(value) is None:
            return REDACTED
        if _EMAIL.search(value) is not None:
            return EMAIL_MASK
        return PHONE_MASK if _TOKEN_PHONE.search(value) is not None else value
    return REDACTED  # an exception, a model, a dict: their text is never safe


# Staff ids (``engine.takeover.STAFF_ID``, pinned by a test): an audit line keeps
# who acted, even when the id is a work email, so ``by`` skips the email mask.
STAFF_KEYS = frozenset({"by"})
_STAFF_ID = re.compile(r"[A-Za-z0-9._@-]{1,64}")


def _staff(value: Any) -> Any:
    if value is None:
        return value
    ok = isinstance(value, str) and _STAFF_ID.fullmatch(value) is not None
    return value if ok and mask_phones(value) == value else REDACTED


def _value(value: Any) -> Any:
    # Exact container types only: a subclass (a NamedTuple) is an object.
    if type(value) in (list, tuple, set, frozenset):
        items = list(value)
        return [_scalar(v) for v in items[:MAX_ITEMS]]
    return _scalar(value)


def _field(value: Any) -> Any:
    if not isinstance(value, dict) or set(value) != {"loc", "type"}:
        return REDACTED
    return {"loc": _scalar(value["loc"]), "type": _scalar(value["type"])}


def _exception(value: Any) -> Any:
    if not isinstance(value, dict) or set(value) - {"fields"} != {"type", "frames"}:
        return REDACTED
    frames = value["frames"]
    if type(frames) is not list:
        return REDACTED
    kept = [
        f if isinstance(f, str) and _FRAME.fullmatch(f) else REDACTED for f in frames
    ]
    out = {"type": _scalar(value["type"]), "frames": kept[:MAX_FRAMES]}
    if "fields" in value:
        fields = value["fields"]
        if type(fields) is not list:
            return REDACTED
        out["fields"] = [_field(f) for f in fields[:MAX_ITEMS]]
    return out


def _fields(exc: ValidationError) -> list[dict[str, str]]:
    """Which fields failed and how (pydantic ``loc`` and error type), no value.

    ``include_input=False`` keeps the rejected value out even of the error
    records, so nothing a customer typed is ever read here.
    """
    errors = exc.errors(include_input=False, include_url=False, include_context=False)
    return [
        {"loc": ".".join(str(part) for part in e["loc"]) or "model", "type": e["type"]}
        for e in errors[:MAX_ITEMS]
    ]


def _clean(value: Any) -> bool:
    if type(value) in (list, tuple, set, frozenset):
        items = list(value)
        return len(items) <= MAX_ITEMS and all(_clean(v) for v in items)
    if isinstance(value, bool | float) or value is None:
        return True
    return isinstance(value, int | str) and _scalar(value) == value


def unsafe_keys(event_dict: MutableMapping[str, Any]) -> list[str]:
    """The keys ``allowlist`` would redact or mask; empty for a clean event.

    The test suite runs it on every raw event, so the allowlist is a backstop
    that never has to fire, not the only thing between a value and the log.
    """
    bad: list[str] = []
    for key, value in event_dict.items():
        if key in ("exc_info", "exception", "timestamp"):
            continue  # structlog writes these, from no caller value
        if key == "event":
            if not (isinstance(value, str) and _EVENT.fullmatch(value)):
                bad.append(key)
        elif key in STAFF_KEYS:
            if _staff(value) != value:
                bad.append(key)
        elif key not in LOG_KEYS or not _clean(value):
            bad.append(key)
    return bad


def allowlist(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: keep allowlisted keys with token values, redact the rest."""
    try:
        out: dict[str, Any] = {}
        for key, value in event_dict.items():
            if key == "event":
                ok = isinstance(value, str) and _EVENT.fullmatch(value) is not None
                out[key] = value if ok else REDACTED
            elif key == "exception":
                out[key] = _exception(value)
            elif key in STAFF_KEYS:
                out[key] = _staff(value)
            elif key in LOG_KEYS:
                out[key] = _value(value)
            else:
                out[key] = REDACTED
        return out
    except Exception:  # logging must never raise, nor leak on failure
        return {"event": REDACTION_FAILED}


def _raised(exc_info: Any) -> BaseException | None:
    if exc_info is True:
        return sys.exc_info()[1]
    if isinstance(exc_info, BaseException):
        return exc_info
    if isinstance(exc_info, tuple) and len(exc_info) == 3:
        return exc_info[1] if isinstance(exc_info[1], BaseException) else None
    return None


def _frames(tb: TracebackType | None) -> list[str]:
    frames = traceback.extract_tb(tb)[-MAX_FRAMES:]
    return [f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in frames]


def exception_summary(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: an exception becomes its type and frames, no message."""
    try:
        exc = _raised(event_dict.pop("exc_info", None))
        if exc is not None:
            summary: dict[str, Any] = {
                "type": type(exc).__name__,
                "frames": _frames(exc.__traceback__),
            }
            if isinstance(exc, ValidationError):
                summary["fields"] = _fields(exc)
            event_dict["exception"] = summary
    except Exception:  # logging must never raise: the summary is dropped instead
        event_dict["exception"] = REDACTED
    return event_dict


def _uncaught(
    kind: type[BaseException], exc: BaseException, tb: TracebackType | None
) -> None:
    """``sys.excepthook``: an uncaught error is logged as type and frames only.

    The default hook prints the message, and a pydantic or SQLAlchemy message
    carries the values it rejected.
    """
    if issubclass(kind, KeyboardInterrupt):
        sys.__excepthook__(kind, exc, tb)
        return
    structlog.get_logger("uncaught").error("uncaught_exception", exc_info=exc)


class _StdlibBridge(logging.Handler):
    """Standard-library records through the structlog chain: name and level only."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            fields: dict[str, Any] = {"logger": record.name}
            if record.exc_info is not None and record.exc_info[1] is not None:
                fields["error"] = type(record.exc_info[1]).__name__
            structlog.get_logger("stdlib").log(record.levelno, STDLIB_EVENT, **fields)
        except Exception:  # handleError would print the raw record
            sys.stderr.write(f'{{"event": "{REDACTION_FAILED}"}}\n')


def _utf8_stdout() -> TextIO:
    # A JSON line must not crash on a cp1252 Windows console.
    stream = sys.stdout
    if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower() != "utf-8":
        stream.reconfigure(encoding="utf-8")
    return stream


PROCESSORS: tuple[Any, ...] = (
    structlog.contextvars.merge_contextvars,
    structlog.processors.add_log_level,
    structlog.processors.TimeStamper(fmt="iso", utc=True),
    exception_summary,
    allowlist,
    structlog.processors.JSONRenderer(ensure_ascii=False),
)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    """Configure structlog (one JSON object per line) and route stdlib records."""
    structlog.configure(
        processors=list(PROCESSORS),
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level]
        ),
        logger_factory=structlog.PrintLoggerFactory(stream or _utf8_stdout()),
        cache_logger_on_first_use=False,
    )
    root = logging.getLogger()
    root.handlers = [_StdlibBridge()]
    logging.captureWarnings(True)  # a warning's text goes the way of stdlib records
    sys.excepthook = _uncaught
    # Libraries log requests at INFO; only their warnings and errors matter here.
    root.setLevel(max(logging.getLevelNamesMapping()[level], logging.WARNING))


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
