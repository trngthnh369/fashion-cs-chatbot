from __future__ import annotations

import ast
import io
import json
import logging
import re
from pathlib import Path
from typing import Any

import pytest
import structlog

from fashioncs.obs import logging as obs
from fashioncs.obs.logging import (
    LOG_KEYS,
    PHONE_MASK,
    REDACTED,
    configure_logging,
    mask_phones,
    turn_context,
    unsafe_keys,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "fashioncs"


@pytest.fixture(autouse=True)
def _raw_logs_are_clean() -> None:
    """These tests log unsafe values on purpose: the suite-wide check is off."""


LEVELS = {"debug", "info", "warning", "error", "exception", "critical", "log"}
# exception_summary pops exc_info and keeps only the type and frames, before
# the allowlist runs, so it is a control key and not a logged value.
CONTROL_KEYS = {"exc_info"}
EVENT = re.compile(r"[a-z][a-z0-9_.]{0,63}")


@pytest.mark.parametrize(
    "raw",
    [
        "0100123456",
        "0100 123 456",
        "010.012.3456",
        "+84100123456",
        "84100123456",
        "0084100123456",
        "0100 - 123 - 456",
    ],
)
def test_mask_phones_hides_vietnamese_numbers(raw: str) -> None:
    assert mask_phones(f"SĐT của mình là {raw} nhé") == "SĐT của mình là [phone] nhé"


@pytest.mark.parametrize(
    "text",
    [
        "Đơn LS-1001, size 38, giá 459000",
        "giao ngày 09/11/2026 10:30",
        "giao ngày 09-11-2026 10:30",
        "2026-11-19T17:05:00Z",
    ],
)
def test_mask_phones_leaves_order_codes_dates_and_times(text: str) -> None:
    assert mask_phones(text) == text


def _lines(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def _configured() -> tuple[io.StringIO, Any]:
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)
    return stream, structlog.get_logger("test")


def test_log_lines_are_json_with_turn_context() -> None:
    stream, log = _configured()

    with turn_context(trace_id="t1", conversation_id="c1", turn_id="u1"):
        log.info("turn_received", tool="search_products", attempts=1)
    log.info("after")

    first, second = _lines(stream)
    ids = (first["trace_id"], first["conversation_id"], first["turn_id"])
    assert ids == ("t1", "c1", "u1")
    assert (first["tool"], first["attempts"]) == ("search_products", 1)
    assert "trace_id" not in second


@pytest.mark.parametrize(
    "value",
    [
        "Nguyễn Thị Lan",  # a name
        "12 Lê Lợi, Phường Bến Thành, Hồ Chí Minh",  # an address
        "please call me tomorrow",  # English free text
        "x" * 129,  # longer than any id
        {"name": "Lan"},  # a dict is never safe
        ValueError("gọi 0100123456"),  # nor an exception
    ],
)
def test_free_text_under_an_allowed_key_is_redacted(value: Any) -> None:
    stream, log = _configured()

    log.info("checked", reason=value)

    assert _lines(stream)[0]["reason"] == REDACTED


def test_an_unknown_key_is_redacted_whatever_its_value() -> None:
    stream, log = _configured()

    log.info("checked", text="LS-1001", phone="0100123456")

    line = _lines(stream)[0]
    assert (line["text"], line["phone"]) == (REDACTED, REDACTED)


def test_a_phone_inside_a_token_is_masked() -> None:
    stream, log = _configured()

    log.info(
        "checked",
        reason="0100123456",
        errors=84100123456,
        conditions=["a", "0100123456"],
    )

    line = _lines(stream)[0]
    assert (line["reason"], line["errors"]) == (PHONE_MASK, PHONE_MASK)
    assert line["conditions"] == ["a", PHONE_MASK]


@pytest.mark.parametrize(
    "token",
    [
        "a0912345678b9c0d",  # a hex digest whose digits look like a phone
        "0912345678abcdef",
        "cv-0912345678f00d",  # an id
    ],
)
def test_digits_inside_an_id_or_a_hash_are_not_a_phone(token: str) -> None:
    stream, log = _configured()

    log.info("checked", input_hash=token)

    assert _lines(stream)[0]["input_hash"] == token


def test_a_staff_id_that_is_an_email_stays_in_the_audit_line() -> None:
    stream, log = _configured()

    log.info("retention_applied", by="lan@shop.example", reason="lan@shop.example")

    line = _lines(stream)[0]
    assert (line["by"], line["reason"]) == ("lan@shop.example", "[email]")


def test_the_staff_id_pattern_matches_the_engines() -> None:
    from fashioncs.engine.takeover import STAFF_ID

    assert obs._STAFF_ID.pattern == STAFF_ID.pattern


def test_an_email_inside_a_token_is_masked() -> None:
    stream, log = _configured()

    log.info("checked", reason="lan.nguyen@example.com")

    assert _lines(stream)[0]["reason"] == "[email]"


def test_a_lambda_frame_survives_redaction() -> None:
    stream, log = _configured()

    def fail() -> None:
        raise ValueError("Lan")

    try:
        (lambda: fail())()
    except ValueError:
        log.exception("failed")

    frames = _lines(stream)[0]["exception"]["frames"]
    assert any(f.endswith(":<lambda>") for f in frames)
    assert REDACTED not in frames


def test_an_uncaught_error_is_logged_as_its_type_only() -> None:
    import sys

    stream, _ = _configured()

    try:
        raise ValueError("Nguyễn Thị Lan, 0100123456")
    except ValueError as exc:
        sys.excepthook(type(exc), exc, exc.__traceback__)

    (line,) = _lines(stream)
    assert (line["event"], line["exception"]["type"]) == (
        "uncaught_exception",
        "ValueError",
    )
    assert "Lan" not in stream.getvalue()


def test_a_warning_goes_through_the_bridge_without_its_text() -> None:
    import warnings

    stream, _ = _configured()

    warnings.warn("khách Lan 0100123456", UserWarning, stacklevel=1)

    (line,) = _lines(stream)
    assert (line["event"], line["logger"]) == ("stdlib_log", "py.warnings")
    assert "Lan" not in stream.getvalue()


def test_a_validation_error_names_its_fields_never_their_values() -> None:
    from pydantic import BaseModel

    class Contact(BaseModel):
        phone: int
        city: str

    stream, log = _configured()

    try:
        Contact.model_validate({"phone": "Nguyễn Thị Lan"})
    except ValueError:
        log.exception("failed")

    exception = _lines(stream)[0]["exception"]
    assert exception["type"] == "ValidationError"
    assert exception["fields"] == [
        {"loc": "phone", "type": "int_parsing"},
        {"loc": "city", "type": "missing"},
    ]
    assert "Lan" not in stream.getvalue()


def test_a_bad_setting_names_the_setting() -> None:
    from fashioncs.config import Settings

    stream, log = _configured()

    try:
        Settings(_env_file=None, retention_transcript_days=6)
    except ValueError:
        log.exception("failed")

    fields = _lines(stream)[0]["exception"]["fields"]
    assert fields == [
        {"loc": "retention_transcript_days", "type": "greater_than_equal"}
    ]


def test_a_free_text_event_name_is_redacted() -> None:
    stream, log = _configured()

    log.info("khách Lan đặt hàng")

    assert _lines(stream)[0]["event"] == REDACTED


def test_an_exception_keeps_its_type_and_frames_never_its_message() -> None:
    stream, log = _configured()

    try:
        raise RuntimeError("Nguyễn Thị Lan, 0100123456, 12 Lê Lợi")
    except RuntimeError:
        log.exception("failed")

    raw = stream.getvalue()
    assert "Lan" not in raw
    assert "0100123456" not in raw
    exception = _lines(stream)[0]["exception"]
    assert exception["type"] == "RuntimeError"
    assert exception["frames"][-1].startswith("test_logging.py:")


def test_a_stdlib_record_keeps_its_logger_and_drops_its_message() -> None:
    stream, _ = _configured()

    logging.getLogger("sqlalchemy.engine").error("INSERT ... ('0100123456', 'Lan')")

    (line,) = _lines(stream)
    assert (line["event"], line["logger"]) == ("stdlib_log", "sqlalchemy.engine")
    assert "Lan" not in stream.getvalue()


def test_a_redaction_failure_logs_a_fixed_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream, log = _configured()

    def broken(value: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(obs, "_value", broken)
    log.info("checked", reason="Nguyễn Thị Lan")

    assert _lines(stream) == [{"event": "log_redaction_failed"}]


def test_unsafe_keys_names_what_the_allowlist_would_redact() -> None:
    event = {"event": "ok", "tool": "x", "reason": "Lê Lợi", "text": "a"}

    assert unsafe_keys(event) == ["reason", "text"]


def _log_calls() -> list[tuple[str, ast.Call, str]]:
    calls = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in LEVELS | {"bind"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "log"
            ):
                calls.append((f"{path.name}:{node.lineno}", node, node.func.attr))
    return calls


def _literal_event(args: list[ast.expr]) -> bool:
    return (
        len(args) == 1
        and isinstance(args[0], ast.Constant)
        and isinstance(args[0].value, str)
        and EVENT.fullmatch(args[0].value) is not None
    )


def test_every_log_call_uses_a_literal_event_and_allowlisted_keys() -> None:
    calls = _log_calls()
    assert len(calls) >= 40  # the scan found the code's log calls (45 today)
    bad = []
    for where, call, method in calls:
        keys = [kw.arg for kw in call.keywords]
        if None in keys:
            bad.append(f"{where}: ** expansion")
        bad += [
            f"{where}: key {k}" for k in keys if k and k not in LOG_KEYS | CONTROL_KEYS
        ]
        if method == "bind":
            continue
        args = call.args[1:] if method == "log" else call.args
        if not _literal_event(args):
            bad.append(f"{where}: event is not one literal name")
    assert bad == []


def test_every_module_logger_is_named_log() -> None:
    # The scan above sees calls on ``log`` only: another name would escape it.
    other = []
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "get_logger"
            ):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if names != ["log"]:
                    other.append(f"{path.name}:{node.lineno}")
    assert other == []
