from __future__ import annotations

import io
import json
from typing import NamedTuple

import pytest
import structlog

from fashioncs.obs.logging import configure_logging, mask_phones, turn_context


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


def test_log_lines_are_json_with_turn_context_and_masked_pii() -> None:
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)
    log = structlog.get_logger("test")

    with turn_context(trace_id="t1", conversation_id="c1", turn_id="u1"):
        log.info(
            "turn.received", text="gọi 0100654321 giúp mình", meta={"p": "0100654321"}
        )
    log.info("after")

    first, second = (json.loads(line) for line in stream.getvalue().splitlines())
    assert first["trace_id"] == "t1"
    assert first["conversation_id"] == "c1"
    assert first["turn_id"] == "u1"
    assert first["text"] == "gọi [phone] giúp mình"
    assert first["meta"] == {"p": "[phone]"}
    assert "trace_id" not in second


def test_redaction_survives_odd_values_and_masks_them() -> None:
    class Pair(NamedTuple):
        a: str
        b: str

    stream = io.StringIO()
    configure_logging("INFO", stream=stream)
    log = structlog.get_logger("test")

    log.info(
        "odd",
        pair=Pair("0100123456", "x"),
        phones={"0100123456"},
        number=84100123456,
        error=ValueError("gọi 0100123456"),
    )

    line = stream.getvalue()
    assert "0100123456" not in line
    assert "84100123456" not in line
    assert json.loads(line)["error"] == "gọi [phone]"


def test_exception_tracebacks_are_masked() -> None:
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)
    log = structlog.get_logger("test")

    try:
        raise RuntimeError("số 0100123456")
    except RuntimeError:
        log.exception("failed")

    assert "0100123456" not in stream.getvalue()
