"""What a tool-call trace may carry (phase-05 "Data boundaries")."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import fields

import pytest
from pydantic import ValidationError

from fashioncs import tools
from fashioncs.config import Settings, get_settings
from fashioncs.tools import base
from fashioncs.tools.base import ToolCallRecord

KEY_A = "a" * 32
KEY_B = "b" * 32


@pytest.fixture(autouse=True)
def _fresh_key() -> Iterator[None]:
    base.trace_key.cache_clear()
    yield
    base.trace_key.cache_clear()


def _with_key(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv("FASHIONCS_TRACE_HASH_KEY", key)
    get_settings.cache_clear()
    base.trace_key.cache_clear()


def test_a_tool_call_record_carries_ids_hashes_codes_and_timings_only() -> None:
    # A new field here is a new thing in every trace: it must be reviewed.
    assert [f.name for f in fields(ToolCallRecord)] == [
        "tool",
        "conversation_id",
        "input_hash",
        "output_hash",
        "code",
        "attempts",
        "latency_ms",
    ]


def test_low_entropy_personal_inputs_stay_out_of_the_input_hash() -> None:
    # Defence in depth: should the key leak, a field with few possible values
    # could be recovered from its hash.
    secret = {name: t.secret_fields for name, t in tools.REGISTRY.items()}

    assert secret["get_order_status"] >= {"phone_last4"}
    assert secret["create_draft_order"] >= {"customer"}  # name, phone, address
    assert secret["recommend_size"] >= {"height_cm", "weight_kg"}


def test_the_input_hash_is_keyed_not_a_plain_sha256() -> None:
    payload = {"query": "áo sơ mi trắng"}
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    plain = hashlib.sha256(raw.encode("utf-8")).hexdigest()[: base.HASH_CHARS]

    assert base._digest(payload) != plain  # a dictionary of guesses cannot match


def test_a_configured_key_gives_stable_hashes_and_another_key_other_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {"city": "Hồ Chí Minh", "ward": "Phường Bến Thành"}
    _with_key(monkeypatch, KEY_A)
    first, again = base._digest(payload), base._digest(payload)
    _with_key(monkeypatch, KEY_B)

    assert first == again
    assert base._digest(payload) != first


def test_prod_refuses_to_start_without_a_trace_key() -> None:
    with pytest.raises(ValidationError, match="FASHIONCS_TRACE_HASH_KEY"):
        Settings(
            _env_file=None,
            app_mode="prod",
            postgres_password="x",  # type: ignore[arg-type]
            guard_injection_action="warn",
        )


def test_a_short_trace_key_is_refused() -> None:
    with pytest.raises(ValidationError, match="at least 32 characters"):
        Settings(_env_file=None, trace_hash_key="short")  # type: ignore[arg-type]
