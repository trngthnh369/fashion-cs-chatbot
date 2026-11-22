"""The Messenger signature check, the payload parser and the model wiring."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Any

import pytest
from pydantic import ValidationError

from fashioncs.channels.graph import CODE_CHARS, GraphRejected
from fashioncs.channels.messenger import (
    MAX_TEXT_CHARS,
    Unusable,
    parse,
    verify_signature,
)
from fashioncs.config import Settings
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import Tier
from fashioncs.production import build_llm

# Made per run: no literal that looks like a credential lives in the repo.
SECRET = secrets.token_bytes(24)


def _sign(body: bytes, secret: bytes = SECRET) -> str:
    return "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()


def _payload(*events: dict[str, Any], page: str = "page-1") -> bytes:
    return json.dumps(
        {"object": "page", "entry": [{"id": page, "messaging": list(events)}]}
    ).encode()


def _message(mid: str = "m1", **message: Any) -> dict[str, Any]:
    return {
        "sender": {"id": "psid-1"},
        "recipient": {"id": "page-1"},
        "message": {"mid": mid, **message},
    }


def test_a_signature_over_the_exact_bytes_is_accepted() -> None:
    body = _payload(_message(text="chào shop"))

    assert verify_signature(SECRET, body, _sign(body))


@pytest.mark.parametrize(
    "header",
    [
        None,  # missing
        "sha1=abc",  # the old scheme
        "sha256=" + "0" * 64,  # wrong
        _sign(b"another body"),  # a valid signature of something else
        _sign(b"x", secret=b"another-secret"),
        "sha256=é" + "0" * 63,  # latin-1 decoded: refused, never an error
        "sha256=" + "0" * 63,  # too short to be a digest
        "sha256=" + "g" * 64,  # not hex
    ],
)
def test_a_missing_or_wrong_signature_is_refused(header: str | None) -> None:
    body = _payload(_message(text="chào shop"))

    assert not verify_signature(SECRET, body, header)


def test_no_secret_refuses_every_signature() -> None:
    body = b"{}"

    assert not verify_signature(b"", body, _sign(body, b""))


def test_a_message_and_an_image_are_parsed_without_fetching_anything() -> None:
    image = {"type": "image", "payload": {"url": "https://example.invalid/a.jpg"}}
    body = _payload(
        _message("m1", text="áo này còn không"),
        _message("m2", attachments=[image]),
    )

    first, second = parse(body)

    assert (first.kind, first.message_id, first.user_id) == ("message", "m1", "psid-1")
    assert (first.text, first.image_present) == ("áo này còn không", False)
    assert (second.text, second.image_present) == (None, True)


def test_an_echo_names_the_customer_and_keeps_our_metadata() -> None:
    echo = {
        "sender": {"id": "page-1"},
        "recipient": {"id": "psid-1"},
        "message": {"mid": "m9", "is_echo": True, "metadata": "cv-1-4", "text": "x"},
    }

    (parsed,) = parse(_payload(echo))

    assert (parsed.kind, parsed.user_id, parsed.echo_metadata) == (
        "echo",
        "psid-1",
        "cv-1-4",
    )
    assert parsed.text is None  # an echo's text is never stored


def test_events_without_a_message_are_skipped() -> None:
    postback = {"sender": {"id": "p"}, "recipient": {"id": "q"}, "postback": {}}

    assert parse(_payload(postback)) == []


def test_an_overlong_text_is_cut_not_refused() -> None:
    (parsed,) = parse(_payload(_message(text="a" * (MAX_TEXT_CHARS + 50))))

    assert parsed.text is not None
    assert len(parsed.text) == MAX_TEXT_CHARS


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        json.dumps({"object": "user", "entry": []}).encode(),
        json.dumps({"object": "page", "entry": [{"id": "bad id!"}]}).encode(),
    ],
)
def test_an_unusable_body_is_reported(body: bytes) -> None:
    with pytest.raises(Unusable):
        parse(body)


class _Served(FakeLLM):
    def __init__(self, fast: str, strong: str) -> None:
        super().__init__(script=[])
        self._models = {Tier.FAST: fast, Tier.STRONG: strong}

    def model_for(self, tier: Tier) -> str:
        return self._models[tier]


def test_the_model_client_takes_its_breaker_from_config() -> None:
    settings = Settings(
        _env_file=None, llm_fallback_failure_threshold=4, llm_fallback_cooldown_s=9
    )
    served = _Served(settings.llm_fast_model, settings.llm_strong_model)

    llm = build_llm(settings, lambda s: [Candidate("a", served)])

    assert isinstance(llm, FallbackLLM)
    assert (llm._threshold, llm._cooldown_s) == (4, 9)


def test_a_candidate_serving_an_unbudgeted_model_is_refused() -> None:
    settings = Settings(_env_file=None)
    served = _Served("some-other-model", settings.llm_strong_model)

    with pytest.raises(ValueError, match="unbudgeted model"):
        build_llm(settings, lambda s: [Candidate("a", served)])


def test_a_platform_error_code_is_cut_to_the_reason_column() -> None:
    assert GraphRejected("x" * 200).code == "x" * CODE_CHARS


def test_a_refused_page_token_never_appears_in_the_error() -> None:
    token = "FAKE-PAGE-TOKEN-123"

    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None, messenger_page_tokens={"bad id": token})

    assert token not in str(caught.value)
    assert caught.value.errors(include_input=False)[0]["loc"] == (
        "messenger_page_tokens",
    )


def test_a_body_with_raw_unicode_verifies_against_the_escaped_form() -> None:
    event = _message(text="chào shop 😊")
    raw = _payload(event)  # json.dumps escapes non-ASCII by default
    utf8 = json.dumps(
        {"object": "page", "entry": [{"id": "page-1", "messaging": [event]}]},
        ensure_ascii=False,
    ).encode()

    assert raw != utf8
    assert verify_signature(SECRET, utf8, _sign(raw))  # Meta signs the escaped form
    assert not verify_signature(SECRET, utf8, _sign(utf8 + b" "))


def _meta_escaped(text: str) -> bytes:
    """The rule written plainly, one character at a time: the test's oracle."""
    out = []
    for char in text:
        point = ord(char)
        if point < 0x80:
            out.append(char)
        elif point <= 0xFFFF:
            out.append(f"\\u{point:04x}")
        else:
            point -= 0x10000
            out.append(f"\\u{0xD800 + (point >> 10):04x}")
            out.append(f"\\u{0xDC00 + (point & 0x3FF):04x}")
    return "".join(out).encode("ascii")


@pytest.mark.parametrize(
    "text",
    [
        'chào "shop" \\ 😊',
        "a\\u00e9 stays as typed, é does not",  # an escape-like ASCII run
        "tab\there, line\nbreak, bell\x07, del\x7f, nul\x00 ạ",
        '\\\\"\\n' + chr(0x2028) + chr(0x85) + chr(0xA0) + "\U0010ffff",
    ],
)
def test_the_escaped_form_changes_only_the_non_ascii_characters(text: str) -> None:
    body = text.encode("utf-8")

    assert verify_signature(SECRET, body, _sign(_meta_escaped(text)))


@pytest.mark.parametrize("digest", ["0" * 63, "g" * 64, "0" * 64 + "0", "é" * 64])
def test_a_header_that_is_no_digest_costs_no_work_on_the_body(
    digest: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fashioncs.channels import messenger

    touched: list[str] = []
    monkeypatch.setattr(messenger, "_signs", lambda *a: touched.append("hmac"))
    monkeypatch.setattr(messenger, "_escaped", lambda *a: touched.append("escape"))

    assert not verify_signature(SECRET, "ạ".encode() * 1000, "sha256=" + digest)
    assert touched == []


def test_a_large_unsigned_body_is_refused_without_a_step_per_character() -> None:
    import time

    # Every character escaped, about 4 MB: the most a body may hold
    # (``webhook_max_body_bytes``), and the most characters to escape.
    body = ("ạ\U0001f60a" * 600_000).encode("utf-8")
    started = time.perf_counter()

    assert not verify_signature(SECRET, body, "sha256=" + "0" * 64)
    assert time.perf_counter() - started < 0.4  # a per-character loop took ~1.5 s


@pytest.mark.parametrize(
    ("app_id", "timestamp"),
    [
        ("1" * 33, "soon"),  # too long for the column; not a number
        (1.5, 1.5e300),  # not an id; out of range
        (True, False),
        ({"id": 1}, [1]),
    ],
)
def test_an_odd_app_id_or_timestamp_is_dropped_never_a_refused_delivery(
    app_id: Any, timestamp: Any
) -> None:
    echo = {
        "sender": {"id": "page-1"},
        "recipient": {"id": "psid-1"},
        "timestamp": timestamp,
        "message": {"mid": "m8", "is_echo": True, "app_id": app_id},
    }
    customer = {**_message("m9", text="còn hàng không"), "timestamp": timestamp}

    found = parse(_payload(echo, customer))

    assert [(m.echo_app_id, m.sent_at) for m in found] == [(None, None)] * 2


def test_an_echo_names_its_app_and_a_foreign_metadata_never_refuses_the_body() -> None:
    inbox_echo = {
        "sender": {"id": "page-1"},
        "recipient": {"id": "psid-1"},
        "message": {
            "mid": "m8",
            "is_echo": True,
            "app_id": 263902037430900,
            "metadata": "x" * 900,
        },
    }
    customer = {**_message("m9", text="còn hàng không"), "timestamp": 1763802000123}

    echo, message = parse(_payload(inbox_echo, customer))

    assert (echo.echo_app_id, echo.echo_metadata) == ("263902037430900", None)
    assert message.sent_at is not None
    assert message.sent_at.timestamp() == pytest.approx(1763802000.123)
