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
from fashioncs.runtime import build_llm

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
