from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel, create_model

from fashioncs.llm.fake import FakeLLM, ReplayFileError, ReplayMiss, request_key
from fashioncs.llm.port import (
    LLMInvalidOutput,
    LLMRateLimited,
    LLMRequest,
    Message,
    Tier,
    Usage,
)
from fashioncs.llm.pricing import cost_usd, load_prices

GOLDEN_TEXT_KEY = "1705d2facd43e137f5f5b63a53e5c46339fa640450c4c4e28a094da3dc898b54"


class Intent(BaseModel):
    intent: Literal["order_status", "size_advice", "other"]
    confidence: float


def _request(text: str = "Đơn hàng LS-1001 của mình tới đâu rồi?") -> LLMRequest:
    return LLMRequest(
        system="Bạn là trợ lý chăm sóc khách hàng.",
        messages=(Message(role="user", content=text),),
        tier=Tier.FAST,
    )


async def test_fake_replays_recorded_structured_response_with_usage(
    tmp_path: Path,
) -> None:
    usage = Usage(
        input_tokens=120,
        output_tokens=30,
        cache_read_tokens=900,
        cache_write_tokens=0,
        model="claude-haiku-5-5",
        latency_ms=420,
    )
    recorder = FakeLLM()
    recorder.record(
        _request(),
        Intent(intent="order_status", confidence=0.93),
        schema=Intent,
        usage=usage,
    )
    store = tmp_path / "replays.json"
    recorder.save(store)

    replayed = await FakeLLM.from_file(store).structured(_request(), Intent)

    assert replayed.content == Intent(intent="order_status", confidence=0.93)
    assert replayed.usage == usage
    # 120*0.10 + 30*0.50 + 900*0.01 = 36 -> 0.000036 USD
    assert cost_usd(replayed.usage, load_prices()) == Decimal("0.000036")


async def test_fake_store_is_vietnamese_readable(tmp_path: Path) -> None:
    fake = FakeLLM()
    fake.record(_request(), "Dạ, đơn của bạn đang được giao ạ.")
    store = tmp_path / "replays.json"
    fake.save(store)

    assert "Dạ, đơn của bạn" in store.read_text(encoding="utf-8")


async def test_fake_miss_raises_instead_of_answering() -> None:
    fake = FakeLLM()
    fake.record(_request(), "Dạ.")

    with pytest.raises(ReplayMiss):
        await fake.text(_request("Một câu hỏi khác"))


async def test_fake_key_separates_text_and_schema_calls() -> None:
    fake = FakeLLM()
    fake.record(_request(), "Dạ.")

    with pytest.raises(ReplayMiss):
        await fake.structured(_request(), Intent)


async def test_fake_script_takes_precedence_and_can_raise() -> None:
    fake = FakeLLM(script=[LLMRateLimited("429"), "Dạ, mình kiểm tra ngay."])

    with pytest.raises(LLMRateLimited):
        await fake.text(_request())
    result = await fake.text(_request())

    assert result.content == "Dạ, mình kiểm tra ngay."
    assert len(fake.calls) == 2


async def test_fake_invalid_replay_raises_port_error_like_the_real_adapter() -> None:
    fake = FakeLLM(script=[{"intent": "not-an-intent", "confidence": 1.0}])

    with pytest.raises(LLMInvalidOutput):
        await fake.structured(_request(), Intent)


async def test_fake_schema_change_misses_instead_of_replaying_stale_answer() -> None:
    # Same module and name, one extra field: only the schema hash differs.
    changed = create_model(
        "Intent", __module__=Intent.__module__, __base__=Intent, reason=(str, ...)
    )

    fake = FakeLLM()
    fake.record(_request(), Intent(intent="other", confidence=0.5), schema=Intent)

    with pytest.raises(ReplayMiss):
        await fake.structured(_request(), changed)


def test_request_key_is_stable() -> None:
    # Pins the canonical form: recordings checked into tests/ depend on it.
    request = LLMRequest(
        system="s", messages=(Message(role="user", content="xin chào"),)
    )

    assert request_key(request, "__text__") == GOLDEN_TEXT_KEY


def test_malformed_replay_store_raises_clear_error(tmp_path: Path) -> None:
    store = tmp_path / "bad.json"
    store.write_text('{"k": {"content": "x"}}', encoding="utf-8")

    with pytest.raises(ReplayFileError, match="malformed"):
        FakeLLM.from_file(store)
