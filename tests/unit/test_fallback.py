from __future__ import annotations

import pytest
from pydantic import BaseModel

from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import (
    LLMBadRequest,
    LLMOverloaded,
    LLMRateLimited,
    LLMRequest,
    LLMUnavailable,
    Message,
)


class Answer(BaseModel):
    answer: str


REQUEST = LLMRequest(system="s", messages=(Message(role="user", content="hi"),))


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def test_retryable_error_falls_through_to_next_candidate() -> None:
    primary = FakeLLM(script=[LLMOverloaded("529")])
    secondary = FakeLLM(script=["from secondary"])
    llm = FallbackLLM([Candidate("a", primary), Candidate("b", secondary)])

    result = await llm.text(REQUEST)

    assert result.content == "from secondary"


async def test_non_retryable_error_raises_without_trying_others() -> None:
    primary = FakeLLM(script=[LLMBadRequest("400")])
    secondary = FakeLLM(script=["never used"])
    llm = FallbackLLM([Candidate("a", primary), Candidate("b", secondary)])

    with pytest.raises(LLMBadRequest):
        await llm.text(REQUEST)
    assert secondary.calls == []


async def test_candidate_cools_down_after_threshold_then_recovers() -> None:
    clock = FakeClock()
    primary = FakeLLM(
        script=[LLMRateLimited("429"), LLMRateLimited("429"), "primary back"]
    )
    secondary = FakeLLM(script=["s1", "s2", "s3"])
    llm = FallbackLLM(
        [Candidate("a", primary), Candidate("b", secondary)],
        failure_threshold=2,
        cooldown_s=30,
        clock=clock,
    )

    await llm.text(REQUEST)
    await llm.text(REQUEST)
    assert llm.is_cooling_down("a")

    skipped = await llm.text(REQUEST)
    assert skipped.content == "s3"
    assert len(primary.calls) == 2

    clock.now += 31
    recovered = await llm.text(REQUEST)
    assert recovered.content == "primary back"
    assert not llm.is_cooling_down("a")


async def test_all_failed_reraises_last_typed_error() -> None:
    llm = FallbackLLM(
        [
            Candidate("a", FakeLLM(script=[LLMOverloaded("529")])),
            Candidate("b", FakeLLM(script=[LLMRateLimited("429")])),
        ]
    )

    with pytest.raises(LLMRateLimited):
        await llm.text(REQUEST)


async def test_all_cooling_down_raises_unavailable() -> None:
    clock = FakeClock()
    llm = FallbackLLM(
        [Candidate("a", FakeLLM(script=[LLMOverloaded("529")]))],
        failure_threshold=1,
        clock=clock,
    )
    with pytest.raises(LLMOverloaded):
        await llm.text(REQUEST)

    with pytest.raises(LLMUnavailable, match="cooling down"):
        await llm.text(REQUEST)


def test_rejects_duplicate_candidate_names() -> None:
    with pytest.raises(ValueError, match="unique"):
        FallbackLLM([Candidate("a", FakeLLM()), Candidate("a", FakeLLM())])


async def test_cooled_candidate_retrips_on_first_failure_after_cooldown() -> None:
    clock = FakeClock()
    primary = FakeLLM(
        script=[LLMOverloaded("1"), LLMOverloaded("2"), LLMOverloaded("3")]
    )
    llm = FallbackLLM(
        [Candidate("a", primary), Candidate("b", FakeLLM(script=["b"] * 3))],
        failure_threshold=2,
        cooldown_s=30,
        clock=clock,
    )
    await llm.text(REQUEST)
    await llm.text(REQUEST)
    assert llm.is_cooling_down("a")

    clock.now += 31
    await llm.text(REQUEST)

    assert llm.is_cooling_down("a")
    assert len(primary.calls) == 3


async def test_success_resets_the_failure_count() -> None:
    primary = FakeLLM(
        script=[LLMOverloaded("1"), "ok", LLMOverloaded("2"), "ok", LLMOverloaded("3")]
    )
    llm = FallbackLLM(
        [Candidate("a", primary), Candidate("b", FakeLLM(script=["b"] * 3))],
        failure_threshold=2,
    )

    for _ in range(5):
        await llm.text(REQUEST)

    assert not llm.is_cooling_down("a")


async def test_structured_path_falls_through() -> None:
    llm = FallbackLLM(
        [
            Candidate("a", FakeLLM(script=[LLMRateLimited("429")])),
            Candidate("b", FakeLLM(script=[{"answer": "dạ"}])),
        ]
    )

    result = await llm.structured(REQUEST, Answer)

    assert result.content == Answer(answer="dạ")


async def test_aclose_closes_every_candidate() -> None:
    closed: list[str] = []

    class Closing(FakeLLM):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        async def aclose(self) -> None:
            closed.append(self.name)

    llm = FallbackLLM([Candidate("a", Closing("a")), Candidate("b", Closing("b"))])
    await llm.aclose()

    assert closed == ["a", "b"]
