"""Tool calling on the ``LLMClient`` port: fake, fallback and the Anthropic adapter.

The adapter's tool steps are tested with its other request tests, in
``test_anthropic_client.py``.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import (
    LLMInvalidOutput,
    LLMOverloaded,
    LLMRequest,
    Message,
    ToolCall,
    ToolOutcome,
    ToolSpec,
    ToolStep,
    ToolTurn,
)


class SearchArgs(BaseModel):
    query: str


SEARCH = ToolSpec("search_products", "Search the catalog.", SearchArgs)
REQUEST = LLMRequest(system="S", messages=(Message("user", "có áo khoác không"),))
CALL = ToolCall("toolu_1", "search_products", {"query": "áo khoác"})
STEP = ToolStep(
    turn=ToolTurn(calls=(CALL,)),
    outcomes=(ToolOutcome("toolu_1", '{"candidates": []}'),),
)


def test_a_step_must_answer_every_call_once() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        ToolStep(turn=ToolTurn(calls=(CALL,)), outcomes=())
    with pytest.raises(ValueError, match="exactly once"):
        ToolStep(turn=ToolTurn(calls=()), outcomes=())


async def test_the_fake_scripts_tool_turns_and_records_the_loop() -> None:
    llm = FakeLLM(script=[ToolTurn(calls=(CALL,)), {"calls": []}])

    first = await llm.tool_step(REQUEST, (SEARCH,))
    done = await llm.tool_step(REQUEST, (SEARCH,), (STEP,))

    assert first.content.calls == (CALL,)
    assert done.content.calls == ()
    assert [len(steps) for _, _, steps in llm.tool_requests] == [0, 1]


async def test_a_malformed_replayed_tool_turn_is_invalid_output() -> None:
    llm = FakeLLM(script=[{"calls": [{"name": "x"}]}])

    with pytest.raises(LLMInvalidOutput):
        await llm.tool_step(REQUEST, (SEARCH,))


async def test_the_fallback_forwards_tool_steps_past_a_retryable_error() -> None:
    first = FakeLLM(script=[LLMOverloaded("busy")])
    second = FakeLLM(script=[ToolTurn(calls=(CALL,))])
    llm = FallbackLLM([Candidate("a", first), Candidate("b", second)])

    result = await llm.tool_step(REQUEST, (SEARCH,))

    assert result.content.calls == (CALL,)
