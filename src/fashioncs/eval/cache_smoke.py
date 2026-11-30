"""Prompt-cache smoke test: every node whose prefix is meant to cache reads it back.

Phase 4 keeps each prompt file's text as a stable prefix and the per-turn data
after it; the adapter marks ``system`` with ``cache_control`` (tools, when a node
has them, come before it in the prefix). The smoke run sends each node's request
twice through the node's own builder, with different customer text, so a read
on the second call shows the prefix stays the same across turns, not only that
one request repeats.

The usage fields are the only evidence; each node ends in one outcome:

- ``cached``: the second call read the cache.
- ``invalidated``: the second call wrote the cache again instead of reading it,
  so something that changes per turn is inside the prefix.
- ``not_cached``: no read and no write: the prefix is under the model's minimum
  cacheable length (the claude-api docs give 512 tokens for Haiku 5.5 and
  Sonnet 5.5, and ask that the live docs be checked), and the marker is ignored.
- ``error:<type>``: the call failed; no usage to read.

The run passes only when every node is ``cached``. The owner runs it
(``fashioncs eval cache-smoke --yes``); keyless tests use a fake that caches by
prefix.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from fashioncs.engine import fallback_flow, understanding
from fashioncs.eval import judge, simulator
from fashioncs.eval.families import SimScenario
from fashioncs.llm.port import (
    LLMClient,
    LLMError,
    LLMRequest,
    Tier,
    ToolSpec,
    Usage,
)
from fashioncs.llm.pricing import PriceTable, cost_usd

# Two customer turns with different text: only the part after the prefix differs.
PROBES = (
    "Shop ơi áo sơ mi trắng còn size M không ạ?",
    "Cho mình hỏi chính sách đổi trả với",
)
CACHED = "cached"
# Request bytes bound its tokens (a token is at least one byte); this covers
# what the API adds around them (the output schema, the tool framing).
OVERHEAD_TOKENS = 1000


@dataclass(frozen=True, slots=True)
class CacheNode:
    """A node whose prefix is meant to cache, built by the node's own code."""

    name: str
    build: Callable[[str], LLMRequest]
    schema: type[BaseModel] | None  # None: a tool step
    tools: tuple[ToolSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class NodeResult:
    node: str
    outcome: str
    prefix_bytes: int
    usages: tuple[Usage, ...]


def cached_nodes(customer: SimScenario) -> tuple[CacheNode, ...]:
    """Every node with a prompt file (``llm/prompts``), the one place they are
    listed. ``customer`` is the simulated customer the eval node plays."""
    return (
        CacheNode(
            "understand",
            lambda text: understanding.build_request(text, ()),
            understanding.UnderstandingOutput,
        ),
        CacheNode(
            "fallback_tools", fallback_flow.build_request, None, fallback_flow.TOOLS
        ),
        CacheNode(
            "fallback_answer",
            lambda text: fallback_flow.build_request(
                text, fallback_flow.FINAL_INSTRUCTION
            ),
            fallback_flow.FallbackAnswer,
        ),
        CacheNode(
            "customer",
            lambda text: simulator.build_request(customer, [("shop", text)]),
            simulator.CustomerMove,
        ),
        CacheNode("judge", _judge_request, judge.JudgeScores),
    )


def _judge_request(text: str) -> LLMRequest:
    turn = judge.Turn(role="customer", text=text)
    return judge.build_request(
        judge.Transcript(id="cache-smoke", family_id="cache-smoke", turns=(turn,))
    )


def _tools_text(tools: Sequence[ToolSpec]) -> str:
    return json.dumps(
        [[t.name, t.description, t.input_schema.model_json_schema()] for t in tools],
        ensure_ascii=False,
        sort_keys=True,
    )


def prefix_of(node: CacheNode, request: LLMRequest) -> str:
    """What the cache keys on, in the API's order: tools, then system."""
    return _tools_text(node.tools) + request.system


def _request_bytes(node: CacheNode, request: LLMRequest) -> int:
    parts = [prefix_of(node, request), *(m.content for m in request.messages)]
    if node.schema is not None:
        parts.append(json.dumps(node.schema.model_json_schema()))
    return sum(len(p.encode("utf-8")) for p in parts)


def classify(second: Usage) -> str:
    """The outcome from the second call's usage."""
    if second.cache_read_tokens > 0:
        return CACHED
    if second.cache_write_tokens > 0:
        return "invalidated"
    return "not_cached"


async def _call(llm: LLMClient, node: CacheNode, request: LLMRequest) -> Usage:
    if node.schema is None:
        return (await llm.tool_step(request, node.tools)).usage
    return (await llm.structured(request, node.schema)).usage


async def run_node(llm: LLMClient, node: CacheNode) -> NodeResult:
    """The node's two calls, one after the other (the second must see the
    first's write)."""
    requests = [node.build(text) for text in PROBES]
    size = len(prefix_of(node, requests[0]).encode("utf-8"))
    usages: list[Usage] = []
    try:
        for request in requests:
            usages.append(await _call(llm, node, request))
    except LLMError as exc:
        return NodeResult(node.name, f"error:{type(exc).__name__}", size, tuple(usages))
    return NodeResult(node.name, classify(usages[-1]), size, tuple(usages))


async def smoke(llm: LLMClient, nodes: Sequence[CacheNode]) -> list[NodeResult]:
    return [await run_node(llm, node) for node in nodes]


def estimate(
    nodes: Sequence[CacheNode], prices: PriceTable, models: Mapping[Tier, str]
) -> Decimal:
    """An upper estimate: every call writes its whole request to the cache and
    spends its whole ``max_tokens``."""
    total = Decimal(0)
    for node in nodes:
        for text in PROBES:
            request = node.build(text)
            usage = Usage(
                input_tokens=0,
                output_tokens=request.max_tokens,
                cache_read_tokens=0,
                cache_write_tokens=_request_bytes(node, request) + OVERHEAD_TOKENS,
                model=models[request.tier],
                latency_ms=0,
            )
            total += cost_usd(usage, prices)
    return total


def results(run: Sequence[NodeResult]) -> dict[str, Any]:
    """The run's JSON: outcomes and token counts only, no model text."""
    return {
        "passed": bool(run) and all(r.outcome == CACHED for r in run),
        "nodes": [
            {
                "node": r.node,
                "outcome": r.outcome,
                "prefix_bytes": r.prefix_bytes,
                "model": r.usages[0].model if r.usages else None,
                "cache_read_tokens": [u.cache_read_tokens for u in r.usages],
                "cache_write_tokens": [u.cache_write_tokens for u in r.usages],
                "input_tokens": [u.input_tokens for u in r.usages],
            }
            for r in run
        ],
    }
