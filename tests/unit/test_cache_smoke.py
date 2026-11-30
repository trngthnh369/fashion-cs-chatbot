"""The prompt-cache smoke test, on a fake that caches by prefix (Phase 7.6)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr
from typer.testing import CliRunner

from fashioncs import cli
from fashioncs.config import PROJECT_ROOT, Settings
from fashioncs.eval.cache_smoke import (
    CACHED,
    CacheNode,
    cached_nodes,
    estimate,
    prefix_of,
    results,
    smoke,
)
from fashioncs.eval.families import coverage_set
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import (
    LLMOverloaded,
    LLMRequest,
    LLMResult,
    Tier,
    ToolSpec,
    ToolStep,
    ToolTurn,
    Usage,
)
from fashioncs.llm.pricing import load_prices

TEENCODE = load_teencode(PROJECT_ROOT / "knowledge" / "teencode.yaml")
NODES = cached_nodes(coverage_set(PROJECT_ROOT / "eval" / "families", TEENCODE)[0])
TEXTS = ("áo sơ mi trắng size M", "chính sách đổi trả")
runner = CliRunner()


class PrefixCache:
    """A fake API cache: a prefix it has seen is read, a new one is written,
    and one under ``minimum`` bytes is neither (the marker is ignored)."""

    def __init__(self, nodes: tuple[CacheNode, ...], minimum: int = 0) -> None:
        self._tools = {n.name: n for n in nodes}
        self._seen: set[str] = set()
        self._minimum = minimum
        self.calls = 0

    def _usage(self, prefix: str) -> Usage:
        self.calls += 1
        size = len(prefix.encode("utf-8"))
        key = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        read = write = 0
        if size >= self._minimum:
            read, write = (size, 0) if key in self._seen else (0, size)
            self._seen.add(key)
        return Usage(10, 5, read, write, "fake-llm", 1)

    def _node(self, request: LLMRequest, tools: tuple[ToolSpec, ...]) -> CacheNode:
        return CacheNode("probe", lambda _t: request, None, tools)

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        prefix = prefix_of(self._node(request, ()), request)
        return LLMResult(schema.model_construct(), self._usage(prefix))

    async def text(self, request: LLMRequest) -> LLMResult[str]:
        raise AssertionError("no node asks for text")

    async def tool_step(
        self,
        request: LLMRequest,
        tools: tuple[ToolSpec, ...],
        steps: tuple[ToolStep, ...] = (),
    ) -> LLMResult[ToolTurn]:
        prefix = prefix_of(self._node(request, tools), request)
        return LLMResult(ToolTurn(calls=()), self._usage(prefix))

    async def aclose(self) -> None:
        return None


class Failing(PrefixCache):
    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        raise LLMOverloaded("busy")


@pytest.mark.parametrize("node", NODES, ids=lambda n: n.name)
def test_every_cached_node_keeps_its_prefix_across_turns(node: CacheNode) -> None:
    one, two = (node.build(t) for t in TEXTS)

    assert prefix_of(node, one) == prefix_of(node, two)
    assert one.messages != two.messages
    assert all(t not in prefix_of(node, one) for t in TEXTS)


def test_the_nodes_cover_every_prompt_file() -> None:
    prompts = {p.name for p in (PROJECT_ROOT / "src/fashioncs/llm/prompts").iterdir()}
    systems = {n.build(TEXTS[0]).system for n in NODES}
    texts = {
        p: (PROJECT_ROOT / "src/fashioncs/llm/prompts" / p)
        .read_text(encoding="utf-8")
        .strip()
        for p in prompts
    }

    assert set(texts.values()) <= systems


async def test_a_stable_prefix_is_read_on_the_second_turn() -> None:
    run = await smoke(PrefixCache(NODES), NODES)

    assert [r.outcome for r in run] == [CACHED] * len(NODES)
    assert results(run)["passed"] is True


async def test_a_per_turn_value_in_the_prefix_is_reported_invalidated() -> None:
    understand = NODES[0]

    def leaky(text: str) -> LLMRequest:
        request = understand.build(text)
        return replace(request, system=request.system + text)

    nodes = (replace(understand, build=leaky), *NODES[1:])
    run = await smoke(PrefixCache(nodes), nodes)

    assert run[0].outcome == "invalidated"
    assert results(run)["passed"] is False


async def test_a_prefix_under_the_minimum_is_reported_not_cached() -> None:
    run = await smoke(PrefixCache(NODES, minimum=10**9), NODES)

    assert {r.outcome for r in run} == {"not_cached"}
    assert results(run)["passed"] is False


async def test_zero_usage_never_passes() -> None:
    tools_only = tuple(n for n in NODES if n.schema is None)
    llm = FakeLLM(script=[ToolTurn(calls=()), ToolTurn(calls=())])

    run = await smoke(llm, tools_only)

    assert [r.outcome for r in run] == ["not_cached"]
    assert results(run)["passed"] is False


async def test_a_failed_call_is_an_error_not_a_pass() -> None:
    run = await smoke(Failing(NODES), NODES)

    assert run[0].outcome == "error:LLMOverloaded"
    assert results(run)["passed"] is False
    assert results([])["passed"] is False


def test_the_estimate_stays_under_the_checklist_line() -> None:
    models = {Tier.FAST: "claude-haiku-5-5", Tier.STRONG: "claude-sonnet-5-5"}

    spend = estimate(NODES, load_prices(), models)

    assert Decimal(0) < spend < Decimal("0.05")


def _keyed() -> Settings:
    return Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test-not-real"))


def _never(*_args: object) -> None:
    raise AssertionError("the smoke run must not start")


def test_cache_smoke_refuses_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_cache_smoke", _never)

    result = runner.invoke(cli.app, ["eval", "cache-smoke", "--yes"])

    assert result.exit_code == 2
    assert "no model key" in result.output


def test_cache_smoke_estimates_and_waits_for_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_cache_smoke", _never)

    result = runner.invoke(cli.app, ["eval", "cache-smoke"])

    assert result.exit_code == 2
    assert "estimate: at most USD" in result.output
    assert "add --yes" in result.output


def test_cache_smoke_writes_its_json_and_fails_on_a_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run(_settings: Settings, nodes: Any) -> Any:
        first = nodes[0]
        leaky = (replace(first, build=lambda t: replace(first.build(t), system=t)),)
        return results(await smoke(PrefixCache(leaky), leaky))

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_cache_smoke", run)
    out = tmp_path / "smoke.json"

    result = runner.invoke(cli.app, ["eval", "cache-smoke", "--yes", "--out", str(out)])

    assert result.exit_code == 1
    assert "understand: invalidated" in result.output
    assert json.loads(out.read_text(encoding="utf-8"))["passed"] is False
