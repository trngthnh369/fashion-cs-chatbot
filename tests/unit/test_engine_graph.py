"""Phase 4 slice 2: the LangGraph run equals the plain run, and never traces."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import langsmith.utils as langsmith_utils
import pytest
from langchain_core.tracers.context import tracing_v2_callback_var
from langchain_core.tracers.langchain import LangChainTracer

import fashioncs.engine.graph as graph_module
from engine_support import (
    JACKET,
    LIST_PRICE,
    TEENCODE,
    RecordingTools,
    controller,
    output,
    variants,
)
from fashioncs.engine.controller import Controller, TurnInput
from fashioncs.engine.graph import TracerInstalled, TurnGraph
from fashioncs.engine.memory import EMPTY, Focus, Memory, Pending
from fashioncs.engine.register import Register
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    Understanding,
)
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import LLMOverloaded
from fashioncs.tools.base import ToolResult
from fashioncs.tools.ports import (
    SearchInput,
    SearchResult,
)

# --- the graph run equals the plain run --------------------------------------------


def _set_variants_two_colors(tools: RecordingTools) -> None:
    tools.variants = variants({"BLK": "Đen", "WHT": "Trắng"}, ("M",))
    tools.prices = {"OT007-WHT-M": (LIST_PRICE, LIST_PRICE)}


def _fail_search(tools: RecordingTools) -> None:
    tools.fail_search = True


def _unchanged(tools: RecordingTools) -> None:
    return None


GRAPH_CASES: list[tuple[str, list[Any], str, Any, Memory]] = [
    (
        "unaccented product",
        [
            output(
                (Intent.PRODUCT_INFO, 0.9),
                normalized_query="áo khoác chần bông size M giá bao nhiêu",
                entities=EntitiesOutput(size="M"),
            )
        ],
        "ao khoac chan bong size M gia bao nhieu",
        _unchanged,
        EMPTY,
    ),
    (
        "unaccented policy",
        [output((Intent.POLICY_FAQ, 0.9), normalized_query="hàng sale có dc đổi ko")],
        "hang sale co dc doi ko",
        _unchanged,
        EMPTY,
    ),
    (
        "two colors priced differently",
        [output((Intent.PRODUCT_INFO, 0.9), entities=EntitiesOutput(size="M"))],
        "áo khoác size M giá sao",
        _set_variants_two_colors,
        EMPTY,
    ),
    (
        "partial with an unbuilt flow",
        [
            output(
                (Intent.PRODUCT_INFO, 0.9),
                (Intent.STOCK_CHECK, 0.8),
                (Intent.ORDER_STATUS, 0.7),
            )
        ],
        "áo khoác giá sao, còn không, đơn tới đâu",
        _unchanged,
        EMPTY,
    ),
    ("model error", [LLMOverloaded("busy")], "ao khoac", _unchanged, EMPTY),
    (
        "tool down",
        [output((Intent.PRODUCT_INFO, 0.9))],
        "áo khoác giá sao",
        _fail_search,
        EMPTY,
    ),
    (
        "customer calls herself chi",
        [output((Intent.OTHER, 0.2), address_form="chi")],
        "chị hỏi chút",
        _unchanged,
        EMPTY,
    ),
    (
        "register carried in",
        [output((Intent.OTHER, 0.2))],
        "hỏi chút",
        _unchanged,
        Memory(register=Register("em", "chị")),
    ),
    (
        "stock answering a pending size",
        [output((Intent.OTHER, 0.3), entities=EntitiesOutput(size="M"))],
        "M",
        _unchanged,
        Memory(
            focus=Focus(style_code="OT007", name=JACKET),
            pending=Pending(flows=("stock_check",), ask="which_size"),
        ),
    ),
    (
        "size advice",
        [
            output(
                (Intent.SIZE_ADVICE, 0.9),
                entities=EntitiesOutput(height_cm=165, weight_kg=55),
            )
        ],
        "áo khoác chần bông cao 165cm nặng 55kg mặc size gì",
        _unchanged,
        EMPTY,
    ),
    (
        "order status",
        [
            output(
                (Intent.ORDER_STATUS, 0.9),
                entities=EntitiesOutput(order_id="LS-90001"),
            )
        ],
        "đơn LS-90001 tới đâu rồi",
        _unchanged,
        EMPTY,
    ),
    (
        "greeting",
        [output((Intent.SMALLTALK, 0.95))],
        "chào shop",
        _unchanged,
        EMPTY,
    ),
]


@pytest.mark.parametrize(
    ("script", "text", "setup", "memory"),
    [case[1:] for case in GRAPH_CASES],
    ids=[case[0] for case in GRAPH_CASES],
)
async def test_the_graph_run_equals_the_plain_run(
    script: list[Any], text: str, setup: Any, memory: Memory
) -> None:
    runs = []
    for use_graph in (False, True):
        engine, tools, llm = controller(*script)
        setup(tools)
        runner = TurnGraph(engine) if use_graph else engine
        outcome = await runner.handle(TurnInput(text), memory)
        runs.append((outcome, tools.calls, [r for r, _ in llm.calls]))

    (plain, plain_calls, plain_requests), (graph, graph_calls, graph_requests) = runs
    assert graph == plain
    assert graph_calls == plain_calls
    assert graph_requests == plain_requests


async def test_the_graph_refuses_an_empty_turn_like_the_plain_run() -> None:
    engine, _, _ = controller()

    with pytest.raises(ValueError, match="needs text"):
        await TurnGraph(engine).handle(TurnInput("  "))


@pytest.fixture
def tracing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything LangSmith needs to export, pointed at a dead local port."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-not-a-key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")


@pytest.mark.usefixtures("tracing_env")
async def test_the_graph_never_traces_to_langsmith(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, list[object]] = {"model": [], "route": [], "tool": []}
    tracers: list[object] = []
    real_init = LangChainTracer.__init__

    def recording_init(self: LangChainTracer, *args: Any, **kwargs: Any) -> None:
        tracers.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(LangChainTracer, "__init__", recording_init)
    real_route = graph_module.route

    def probed_route(u: Understanding, pending: Any = None) -> Any:
        seen["route"].append(langsmith_utils.tracing_is_enabled())
        return real_route(u, pending)

    monkeypatch.setattr(graph_module, "route", probed_route)

    class ProbeLLM(FakeLLM):
        async def structured(self, request: Any, schema: Any) -> Any:
            seen["model"].append(langsmith_utils.tracing_is_enabled())
            return await super().structured(request, schema)

    class ProbeTools(RecordingTools):
        async def search_products(self, inp: SearchInput) -> ToolResult[SearchResult]:
            seen["tool"].append(langsmith_utils.tracing_is_enabled())
            return await super().search_products(inp)

    llm = ProbeLLM(script=[output((Intent.PRODUCT_INFO, 0.9))])
    engine = Controller(llm=llm, tools=ProbeTools(llm), teencode=TEENCODE)
    assert langsmith_utils.tracing_is_enabled() is True  # the environment asks

    await TurnGraph(engine).handle(TurnInput("áo khoác giá sao"))

    assert seen == {"model": [False], "route": [False], "tool": [False]}
    assert tracers == []


async def test_the_graph_refuses_to_run_under_a_caller_tracer() -> None:
    # What ``tracing_v2_enabled()`` sets, without a real LangSmith client.
    engine, tools, llm = controller(output((Intent.OTHER, 0.2)))
    token = tracing_v2_callback_var.set(cast(Any, object()))
    try:
        with pytest.raises(TracerInstalled):
            await TurnGraph(engine).handle(TurnInput("chào shop"))
    finally:
        tracing_v2_callback_var.reset(token)

    assert llm.calls == []
    assert tools.calls == []


def test_only_turn_graph_builds_or_runs_the_graph() -> None:
    src = Path(__file__).resolve().parents[2] / "src" / "fashioncs"
    offenders = [
        path.relative_to(src).as_posix()
        for path in src.rglob("*.py")
        if path.name != "graph.py"
        and any(
            needle in path.read_text(encoding="utf-8")
            for needle in ("_build_graph", "StateGraph(", ".ainvoke(", ".astream(")
        )
    ]

    assert offenders == []
