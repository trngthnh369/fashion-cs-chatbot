"""The controller's steps as a LangGraph ``StateGraph``.

Each node wraps one existing step unchanged (``Controller.understand_step``,
``route``, ``Controller.flows_step``, ``assemble``), in the plain run's order, so a
graph run and ``Controller.handle`` produce the same ``TurnOutcome`` from the same
inputs (tested). The graph adds no logic; it is the seam where the Postgres
checkpointer, persistence and later nodes attach.

No LangSmith tracing: ``langsmith`` arrives with LangGraph and would send turn
state (customer text) to an external service when ``LANGSMITH_TRACING`` or
``LANGCHAIN_TRACING_V2`` is set. ``TurnGraph`` is the only way to run the graph
(the compiled graph is never handed out), every run is wrapped in
``tracing_context(enabled=False)``, which ``langchain_core`` checks before the
environment, and a run refuses to start under a tracer the caller installed
(``tracing_v2_enabled``), which that switch does not override. Any later entry
point (streaming, resume) goes through ``TurnGraph`` for the same reason.
"""

from __future__ import annotations

from typing import Required, TypedDict

from langchain_core.tracers.context import tracing_v2_callback_var
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith.run_helpers import tracing_context

from fashioncs.engine.controller import Controller, TurnInput, TurnOutcome, assemble
from fashioncs.engine.gateway import FlowResult
from fashioncs.engine.memory import EMPTY, Memory
from fashioncs.engine.routing import RouteDecision, route
from fashioncs.engine.understanding import Understanding

UNDERSTAND = "understand"
ROUTE = "route"
FLOWS = "flows"
ASSEMBLE = "assemble"


class TracerInstalled(RuntimeError):
    """A caller-installed LangSmith tracer would export turn state."""


class TurnState(TypedDict, total=False):
    """What the nodes read and write; the caller gives the two required keys."""

    turn: Required[TurnInput]
    memory: Required[Memory]
    understanding: Understanding
    decision: RouteDecision
    results: tuple[FlowResult | None, ...]
    outcome: TurnOutcome


class TurnUpdate(TypedDict, total=False):
    """What one node returns: only the keys it fills."""

    understanding: Understanding
    decision: RouteDecision
    results: tuple[FlowResult | None, ...]
    outcome: TurnOutcome


_Compiled = CompiledStateGraph[TurnState, None, TurnState, TurnState]


def _build_graph(controller: Controller) -> _Compiled:
    """Compile the turn graph; private, so every run goes through ``TurnGraph``."""

    async def understand_node(state: TurnState) -> TurnUpdate:
        return {"understanding": await controller.understand_step(state["turn"])}

    def route_node(state: TurnState) -> TurnUpdate:
        return {"decision": route(state["understanding"], state["memory"].pending)}

    async def flows_node(state: TurnState) -> TurnUpdate:
        results = await controller.flows_step(
            state["understanding"], state["decision"], state["memory"]
        )
        return {"results": results}

    def assemble_node(state: TurnState) -> TurnUpdate:
        outcome = assemble(
            state["understanding"],
            state["memory"],
            state["decision"],
            state["results"],
        )
        return {"outcome": outcome}

    graph = StateGraph(TurnState)
    graph.add_node(UNDERSTAND, understand_node)
    graph.add_node(ROUTE, route_node)
    graph.add_node(FLOWS, flows_node)
    graph.add_node(ASSEMBLE, assemble_node)
    graph.add_edge(START, UNDERSTAND)
    graph.add_edge(UNDERSTAND, ROUTE)
    graph.add_edge(ROUTE, FLOWS)
    graph.add_edge(FLOWS, ASSEMBLE)
    graph.add_edge(ASSEMBLE, END)
    return graph.compile()


class TurnGraph:
    """Runs turns through the compiled graph; same contract as ``Controller``."""

    def __init__(self, controller: Controller) -> None:
        self.controller = controller
        self._graph = _build_graph(controller)

    async def handle(self, turn: TurnInput, memory: Memory = EMPTY) -> TurnOutcome:
        if tracing_v2_callback_var.get() is not None:
            raise TracerInstalled("refusing to run a turn under a LangSmith tracer")
        with tracing_context(enabled=False):
            final = await self._graph.ainvoke({"turn": turn, "memory": memory})
        outcome = final.get("outcome")
        if not isinstance(outcome, TurnOutcome):
            raise RuntimeError("the turn graph ended without an outcome")
        return outcome
