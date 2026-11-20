"""The deterministic controller: understand, route, run flows, render.

Code owns the order of steps and every decision between them; the model is called
once, by ``understand``, and its output is validated before anything uses it. The
nodes are plain async functions over typed values (state in, state out), so a
graph runtime with a checkpointer can wrap them later without changing a node; that
wiring is not built yet (phase-04 file).

``status`` of a turn:

- ``replied``: ``reply`` answers everything that was routed;
- ``partial``: ``reply`` answers part of it; ``pending`` lists routed flows not
  built yet and ``failed`` the ones whose tools failed, so the caller can add an
  apology or a handoff instead of letting a request vanish;
- ``not_built``: nothing to say because every routed flow is unbuilt;
- ``unavailable``: a tool failed and nothing else could be said.

The caller decides what to do with the last three (later: a staff handoff); the
controller never invents a reply for them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from fashioncs.engine.flows import BUILT, FlowResult, ToolGateway
from fashioncs.engine.register import DEFAULT, Register
from fashioncs.engine.render import Segment, render
from fashioncs.engine.routing import Flow, RouteDecision, route
from fashioncs.engine.understanding import Understanding, understand
from fashioncs.knowledge.normalize import Teencode
from fashioncs.llm.port import LLMClient, Message

TurnStatus = Literal["replied", "partial", "not_built", "unavailable"]


@dataclass(frozen=True, slots=True)
class TurnInput:
    text: str
    image_present: bool = False
    history: tuple[Message, ...] = ()


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    understanding: Understanding
    decision: RouteDecision
    results: tuple[FlowResult, ...]
    register: Register
    segments: tuple[Segment, ...]
    reply: str | None
    status: TurnStatus
    pending: tuple[Flow, ...]
    failed: tuple[Flow, ...]


@dataclass(frozen=True, slots=True)
class Controller:
    llm: LLMClient
    tools: ToolGateway
    teencode: Teencode

    async def handle(
        self, turn: TurnInput, register: Register = DEFAULT
    ) -> TurnOutcome:
        text = turn.text.strip()
        if not text:
            raise ValueError("a turn needs text (image-only turns are not built)")
        u = await understand(
            self.llm,
            text,
            teencode=self.teencode,
            history=turn.history,
            image_present=turn.image_present,
        )
        reg = register.follow(u.address_form)
        decision = route(u)
        results = [await self._run(flow, u) for flow in decision.flows]
        built = tuple(r for r in results if r is not None)
        segments = (*(s for r in built for s in r.segments), *decision.asks)
        pending = tuple(
            f for f, r in zip(decision.flows, results, strict=True) if r is None
        )
        failed = tuple(r.flow for r in built if r.status == "unavailable")
        status: TurnStatus = "replied"
        if not segments:
            status = "unavailable" if failed else "not_built"
        elif pending or failed:
            status = "partial"
        reply = render(segments, reg, u.language) if segments else None
        return TurnOutcome(
            understanding=u,
            decision=decision,
            results=built,
            register=reg,
            segments=segments,
            reply=reply,
            status=status,
            pending=pending,
            failed=failed,
        )

    async def _run(self, flow: Flow, u: Understanding) -> FlowResult | None:
        node = BUILT.get(flow)
        return await node(u, self.tools) if node is not None else None
