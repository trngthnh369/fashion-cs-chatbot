"""The deterministic controller: understand, route, run flows, render.

Code owns the order of steps and every decision between them; the model is called
once, by ``understand``, and its output is validated before anything uses it. A
turn is four named steps over typed values (``understand_step`` and ``flows_step``
are async methods, ``route`` and ``assemble`` pure functions); ``handle`` runs them
in order, and ``engine.graph`` runs the same steps as LangGraph nodes, with a test
holding both runs equal.

A turn takes the previous ``Memory`` (register, product in focus, pending question,
slots) and returns the next one in its outcome. The flows see this message's
entities with the remembered slots filled in where the message says nothing, so
an order id or a height given one turn earlier still counts; ``understanding`` in
the outcome stays what this message said.

``status`` of a turn:

- ``replied``: ``reply`` answers everything that was routed;
- ``partial``: ``reply`` answers part of it; ``unbuilt`` lists routed flows not
  built yet and ``failed`` the ones whose tools failed, so the caller can add an
  apology or a handoff instead of letting a request vanish;
- ``not_built``: nothing to say because every routed flow is unbuilt;
- ``unavailable``: a tool failed and nothing else could be said.

The caller decides what to do with the last three (later: a staff handoff); the
controller never invents a reply for them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from fashioncs.engine.drafts import CommitRequest
from fashioncs.engine.fallback_flow import general_fallback
from fashioncs.engine.flows import BUILT
from fashioncs.engine.gateway import FlowResult, ToolGateway, TurnCache
from fashioncs.engine.memory import (
    EMPTY,
    SLOT_FIELDS,
    Memory,
    Pending,
    Slots,
)
from fashioncs.engine.register import Register
from fashioncs.engine.render import Ask, Segment, render
from fashioncs.engine.routing import Flow, RouteDecision, route
from fashioncs.engine.understanding import (
    Understanding,
    order_ids_in,
    understand,
)
from fashioncs.engine.write_flows import STATEFUL
from fashioncs.knowledge.normalize import Teencode
from fashioncs.llm.port import LLMClient, Message

# ``committing``: a flow asked for a write and nothing else needs saying yet;
# the runner makes the write and renders its outcome.
TurnStatus = Literal["replied", "partial", "not_built", "unavailable", "committing"]


@dataclass(frozen=True, slots=True)
class TurnInput:
    text: str
    image_present: bool = False
    history: tuple[Message, ...] = ()
    # The pre-guard's injection heuristic fired (``warn``): the turn is flagged
    # whatever the model says, so the scoped tool loop stays off.
    injection_flag: bool = False


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    understanding: Understanding
    decision: RouteDecision
    results: tuple[FlowResult, ...]
    memory: Memory
    segments: tuple[Segment, ...]
    reply: str | None
    status: TurnStatus
    unbuilt: tuple[Flow, ...]
    failed: tuple[Flow, ...]
    # A write the runner must make at its commit point (engine/commit.py).
    commit: CommitRequest | None = None

    @property
    def register(self) -> Register:
        return self.memory.register


@dataclass(frozen=True, slots=True)
class Controller:
    llm: LLMClient
    tools: ToolGateway
    teencode: Teencode

    async def handle(self, turn: TurnInput, memory: Memory = EMPTY) -> TurnOutcome:
        """The plain run: the same steps, in the same order, as ``engine.graph``."""
        u = await self.understand_step(turn)
        decision = route(u, memory.pending)
        results = await self.flows_step(u, decision, memory)
        return assemble(u, memory, decision, results)

    async def understand_step(self, turn: TurnInput) -> Understanding:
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
        if turn.injection_flag and not u.injection_suspected:
            # Code raised it: the model can add the flag, never clear it.
            return replace(u, injection_suspected=True)
        return u

    async def flows_step(
        self, u: Understanding, decision: RouteDecision, memory: Memory
    ) -> tuple[FlowResult | None, ...]:
        """One result per routed flow, in order; ``None`` for a flow not built.

        The flows share one ``TurnCache``, so price and stock in one message read
        the product once, and see the entities with the remembered slots.
        """
        tools = TurnCache(self.tools)
        seen = with_slots(u, memory.slots)
        results = []
        for flow in decision.flows:
            results.append(await self._flow(flow, seen, tools, memory))
        return tuple(results)

    async def _flow(
        self, flow: Flow, u: Understanding, tools: TurnCache, memory: Memory
    ) -> FlowResult | None:
        if flow is Flow.GENERAL_FALLBACK:
            return await general_fallback(u, tools, self.llm)
        if (stateful := STATEFUL.get(flow)) is not None:
            return await stateful(u, tools, memory)
        node = BUILT.get(flow)
        return await node(u, tools, memory.focus) if node is not None else None


def _slots(u: Understanding, slots: Slots) -> Slots:
    """This message's values, the remembered ones where it gives none.

    A message that names an order id never falls back to the remembered one, even
    when its own id was dropped: a tail typed for that order must not be tried
    against another.
    """
    e = u.entities
    merged = {
        name: v if (v := getattr(e, name)) is not None else getattr(slots, name)
        for name in SLOT_FIELDS
    }
    if order_ids_in(u.text):
        merged["order_id"] = e.order_id
    return Slots(**merged)


def with_slots(u: Understanding, slots: Slots) -> Understanding:
    """``u`` with the remembered slots filled in; the phone tail is never one."""
    merged = _slots(u, slots)
    fields = {name: getattr(merged, name) for name in SLOT_FIELDS}
    return replace(u, entities=replace(u.entities, **fields))


def _merged(first: Ask, others: list[Ask]) -> Ask:
    """One ask of a kind; its options are the ones every asking flow can serve."""
    if not first.options:
        return first
    common = tuple(o for o in first.options if all(o in a.options for a in others))
    return replace(first, options=common or first.options)


def _unique(segments: list[Segment]) -> tuple[Segment, ...]:
    """Two flows asking one kind (price and stock both asking the size) ask once."""
    asks: dict[str, list[Ask]] = {}
    for segment in segments:
        if isinstance(segment, Ask):
            asks.setdefault(segment.kind.value, []).append(segment)
    kept: list[Segment] = []
    done: set[str] = set()
    for segment in segments:
        if not isinstance(segment, Ask):
            kept.append(segment)
        elif segment.kind.value not in done:
            done.add(segment.kind.value)
            kept.append(_merged(segment, asks[segment.kind.value][1:]))
    return tuple(kept)


def _next_memory(
    memory: Memory, u: Understanding, built: tuple[FlowResult, ...]
) -> Memory:
    focus = memory.focus
    for r in built:
        if r.focus is not None:
            focus = r.focus
        elif r.drop_focus:
            focus = None
    kind = next(
        (s.kind.value for r in built for s in r.segments if isinstance(s, Ask)), None
    )
    asked = None
    if kind is not None:
        flows = tuple(
            r.flow.value
            for r in built
            if any(isinstance(s, Ask) and s.kind.value == kind for s in r.segments)
        )
        asked = Pending(flows=flows, ask=kind)
    order, ret = memory.order, memory.ret
    for r in built:
        order = None if r.clear_order else (r.order or order)
        ret = None if r.clear_ret else (r.ret or ret)
    slots = _slots(u, memory.slots)
    if any(r.flow is Flow.ORDER_STATUS and r.status == "answered" for r in built):
        # Verified and answered: the id is not kept for a later, unrelated turn.
        slots = replace(slots, order_id=None)
    return Memory(
        register=memory.register.follow(u.address_form),
        focus=focus,
        pending=asked,
        slots=slots,
        order=order,
        ret=ret,
    )


def assemble(
    u: Understanding,
    memory: Memory,
    decision: RouteDecision,
    results: tuple[FlowResult | None, ...],
) -> TurnOutcome:
    """The turn's outcome from its steps; pure, so both runs share it."""
    built = tuple(r for r in results if r is not None)
    segments = _unique([*(s for r in built for s in r.segments), *decision.asks])
    unbuilt = tuple(
        f for f, r in zip(decision.flows, results, strict=True) if r is None
    )
    failed = tuple(r.flow for r in built if r.status == "unavailable")
    commit = next((r.commit for r in built if r.commit is not None), None)
    status: TurnStatus = "replied"
    if not segments and commit is not None:
        status = "committing"
    elif not segments:
        status = "unavailable" if failed else "not_built"
    elif unbuilt or failed:
        status = "partial"
    after = _next_memory(memory, u, built)
    reply = render(segments, after.register, u.language) if segments else None
    return TurnOutcome(
        understanding=u,
        decision=decision,
        results=built,
        memory=after,
        segments=segments,
        reply=reply,
        status=status,
        unbuilt=unbuilt,
        failed=failed,
        commit=commit,
    )
