"""``general_fallback``: a scoped, read-only tool loop for messages no flow fits.

The model may call ``search_products``, ``get_product`` and ``lookup_policy``, at
most ``MAX_TOOL_CALLS`` times; every call goes through the registry's model gate
(``call_from_model``: unknown names and write tools are refused, arguments are
validated), ``get_product`` only for a style code this loop's own search returned,
``lookup_policy`` only with a query and a topic: the policy day is the shop's
today, never a date the model chose (``PolicyAsk``).
What the tools return reaches the model as compact, code-built JSON (ids, names,
titles) inside an untrusted-data block.

The final answer is a separate ``structured`` call: ``products`` (style codes),
``policy`` (a clause id) or ``none``. Code keeps only ids the tools returned in
this turn and renders the reply (the product names, the clause's authored text,
or the scope line); the model writes no customer-facing text. A turn flagged
``injection_suspected`` never enters the loop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fashioncs.config import get_settings
from fashioncs.engine.applicability import (
    Subject,
    check_selection,
    picked,
    with_closure,
)
from fashioncs.engine.gateway import FlowResult, ToolGateway
from fashioncs.engine.memory import Focus
from fashioncs.engine.render import Ask, AskKind, PolicyClaim
from fashioncs.engine.routing import Flow
from fashioncs.engine.service_claims import Phrase, PhraseKind
from fashioncs.engine.understanding import Understanding, _escape
from fashioncs.engine.write_claims import ProductsFound
from fashioncs.llm.port import (
    LLMClient,
    LLMError,
    LLMRequest,
    Message,
    ToolCall,
    ToolOutcome,
    ToolSpec,
    ToolStep,
)
from fashioncs.tools.base import Ok
from fashioncs.tools.ports import (
    PolicyClause,
    PolicyResult,
    SearchInput,
    SearchResult,
)
from fashioncs.tools.product import GetProductInput, ProductInfo

log = structlog.get_logger(__name__)

PROMPT_PATH = Path(__file__).resolve().parents[1] / "llm" / "prompts" / "fallback.md"
MAX_TOOL_CALLS = 3
MAX_PRODUCTS = 3
MAX_MESSAGE_CHARS = 1000
MAX_RESULT_CHARS = 4000
SEARCH, PRODUCT, POLICY = "search_products", "get_product", "lookup_policy"


class PolicyAsk(BaseModel):
    """``lookup_policy`` as the model may call it: no ``as_of`` (a superseded
    revision would pass the check for its own day) and no ``restored_query``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1, max_length=300)
    topic: str | None = Field(default=None, pattern=r"^[a-z_]{2,32}$")


TOOLS = (
    ToolSpec(SEARCH, "Find products matching a description.", SearchInput),
    ToolSpec(PRODUCT, "Details of one product by style code.", GetProductInput),
    ToolSpec(POLICY, "Find the shop's policy clauses on a topic.", PolicyAsk),
)
FINAL_INSTRUCTION = (
    "Give the final answer now: products (style codes from your searches), "
    "policy (one clause id from your lookups) or none."
)


class FallbackAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["products", "policy", "none"]
    style_codes: list[str] = []
    clause_id: str | None = None


@cache
def system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


@dataclass
class _Seen:
    """What the tools returned this turn: the only ids the answer may use."""

    styles: dict[str, str] = field(default_factory=dict)  # style code -> name
    clauses: dict[str, PolicyClause] = field(default_factory=dict)
    clause_days: dict[str, date] = field(default_factory=dict)  # lookup's as_of
    calls: int = 0


def _error(call: ToolCall, message: str) -> ToolOutcome:
    return ToolOutcome(call.call_id, json.dumps({"error": message}), is_error=True)


def _compact(name: str, data: Any, seen: _Seen) -> str:
    """Code-built JSON of a result; records the ids the answer may then use."""
    if name == SEARCH and isinstance(data, SearchResult):
        found = [{"style_code": c.style_code, "name": c.name} for c in data.candidates]
        seen.styles.update({c.style_code: c.name for c in data.candidates})
        return json.dumps({"candidates": found}, ensure_ascii=False)
    if name == PRODUCT and isinstance(data, ProductInfo):
        info = {
            "style_code": data.style_code,
            "name": data.name,
            "category": data.category_name,
            "material": data.material,
            "fit": data.fit,
        }
        return json.dumps(info, ensure_ascii=False)
    if name == POLICY and isinstance(data, PolicyResult):
        for c in data.clauses:
            seen.clauses[c.clause_id] = c
            seen.clause_days[c.clause_id] = data.as_of
        found = [{"clause_id": c.clause_id, "title": c.title} for c in data.clauses]
        return json.dumps({"clauses": found}, ensure_ascii=False)
    return json.dumps({"error": "unexpected result"})


async def _run(call: ToolCall, tools: ToolGateway, seen: _Seen) -> ToolOutcome:
    # Every requested call counts, refused or not: a model looping on a refused
    # call spends the same budget.
    seen.calls += 1
    if seen.calls > MAX_TOOL_CALLS:
        return _error(call, "tool budget spent")
    if call.name not in {t.name for t in TOOLS}:
        return _error(call, "tool not available")
    if call.name == PRODUCT and call.arguments.get("style_code") not in seen.styles:
        return _error(call, "only a style code a search returned")
    arguments = call.arguments
    if call.name == POLICY:
        try:
            ask = PolicyAsk.model_validate(arguments)
        except ValidationError:
            return _error(call, "only a query and a topic")
        arguments = ask.model_dump(exclude_none=True)
    result = await tools.model_tool(call.name, arguments)
    if not isinstance(result, Ok):
        return _error(call, result.code.value)
    content = _escape(_compact(call.name, result.data, seen), MAX_RESULT_CHARS)
    return ToolOutcome(call.call_id, f"<tool_result>{content}</tool_result>")


def build_request(text: str, extra: str | None = None) -> LLMRequest:
    """The cached prefix (``system_prompt``) and the customer text after it;
    ``extra`` is the final-answer turn after the tool loop."""
    body = f"<customer>{_escape(text, MAX_MESSAGE_CHARS)}</customer>"
    messages = [Message("user", body)]
    if extra is not None:
        messages.append(Message("assistant", "Tool calls done."))
        messages.append(Message("user", extra))
    return LLMRequest(
        system=system_prompt(),
        messages=tuple(messages),
        max_tokens=get_settings().llm_fallback_max_tokens,
    )


def _findings(seen: _Seen) -> str:
    data = {
        "products": [{"style_code": k, "name": v} for k, v in seen.styles.items()],
        "clauses": [
            {"clause_id": k, "title": v.title} for k, v in seen.clauses.items()
        ],
    }
    return (
        f"<tool_results>{_escape(json.dumps(data, ensure_ascii=False), 4000)}"
        f"</tool_results>\n{FINAL_INSTRUCTION}"
    )


def _policy(clause_id: str, seen: _Seen, tools: ToolGateway) -> FlowResult:
    """The clause with its exceptions, checked like ``policy_faq``'s pick."""
    flow = Flow.GENERAL_FALLBACK
    day = seen.clause_days[clause_id]
    shown = with_closure(seen.clauses[clause_id], tuple(seen.clauses.values()))
    check = check_selection(picked(shown), Subject(day), tools.policy_snapshot(day))
    if check.action != "render":
        return FlowResult(flow, (Ask(AskKind.POLICY_UNCLEAR),), "asked")
    claims = tuple(PolicyClaim(c.clause_id, c.title, c.text) for c in shown)
    return FlowResult(flow, claims, "answered")


def _rendered(answer: FallbackAnswer, seen: _Seen, tools: ToolGateway) -> FlowResult:
    flow = Flow.GENERAL_FALLBACK
    if answer.kind == "products":
        codes = [c for c in dict.fromkeys(answer.style_codes) if c in seen.styles]
        names = tuple(seen.styles[c] for c in codes[:MAX_PRODUCTS])
        if names:
            focus = Focus(codes[0], names[0]) if len(names) == 1 else None
            return FlowResult(flow, (ProductsFound(names),), "answered", focus)
    if answer.kind == "policy" and answer.clause_id in seen.clauses:
        return _policy(answer.clause_id, seen, tools)
    return FlowResult(flow, (Phrase(PhraseKind.OFF_TOPIC),), "answered")


async def general_fallback(
    u: Understanding, tools: ToolGateway, llm: LLMClient
) -> FlowResult:
    flow = Flow.GENERAL_FALLBACK
    if u.injection_suspected:
        return FlowResult(flow, (Phrase(PhraseKind.OFF_TOPIC),), "answered")
    seen = _Seen()
    steps: list[ToolStep] = []
    try:
        # Bounded by rounds, not by calls that ran: the loop ends either way.
        for _ in range(MAX_TOOL_CALLS):
            if seen.calls >= MAX_TOOL_CALLS:
                break
            request = build_request(u.text)
            turn = (await llm.tool_step(request, TOOLS, tuple(steps))).content
            if not turn.calls:
                break
            outcomes = [await _run(c, tools, seen) for c in turn.calls]
            steps.append(ToolStep(turn=turn, outcomes=tuple(outcomes)))
        final = await llm.structured(
            build_request(u.text, _findings(seen)), FallbackAnswer
        )
    except LLMError as exc:
        log.warning("fallback_unavailable", error=type(exc).__name__)
        return FlowResult(flow, (), "unavailable")
    log.info("fallback_answer", kind=final.content.kind, tool_calls=seen.calls)
    return _rendered(final.content, seen, tools)
