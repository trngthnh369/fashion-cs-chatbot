"""What the runner does when a turn's model calls failed (exception-matrix 13-18).

``understand`` and ``general_fallback`` turn every ``LLMError`` into a reading
or a flow result that says nothing; the per-turn ``BudgetedLLM`` keeps the
verdict, and ``reaction`` maps it to one of:

- ``cost_cap``: the conversation budget refused a call (row 18): a handoff.
- ``shared_budget``: a page or the global budget refused (the flood case): the
  fixed template and one alert per scope and window; no ticket.
- ``model_refused``: the model declined (row 15): a handoff.
- ``outage``: a retryable provider error, the breaker open (rows 13, 14), or
  the provider rejecting the request itself (a bad key, no credit): the
  template and one ``llm_unavailable`` alert per page and window, counting the
  messages it stands for; no ticket.
- ``none``: nothing to add (row 16 retried inside ``understand``; a flow whose
  model call failed after a good reading already says so through the
  controller, and raises no alert: recorded gap).

A flow that asked for a write needs no further model call, so ``none`` then.
"""

from __future__ import annotations

from typing import Literal

from fashioncs.engine.controller import TurnOutcome
from fashioncs.llm.budget import TurnVerdict

Reaction = Literal["none", "cost_cap", "shared_budget", "model_refused", "outage"]
CONVERSATION_PREFIX = "conversation:"


def reaction(verdict: TurnVerdict, outcome: TurnOutcome) -> Reaction:
    if outcome.commit is not None:
        return "none"
    scope = verdict.refused_scope
    if scope is not None and scope.startswith(CONVERSATION_PREFIX):
        return "cost_cap"
    if outcome.understanding.source != "fallback":
        return "none"  # the message was read: the flows' own outcome stands
    if scope is not None:
        return "shared_budget"
    if verdict.model_refused:
        return "model_refused"
    if verdict.outage or verdict.provider_rejected:
        return "outage"
    return "none"
