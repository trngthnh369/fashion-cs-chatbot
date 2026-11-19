---
phase_id: phase-08-ops-rollout
status: pending
effort: medium
---

# Phase 8: Observability, cost, ops, rollout

## Goal

The bot can be watched, costed, stopped and improved, and a written runbook shows how it would go live.

## Steps

- [ ] Traces: one record per turn in `turn_traces` (route, intents, guard events, tool call ids and result codes, retrieval ids and signals, snapshot, build and generation ids, model, tokens including cache reads and writes, per-stage latency, cost, post-check outcome) under the Phase 5 log allowlist; written through a buffered batch writer, with turns stuck "running" past the deadline marked as errored and a retention window on traces (ideas from GoClaw `internal/tracing/collector.go`); optional OpenTelemetry export behind config.
- [ ] Cost tracking: per turn, per conversation, per day, reconciled from `Usage` against the Phase 5 reservations (the reservation, not this report, enforces the cap); prompt-cache hit rate reported.
- [ ] Ops endpoints (local, token-protected): `/health` (DB, Redis, index staleness, provider circuit state), kill switch (global and per page), takeover release.
- [ ] Continuous improvement loop: the daily digest groups failures (post-check failures, abstentions, handoffs by reason, low judge scores), a reviewer turns recurring ones into knowledge edits or new scenarios, and the regression gate guards the fix.
- [ ] `docs/rollout.md` runbook (below) and a short `README.md` for portfolio readers (architecture diagram, demo GIF, eval results).

## Rollout runbook (documented, not executed)

| Stage | What happens | Entry criteria | Exit criteria | Rollback |
|---|---|---|---|---|
| 0. Shadow | Bot drafts replies on real traffic; nothing is sent; drafts compared with staff replies | Tier 3 green; security review closed | Fact correctness 100% on sampled drafts; agreement with staff answers above an agreed bar for 2 weeks | Turn off the shadow consumer |
| 1. Staff-assist | Drafts shown as suggestions in the inbox tool; staff edit and send | Shadow exit met | Suggestion acceptance rate and edit distance stable; zero fact errors | Hide suggestions |
| 2. One page, limited | Bot replies directly on one page for selected intents and hours; instant takeover | Assist exit met; on-call staff named | Resolution, handoff correctness, latency and cost at target for 2 weeks; no incident | Kill switch per page |
| 3. Wider | More intents, hours, pages | Stage 2 exit met | Ongoing metrics review | Kill switch, revert to stage 2 scope |

Incident rule: any wrong price, stock or policy statement reaching a customer triggers the kill switch for that page, a post-mortem and a regression scenario before re-enabling.

## Success criteria

- A simulator session shows the trace panel, the cost counter, the kill switch and takeover working.
- `docs/rollout.md` and `README.md` written; `/docs-update` brings the docs layer in line with the code.

## Risks

- Cost or latency creep from prompt growth: the gate tracks both; prompt size is reported per node.
