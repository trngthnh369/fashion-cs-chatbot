# Production Rollout Runbook

> **Portfolio boundary:** This is a documented rollout runbook adapted from `plans/261119-k7q2-fashion-cs-chatbot/phase-08-ops-rollout.md`. All data in this repository is 100% synthetic (*Lanh Studio*), and the bot has **never** been connected to or deployed on any real Facebook Page.

## 1. Pre-Rollout Gates (Required Before Stage 0)

Before any production or sandbox page traffic reaches the webhook:

1. **Keyed Evaluation & Regression Gate Green:**
   - Run the Tier 2 simulated-customer suite against the real model (`uv run fashioncs eval local --yes`) to establish/verify the owner baseline.
   - Measure HTTP-path latency under the frozen protocol (`uv run fashioncs eval latency --yes`) and verify prompt caching (`uv run fashioncs eval cache-smoke --yes`).
   - Run the Tier 3 regression gate against the committed baseline (`uv run fashioncs eval gate --run <report.json>`).
2. **Security & Transport Readiness:**
   - Security review closed with zero open Critical/High findings.
   - Serve `fashioncs.api.app:create_app` behind HTTPS with an ASGI server (for example `uvicorn` with `log_config=None` so access logs route through the allowlist logger).
3. **Production Environment (`FASHIONCS_APP_MODE=prod`):**
   - `config.py` enforces a non-empty `FASHIONCS_POSTGRES_PASSWORD`, a 32+ character `FASHIONCS_TRACE_HASH_KEY`, Anthropic API base URL validation, Messenger app secret / verify token / page allow-list (`FASHIONCS_MESSENGER_PAGE_TOKENS`), and `FASHIONCS_MESSENGER_APP_ID`.
   - `uv run fashioncs run` verifies a current published retrieval index and the live ONNX encoder (`--encoder live`) before starting; reindexing requires a worker restart because the index build is pinned at startup.

## 2. Staged Rollout Matrix

| Stage | What happens | Entry criteria | Exit criteria | Rollback |
|---|---|---|---|---|
| **0. Shadow** | Bot drafts replies on real traffic; nothing is sent; drafts compared with staff replies | Tier 3 green; security review closed | Fact correctness 100% on sampled drafts; agreement with staff answers above an agreed bar for 2 weeks | Turn off the shadow consumer |
| **1. Staff-assist** | Drafts shown as suggestions in the inbox tool; staff edit and send | Shadow exit met | Suggestion acceptance rate and edit distance stable; zero fact errors | Hide suggestions |
| **2. One page, limited** | Bot replies directly on one page for selected intents and hours; instant takeover | Assist exit met; on-call staff named | Resolution, handoff correctness, latency and cost at target for 2 weeks; no incident | Kill switch per page |
| **3. Wider** | More intents, hours, pages | Stage 2 exit met | Ongoing metrics review | Kill switch, revert to stage 2 scope |

### Incident Rule

Any wrong price, stock level, or policy statement reaching a customer triggers:
1. Immediate per-page kill switch (`bot off --page <page_id>`).
2. Root-cause post-mortem.
3. A committed regression scenario guarding the fix before re-enabling the page.

## 3. Operational Controls (Implemented CLI)

All operational commands run via `uv run fashioncs <command>`:

- **Kill switch (global and per-page):**
  - `uv run fashioncs bot off --by <staff_id> [--page <page_id>]` — silences the bot immediately (inbound messages are still stored; nothing is sent).
  - `uv run fashioncs bot on --by <staff_id> [--page <page_id>]` — re-enables replies (a page switch never overrides a global `off`).
  - `uv run fashioncs bot status` — lists active switch scopes, state, actor, and Vietnam-local timestamps.
- **Staff takeover & alert triage:**
  - `uv run fashioncs staff take <conversation_id> --by <staff_id>` / `staff release <conversation_id> --by <staff_id>` (explicit release is the only way a taken-over conversation returns to the bot).
  - `uv run fashioncs staff replied <conversation_id> --by <staff_id>` / `staff close-ticket <ticket_id> --by <staff_id>`.
  - `uv run fashioncs staff alerts [--limit 50]` / `staff ack <alert_id> --by <staff_id>` / `staff unconfirmed [--page <page_id>]`.
  - `uv run fashioncs staff sweep` — scheduled job to re-alert/escalate stale takeovers and flag replies lacking a confirming echo.
- **Privacy & data retention (dry-run by default):**
  - `uv run fashioncs retention transcripts [--apply --by <staff_id>]` — scrubs old turn text, idle conversation state, and unconverted draft contacts (holding open tickets up to the configured maximum).
  - `uv run fashioncs retention ledger [--apply --by <staff_id>]` — prunes expired budget windows and consumed turn rows without resetting active caps.
- **Process supervision:**
  - `uv run fashioncs run` exits non-zero if `loop_failure_limit` consecutive worker/scheduler failures occur (default `12`) so a process supervisor alerts and restarts cleanly.
- **Continuous improvement loop:**
  - Generate report: `uv run fashioncs eval report`
  - Group failures & proposals: `uv run fashioncs eval digest --report eval/reports/tier1-<date>.json`
  - Turn recurring failures into knowledge edits or scenarios, then verify with `uv run fashioncs eval gate --run <report.json>`.

## 4. Planned Phase 8 Additions (Not Yet Built)

The following Phase 8 items in `plans/261119-k7q2-fashion-cs-chatbot/phase-08-ops-rollout.md` remain planned future work beyond the current repository scope:
- Buffered `turn_traces` database collector and optional OpenTelemetry export.
- Local token-protected HTTP ops endpoints (`/health`, HTTP kill switch, HTTP takeover release) — currently implemented as DB-backed CLI controls.
- Reconciled daily cost reporting summary against budget reservations.
