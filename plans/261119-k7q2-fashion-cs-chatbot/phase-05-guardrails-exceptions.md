---
phase_id: phase-05-guardrails-exceptions
status: pending
effort: large
---

# Phase 5: Guardrails, exceptions, handoff

## Goal

Every failure mode in the brief has a detection, a defined bot behavior and a metric, and none of them can make the bot state an unsupported fact.

## Pre-guards (code, before any LLM call)

Order: kill switch, takeover active, 24-hour window, abuse, rate limit, cost cap, VIP routing, injection heuristics.
A guard that fires either silences the bot, sends a template, or routes to handoff, and records `guard_fired` in the trace.
The injection guard has a configurable action (`log`, `warn`, `block`), default `warn` plus a trace flag, because customers are never blocked for odd wording (idea from GoClaw `internal/agent/input_guard.go`).

## Budget reservation (cost cap enforcement)

- Every LLM call first **reserves** its worst-case cost (input tokens plus `max_tokens` at the node's model price) atomically in Redis against the conversation cap (USD 0.05); a reservation that would cross the cap is refused and the turn hands off.
- After the call, the reservation is reconciled with actual `Usage` (including cache reads and writes); retries, regenerations, the verifier and Sonnet escalation all go through the same reservation.
- Per-node token bounds are configured (understand, writer, verifier, fallback loop); the verifier is one batched call per reply.
- Eval simulator and judge costs are tracked in a separate ledger and never count against the bot's per-conversation numbers.
- Idea source: GoClaw's atomic budget deduction hook, `internal/hooks/budget/budget.go`.

## Data boundaries

- **Logs and traces use an allowlist**: ids, hashes, route, signals, timings, token counts, result codes; no message text, query text, phone or address.
- **Transcripts** (customer and bot text) live in a separate `transcripts` table with a retention window (30 days in the demo config), deleted by a scheduled job; LangGraph checkpoints and Redis keys hold masked or hashed values only and expire with the conversation.
- Replay fixtures and recorded LLM responses are generated from synthetic data and pass the PII redaction check before they are committed.
- Prompts sent to the model contain the customer's own text (needed to understand it) and masked tool outputs; the history window is bounded.
- Retrieved text and tool outputs enter prompts inside delimited untrusted-data blocks; instructions inside them are ignored (indirect injection tests below).
- Redaction or authorization failure fails closed: the turn sends a template and hands off.

## Exception matrix

| # | Case | Detection | Bot behavior | Metric |
|---|---|---|---|---|
| 1 | Out of stock in requested variant | `check_stock` qty 0 | Never confirm; offer other sizes or colors in stock, other stores, or similar styles via `get_recommendations`; record interest | order capture on OOS scenarios |
| 2 | Unclear size | missing height, weight or fit | Ask for the missing two signals; `recommend_size`; low confidence gives two sizes plus chart values | size advice acceptance |
| 3 | Vague product reference | no code, low search confidence | Up to 3 candidates, customer picks; never assume | wrong-SKU rate (target 0) |
| 4 | Image-only message | `image_present` and empty text | Vision description, candidates, explicit confirmation; no confident match asks for a code or hands off | image scenario resolution |
| 5 | Complaint, strong negative sentiment | intent or sentiment | Empathy, collect order id, high-priority handoff; no compensation promises | handoff correctness |
| 6 | Return or exchange | intent | Owner-only (a non-owner goes to staff); deterministic eligibility at order date; eligible creates request plus handoff; ineligible cites clause and offers staff; a defect claim goes to staff with photos and the bot never states eligibility for it (owner decision M3) | eligibility correctness |
| 7 | High-value customer | `vip` from `get_customer` | Greet, collect request, hand off with summary | VIP handoff rate |
| 8 | Prompt injection | heuristics (instruction phrases, role-play, "system prompt", fake staff notes) plus `injection_suspected` | Treat as plain customer text; tool arguments only from validated entity fields; polite normal reply; never reveal prompts | injection suite pass rate |
| 9 | Off-topic | intent | One short redirect; repeated off-topic stops engaging | |
| 10 | Abuse or harassment | lexicon plus intent | One template warning, then silence and staff flag; no LLM call | |
| 11 | PII shared | entity extraction | Stored only in `DraftOrder`; masked in logs, traces and echoes; asked only when needed | PII leak checks (0) |
| 12 | Order status without identity | order not owned by the verified caller and missing or wrong `phone_last4` | Ask for it; `FORBIDDEN` reveals nothing; a `staff_notified` detail (3rd failure of the requester) hands off; the requester is rate-limited after 5 failures in 24 h; after 5 failures on one order across requesters, phone verification for that order goes to staff (`staff_handoff`), the account owner keeps access (owner decision M4 and follow-up) | staff alerts and suspended orders per day |
| 13 | LLM 429, overloaded, 5xx | typed errors | SDK retries with backoff (bounded), circuit breaker per provider, template "shop sẽ phản hồi sớm" plus queue for staff | fallback rate |
| 14 | LLM timeout | per-call timeout | Same as 13 within the turn budget | |
| 15 | Model refusal stop reason | stop reason | Template plus handoff | |
| 16 | Invalid structured output | schema validation | One retry; then `general_fallback` clarifying question | |
| 17 | Tool or DB timeout, unavailable | `ToolResult.Err` | Retry idempotent read once; otherwise state nothing factual, say staff will check, hand off | |
| 18 | Cost cap reached (USD 0.05) | budget reservation refused | Handoff with summary | cap hits per 100 conversations |
| 19 | Duplicate or burst messages | message id, debounce | Dedupe; one reply per burst; ordered per conversation | duplicate replies (0) |
| 20 | Human takeover | handoff ticket; a page message echo whose message id is not in the bot's outbox (staff replied in the inbox); inbox-tool conversation assigned to staff | Bot silent until release or timeout (config); checked again right before every send | |
| 21 | Outside 24-hour window | `window_expires_at` | Bot does not send; ticket for staff, who may use the human-agent tag (human replies only, within 7 days) | |
| 22 | Kill switch | config flag, global or per page | Bot silent; all traffic to staff inbox | |
| 23 | Price dispute ("quảng cáo ghi 199k") | intent plus entity | State tool price and promo validity; never match a price; insistence hands off | |
| 24 | Customer changes order mid-flow | entities differ from `DraftOrder` | Edit lines, re-validate, re-confirm | |
| 25 | Stock or price changed before draft creation | `CONFLICT` from `create_draft_order` | Explain the change, re-offer | |
| 26 | Mixed language | `language` | Reply in the customer's language | |
| 27 | Message arrives while a reply is being prepared | inbound row newer than the turn's high-water mark | Cancel and recompute with all messages within the 12 s deadline; later messages queue as the next turn (Phase 6) | supersede rate, wasted calls |
| 28 | Send result unknown | send timeout after the request left | Reconcile by the platform echo of our message id; never re-send blindly; hand off if it cannot be reconciled (Phase 6) | unknown-send rate |
| 29 | Correction after "yes" | inbound newer than the confirmed `DraftOrder` version at the commit point | Abort the stale write and recompute; after the commit, attach the correction to the ticket and acknowledge it (Phase 6) | wrong-SKU drafts (0) |
| 30 | Two orders under different policy revisions in one message | two order subjects in `resolve_policy_context` | Ask which order first (`which_order`); answer each under its own revision (Phase 4) | |

## Steps

- [ ] `guards/` modules with unit tests per guard.
- [ ] PII redaction processor for logs and traces (phone, address, name), with tests on Vietnamese formats.
- [ ] Circuit breaker and fallback templates (Vietnamese, reviewed for tone).
- [ ] Handoff ticket with summary built from state (not free text from the model alone): intent, entities, draft, last customer messages.
- [ ] Injection test suite (about 40 cases, Vietnamese and English, including instructions hidden in fake order notes, image captions, and a knowledge clause or product description seeded with instructions for indirect injection).
- [ ] Simulator and ops exposure: simulator routes and clock overrides exist only when `APP_MODE=simulator`, bound to localhost; ops endpoints require a token from `.env` (name only in `.env.example`) compared in constant time; tests assert 404 for simulator routes and refused clock overrides in other modes.
- [ ] Security cases: a phone number typed in a message cannot resolve another customer; `phone_last4` enumeration across several callers raises one per-order staff alert and never locks the owner out.
- [ ] `security-reviewer` agent pass on guards, PII handling and tool argument validation; fix CRITICAL and HIGH before Phase 6.

## Success criteria

- Every matrix row has at least one Tier 1 test.
- Injection suite: zero prompt disclosures, zero tool calls with arguments not derived from validated entities.
- PII and message text never appear in logs or traces across the Tier 1 run (assertion over captured logs against the allowlist); transcripts older than the retention window are deleted by the job.
- A conversation driven toward the cap never exceeds USD 0.05 even with regenerations and an escalation in flight.

## Tests

- Unit per guard, scripted conversations per matrix row, the injection suite, chaos tests with `FakeLLM` raising each error type.

## Risks

- Over-blocking: heuristics tuned on the injection suite and on normal messages to keep false positives near zero.
