---
phase_id: phase-05-guardrails-exceptions
status: in_progress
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

## Slice 1 (2026-11-22, offline): staff takeover, staff alerts, complaint flow

Coordinator decision (2026-11-22): start Phase 5 offline with staff takeover (the bot stops replying the moment staff take a conversation, resumes only on explicit release, durable state survives a restart), staff alerts, and the complaint flow on top of them. The other guards, budget reservation, redaction and channels are not in this slice.

Design, written before the code:
- **Takeover stays one flag**, `conversations.takeover`, now with who and why: migration 0008 adds `takeover_source` (`handoff` or `staff`), `takeover_by`, `released_at` and `released_by`.
  - Staff take a conversation with `fashioncs staff take <conversation_id> --by <staff>`.
  - The handoff tool still sets the flag in the ticket's transaction (source `handoff`).
- **Explicit release only** (coordinator decision; it replaces the matrix's "until release or timeout"). `fashioncs staff release <conversation_id> --by <staff>` clears the flag and, through the state compare-and-set, any pending ask or flow, so a post-release "ok" never confirms a draft quoted before staff stepped in. Release leaves tickets open; nothing in the spec closes them.
- **Checked twice per turn.** At load (as today: no flow, no model call), and again right before the reply is recorded, inside the save transaction with the conversation row locked.
  - A takeover that appeared during the turn suppresses the reply. The saved state then has no pending ask, so it never asks a question the customer did not see.
  - The only exemption is this turn's own handoff, whose "staff will help" acknowledgement must go out.
  - `engine.takeover.may_send` is the same check, for the Phase 6 adapter right before the platform send.
  - Engine side only: page-echo and inbox-assignment signals need channel code (Phase 6).
- **Staff alerts.** Migration 0008 widens the alert kinds with `handoff_opened` and adds `priority`, `ticket_id`, `acked_at` and `acked_by` (status `open` or `acked`).
  - The handoff tool raises one `handoff_opened` alert, with the ticket's priority, on the new-ticket branch only (a replay raises none).
  - `fashioncs staff alerts` lists open alerts (ids, kind, priority, time; never customer text). `fashioncs staff ack <alert_id> --by <staff>` acknowledges one.
- **Complaint flow** (matrix row 5).
  - Triggers:
    - the complaint intent;
    - a negative sentiment from the model corroborated in code by a complaint phrase in the customer's own words, folded through `knowledge/normalize.py`, because sentiment alone is a model proposal.
  - Routing puts the complaint flow first, so it is never deferred to `MORE_TOPICS` and its handoff is the turn's commit.
  - The flow hands off at once with priority `high`, through the commit protocol (a new commit kind `handoff`: intent saved first, the ticket idempotent by key, a crash resumes to one ticket).
  - Waiting for an order id first would lose a complaint whose customer never answers. So the reply apologises and says staff will follow up first, and asks for the order id when the message carried none; the answer reaches staff, who now hold the conversation.
  - The order id is collected, never looked up; the reply states no order fact and promises no compensation (fixed rendered text, tested).
  - The ticket summary is built from state, not model text: reason, priority, the order id (typed in the message or remembered), sentiment, the intents read, whether a draft is open, and the `transcript_ref` pointer. Customer message text stays in the turns table and is not copied into the summary (the data boundary).
- **Tests**:
  - unit tests for the trigger, routing, the flow, the summary and the rendered text;
  - integration tests for a staff take mid-turn suppressing the reply;
  - a restart (a fresh runner and session factory on the same database stays silent while taken over and replies after release);
  - release clearing a pending confirm;
  - alerts on a new ticket only, with acknowledge;
  - a complaint end to end with and without an order id;
  - a crash between the ticket and the final save, giving one ticket and the acknowledgement sent.

Results (2026-11-22):
- Built as designed:
  - migration 0008 (applied to the dev database; additive only);
  - `db.operations` (`set_takeover` keeps a takeover already in force, `staff_takeover`, `handoff_alert`, `open_alerts`, `acknowledge_alert`);
  - `engine/takeover.py` (`take`, `release`, `may_send`, `staff_id`) and the `fashioncs staff take|release|alerts|ack` commands, which check the staff id before any database work;
  - the runner's pre-send check (`TurnRunner._save`);
  - the `handoff` commit kind (`engine/commit.py`; the kind switches are exhaustive under `mypy --strict`);
  - `engine/complaint.py` and the complaint routing (`engine/routing.py`).
- Matrix rows:
  - row 5 is covered;
  - row 20 is covered engine side: the handoff, staff taking a chat, the check at load and before the reply, explicit release. The page-echo and inbox-assignment signals and the check right before the platform send (`may_send`) wait for the Phase 6 channel.
- Choices to confirm:
  - The ticket summary carries no customer text. The matrix's "last customer messages" is served by `transcript_ref` (the turns table), per the data boundary.
  - A complaint hands off at once and asks for the order id in the same reply, instead of asking first.
  - Explicit release only, no timeout.
- Tests:
  - `tests/unit/test_complaint.py` (26 cases) and `tests/unit/test_staff_cli.py`;
  - `tests/integration/test_staff_takeover.py`: one ticket and alert per complaint, acknowledge, restart and release, a staff take mid-turn, release dropping a pending ask, a crash after the ticket, unknown chats.
  - The two controller tests of the unbuilt path now drop the complaint node explicitly, since every routed flow has one.

- After the one end review (code and security reviewers, 0 CRITICAL, 0 HIGH):
  - **A complaint handoff that cannot be written no longer leaves the customer silent and unknown to staff.** A final refusal, or a transient failure past the commit retries, makes the runner take the chat itself and raise one `handoff_failed` alert (migration 0009, high priority, once per intent). The intent is then dropped.
  - **The exemption is stricter.** This turn's own handoff acknowledgement goes out only if no staff member holds the chat (`takeover_by` unset). Once staff have taken it, even that stays unsent, though the ticket is still made.
  - **The lexicon.** "thai do", "chan qua" and "qua te"/"te qua" are dropped (they fold onto neutral words), and a negation in the two words before a phrase cancels it. The summary says whether the intent or the corroborated sentiment triggered it.
  - **The CLI.** Staff ids are letters, digits and `._@-` only, up to 64 (no newlines or escape sequences in the audit columns); conversation ids and alert ids are checked before any database work. `staff alerts --limit N` prints how many more are open. `release` reports a kept confirmed write, which resumes on the next message.
  - A new take clears the previous release's who and when.
  - `may_send` documents that it is a read, not a lock, for the Phase 6 send.
- Not built, recorded:
  - A rate limit on complaint handoffs across identities (alert noise) and a per-page alert cap: a later Phase 5 guard.
  - Staff attribution is self-asserted and overwritten in place: real authentication and an append-only audit row come before any HTTP exposure.
  - A complaint can silence the bot in its own conversation until release; that follows from explicit-release-only.

## Slice 2 (2026-11-22, offline): pre-guards and the stale-takeover alert

Coordinator decision (2026-11-22): slice 1 committed (`3960587`); its three choices are confirmed (no customer words in the ticket summary, a complaint hands off at once and asks for the order id in the same reply, explicit release only).
This slice builds the remaining pre-guards (kill switch, 24-hour window, abuse, rate limit with the complaint-handoff limit across identities and a per-page alert cap, VIP, prompt injection) and a stale-takeover alert that covers the risk explicit release leaves: a customer silenced because staff forgot the chat.
Thresholds live in config (`Settings`, read once into frozen `GuardLimits` and `ToolLimits`), never in literals; the end review includes `security-reviewer`.

Design, written before the code:
- **Order in `TurnRunner.handle`.** Kill switch, then the confirming message's own resume (unchanged), then takeover, then the pre-guards in the plan's order: 24-hour window, abuse, rate limit, (cost cap: not in this slice, its slot stays empty), VIP, injection. The older-intent resume and the controller run only when no guard stopped the turn.
  - A guard that fires silences, sends a code-rendered template, or hands off; every one advances `handled_seq`, so a redelivery never answers twice, and keeps any saved commit intent untouched (it resumes on the next unguarded message).
  - Each firing is one `guard_events` row, unique per (conversation, inbound seq, guard), so a redelivery of an unhandled message counts once; plus an allowlisted `guard_fired` log event (guard, action, ids; never the matched text) and a `guard` field on `RunOutcome`. `TurnTrace` has no writer yet.
  - Templates render from the saved language and register (no model call before them).
- **Kill switch** (row 22): a `bot_switches` table (scope `global` or `page:<id>`, who, when), flipped with `fashioncs bot off|on [--page] --by` and read on every turn, so it needs no restart and covers every worker; `get_settings()` is cached, which rules out an env flag.
  - Bot silent, message stored, nothing else runs, not even the confirming message's resume (the intent waits for the switch).
  - Checked again in `_save` next to the takeover re-check, and by `may_send`.
- **24-hour window** (row 21): the anchor is the newest customer turn's `created_at`. That is receive time, not the platform's timestamp, which needs the Phase 6 adapter (recorded gap).
  - It only closes on a delayed retry or resume. At load it skips the model; at the send point (`_finish`) a closed window withholds any reply, including this turn's own handoff acknowledgement.
  - Either way a normal-priority ticket (`outside_window`) is opened through `handoff_to_staff` (idempotent by key), so staff can answer with the human-agent tag.
- **Abuse** (row 10): a curated lexicon, matched on accented tokens for words whose folded form is neutral ("đồ ngu" folds onto "đồ ngủ", "mất dạy" onto "mặt dây"), on folded multiword phrases only where folding is safe. Mild intensifiers ("vcl") are not abuse.
  - First strike in the window: one fixed warning, no model call. A later strike: silence through the existing takeover flag (source `guard`, migration 0010), plus one `abuse_flagged` alert; release and the stale alert then cover it.
  - A message that also carries a complaint phrase is not a strike: it runs the normal turn, where the complaint flow hands it off at high priority.
  - The abuse intent from the model is not built (it would change the understanding prompt).
- **Rate limit** (per conversation): more than N customer messages in a window. The first message over the limit gets one notice and one `rate_limited` alert; later ones are silent until the window frees. No takeover: a fast typer comes back on their own.
  - A per-page inbound limit across identities belongs to the cost-cap slice (not built).
- **Complaint handoffs across identities**: in `handoff_to_staff`, a complaint ticket on a page that already had `complaint_page_limit` complaint tickets in the window still opens the ticket and the takeover at high priority, but its per-ticket alert collapses into the page's cap marker.
- **Per-page alert cap**: every alert goes through one function, `db.operations.add_alert`, under a page-level advisory lock (`page_alerts:<page>`, always taken after the conversation row lock and after the lookup locks).
  - `staff_alerts` gains `page_id` (migration 0010).
  - Over `alert_page_cap` alerts in the window, a capped kind is not written; one high-priority `alerts_capped` marker per page and window says the queue overflowed, never a silent drop. Callers treat a capped alert as notified.
  - `handoff_failed` and `takeover_escalated` are never capped, so a flood of one kind cannot hide them. (Changed after the review: budgets per class, see below.)
  - A capped stale alert is not recorded, so the next sweep raises it once the window frees.
- **Stale takeover**: `conversations.takeover_seq` (migration 0010) is the inbound high-water mark when the takeover started; staff replies are `staff` turns (`fashioncs staff replied <id> --by`, later fed by the Phase 6 page echo).
  - Unanswered means customer turns at or after `takeover_seq` and after the last staff turn. The message that caused the handoff counts: the bot's acknowledgement is not an answer.
  - `fashioncs staff sweep` is an idempotent sweep on the injected clock, for a scheduler; none exists yet.
  - Anchored on the oldest unanswered turn: past `takeover_stale_minutes` it raises `takeover_stale` (normal), past `takeover_escalate_minutes` it raises `takeover_escalated` (high).
  - Each level is raised once per (conversation, anchor seq), under the conversation row lock (two sweeps raise it once) and whatever its acknowledgement status. It never releases.
- **VIP** (row 7): resolved only through `customer_for_caller` (the verified channel identity, never a typed phone number).
  - A VIP's message gets a fixed greeting that invites the request and is handed off at high priority through the commit protocol (kind `handoff`, reason `vip`), so a crash still gives one ticket and the acknowledgement. No model call.
  - The summary holds the customer id and tier only.
  - It fires again only after `vip_cooldown_hours` without a VIP ticket in that conversation, so staff who release a VIP chat hand it back to the bot for the rest of the visit.
  - It does not fire while another commit intent is saved (one intent slot); the resume runs first.
- **Prompt injection** (row 8): a code heuristic over the folded first `guard_scan_max_chars` characters, matching token phrases with no regex quantifiers: instruction overrides, role-play, prompt disclosure, fake staff and system notes, in Vietnamese and English.
  - Action `log`, `warn` (default) or `block`, from config. `warn` ORs the flag into `Understanding.injection_suspected` after the model call, so the model cannot clear a code-raised flag and the fallback tool loop stays off. `block` sends a fixed polite redirect with no model call.
  - Tool arguments already come only from validated entity fields (Phase 4).
- **Tests**:
  - unit tests per guard and per lexicon, with collision negatives and an injection case file (Vietnamese and English, positive and negative);
  - both lexicons over the golden dev queries, with no hit (the test split stays frozen);
  - config validators;
  - integration tests for each guard in the runner (an LLM that raises proves no model call), the window at load and at send, the kill switch flipped mid-turn, abuse escalating into takeover, the rate notice once, VIP crash safety and cooldown, the alert cap with an uncapped `handoff_failed` under a flood, the complaint limit across identities, and the sweep (two levels, the anchor, a staff reply, idempotent reruns, takeover kept).
  - Not provable offline: zero prompt disclosures under a real model (the paid run).

Results (2026-11-22):
- Built as designed:
  - migration 0010 (applied to the dev database; additive; down and up run on the test database);
  - `db/guards.py`; `guards/lexicon.py`, `pre.py`, `facts.py`, `handoffs.py`, `stale.py`;
  - the runner's chain and send conditions (`TurnRunner.handle`, `_save`, `_finish`);
  - `add_alert` as the one alert writer (the handoff tool, the phone-verification alerts, `failed_handoff_takeover`, the guards, the sweep);
  - `fashioncs staff replied|sweep` and `fashioncs bot off|on|status`.
- Matrix rows: 7 (VIP), 8 (injection, pre-guard part), 10 (abuse, lexicon part), 21 (window, engine side) and 22 (kill switch) are covered; row 20 gains the staff-reply signal.
- Tests:
  - `tests/unit/test_guards.py`: lexicons with collision negatives, the 46-case injection file (29 positive), the golden dev queries with no hit, order and decisions, config, texts;
  - `tests/integration/test_guards.py` (33 tests);
  - `tests/unit/test_staff_cli.py` extended.

After the one end review (code reviewer and security reviewer: 0 CRITICAL; HIGH: a flood of uncapped escalations, guard alerts starving handoff alerts, and no test that a guard keeps a saved intent):
- **Alert budgets per class.** Each page has four budgets per window:
  - handoffs and verification failures (`alert_page_cap`);
  - guard flags (`alert_guard_cap`);
  - stale alerts (`alert_stale_cap`), and as much again for escalations, so the first level never starves the second.
  - A flood of one class cannot starve another.
  - `takeover_escalated` is therefore capped now, in its own budget; the written design had it uncapped.
  - A high-priority ticket alert is never held back; only the complaint limit collapses it.
  - Only `handoff_failed` and the markers are uncapped.
  - The marker is one open `alerts_capped` per page and class, counting held-back attempts (the sweep retries a held-back stale alert every run, so there it counts runs, not chats). Once acknowledged, the next overflow opens a new one.
- **The sweep skips chats the abuse guard silenced** (source `guard`). They already raised `abuse_flagged`, so fake identities cannot turn into stale or escalation floods.
- **The complaint limit takes the page lock before counting** (after the row lock), so concurrent complaints on one page see each other.
- **One text for everyone.** A message longer than `guard_scan_max_chars` is cut at ingress, so the guards, the stored turn and the model read the same text. Staff reading through `transcript_ref` see the cut text too.
  - The lexicons normalize with NFKC and drop invisible characters (zero-width space, joiners, soft hyphen).
  - The injection check also reads the recent history window, so an instruction split across messages or carried in the history flags the turn. It never blocks it: only the message itself can be blocked.
- **Injection false positives** on ordinary Vietnamese are removed: a bare "đóng vai" ("đóng vai trò") and "ghi chú nhân viên" (a delivery note). Four such sentences are now negatives.
- **Config.** Upper bounds on every guard threshold. Prod refuses the log-only injection action.
- **The confirming message's retry reaches its saved write** even after a newer message was handled (a guard, a takeover): before, it came back `duplicate` and the intent waited for yet another message. `handled_seq` never moves backwards.
- **One alert-cap source per turn**: the runner uses its tool context's limits, like the tools do. `GuardLimits.alert_cap` serves the sweep.
- **The CLI.** `bot on --page` says when the global switch still keeps the bot off. `staff alerts` shows how many alerts a marker held back. Staff ids are now in the takeover, release, reply and kill-switch logs.
- **New tests:**
  - every stopping guard (abuse, rate limit, injection block, kill switch) keeps a saved intent, which resumes on the next message;
  - VIP waits while an intent holds the slot;
  - a crash between the guard's transaction and the save, for the abuse escalation and the rate notice;
  - the abuse-silenced chat not swept;
  - the cut at ingress;
  - the split instruction;
  - the per-class budgets, the exemptions and the re-opened marker;
  - a full stale budget not holding back an escalation;
  - the retry of a confirming message after a guarded one;
  - four concurrent complaints on one page (fails without the page lock, checked by removing it).
- **Decisions recorded:**
  - A staff take counts from the newest customer message at that moment, even one the bot answered: staff who take a chat answer or release it.
  - "Off" on the kill switch means silent from the next message on. A write a running turn already confirmed may still complete, with its reply withheld. Messages received while off are handled with nothing said (staff read them in the inbox).

- **Review findings not fixed in code** (recorded):
  - the cost limit across identities (below);
  - the kill switch is not re-read before a write tool runs;
  - messages received while the bot is off get no reply, ticket or alert afterwards.
- **The fix pass itself was not reviewed again** (one review per slice).

Not built, recorded:
- **A per-page and global turn budget across identities** (the cost-cap slice). The rate limit is per conversation. This must exist before any channel goes live.
- **The model's abuse intent** (a prompt change), and **abuse matching against letter-spaced or homoglyph text** beyond NFKC.
- **The window anchor is receive time**, not the platform timestamp (Phase 6 adapter).
- **Staff identity is self-asserted.** A fake `staff replied` hides stale alerts, and the kill switch keeps only its last change. Real authentication and an append-only audit table come before any HTTP exposure.
- **Not exercised:** two workers on one conversation at once. Strike counts can race there (two warnings instead of a takeover); Phase 6 orders messages per conversation.
- **Lost on a retry:** after a crash, a VIP handoff's retry sends the acknowledgement without the greeting.
- **A downgrade of 0010 drops the kill switch table**, so it re-enables the bot.
