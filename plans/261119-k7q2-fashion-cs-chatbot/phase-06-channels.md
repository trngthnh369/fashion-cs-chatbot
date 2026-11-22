---
phase_id: phase-06-channels
status: pending
effort: large
---

# Phase 6: Channels and ingress

## Goal

One engine behind one channel interface: a local web simulator for demos and evals, a Messenger adapter tested against recorded fixtures, and an inbox-tool adapter interface with a fake implementation.

## Contracts

- `InboundMessage`: channel, channel_conversation_id, channel_user_id, message_id, timestamp, text, attachments (`image` urls), is_echo; the raw payload is not logged and is stored, if at all, only in the transcript store under its retention window (Phase 5 data boundaries).
- `OutboundMessage`: conversation ref, segments rendered to text, quick replies, sender action (`typing_on`, `mark_seen`).
- `ChannelAdapter` protocol: `verify(request)`, `parse(request) -> list[InboundMessage]`, `send(OutboundMessage)`, `send_action(...)`, `can_send(conversation) -> bool` (window and policy checks), `takeover_signals(...)`.

## Steps

- [ ] **Verification task first** (results recorded in `docs/system-architecture.md`): Meta Messenger webhook verify handshake, `X-Hub-Signature-256` HMAC over the raw body with the app secret (confirmed in Meta's webhook docs), webhook timeout and retry behavior (not yet confirmed), 24-hour standard window and current message tags (human-agent tag confirmed as human-only within 7 days; other tags reportedly reduced), message echoes and the handover protocol (not verified); the inbox tool's public API (page access token; GoClaw's client uses a v1 public API route for conversation messages and a v2 route for the conversation list, `internal/channels/pancake/api_client.go:19-20,104`, still to be confirmed against the live docs).
- [ ] **Durable ingress**: the webhook handler verifies the signature, inserts an `inbound_messages` row (unique on `message_id`, so duplicates and replays are no-ops) and only then returns 200; a worker picks rows up through the queue, and a sweeper re-enqueues rows left unprocessed after a crash between insert and enqueue.
- [ ] **Debounce and lock**: baseline per-conversation debounce of 800 ms (extended while new messages arrive, capped at 3 s; a deliberate deviation from the brainstorm's 1-1.5 s, decided by measurement in Phase 7), extended further when the burst so far is only a vocative or greeting ("shop ơi", "alo"); Phase 7 also trials a 300 ms speculative start that relies on supersede, and adopts whichever wins on latency, wasted calls and missed follow-ups.
  Named limits: turn deadline 12 s (shared by retries, regeneration and recomputes); lock TTL 20 s with renewal while the turn runs and a fencing token checked at every write and send; at the deadline the turn aborts to a fact-free acknowledgement template and the work is re-queued; `typing_on` within 1 s.
- [ ] **Supersede rule**: the worker checks for inbound rows newer than the turn's high-water mark at node boundaries (after `understand`, before `write_reply`), at every commit point, and before send; a newer row cancels the in-flight reply and the turn recomputes with all messages, as many times as fit in the turn deadline; rows arriving after the deadline are queued as the next turn, never dropped.
- [ ] **Commit points for writes**: `create_draft_order` and `create_return_request`, whose content a new message can invalidate, run only after an atomic check (in the same DB transaction as the write) that the inbound high-water mark and the confirmed `DraftOrder` version are unchanged; otherwise the write is aborted and the turn recomputes, and after two aborted attempts the bot re-asks for confirmation instead of looping.
  `handoff_to_staff` is **not** gated on new messages, so a customer who keeps typing still reaches staff: the handoff commits, and every message that arrives after it is attached to the ticket.
  A correction that arrives after a write committed is attached to the ticket and acknowledged with a fact-free template ("Mình đã ghi nhận thay đổi, nhân viên sẽ xác nhận lại với bạn ạ"), so it always reaches staff.
  The bot's own handoff confirmation carries a `reply_id` recorded on the ticket and is exempt from the takeover send-check, so it is never suppressed by the takeover it just created.
- [ ] **Outbox send**: every reply is written to `outbound_messages` with state `pending`, then sent; the state becomes `sent` with the platform message id, or `unknown` on a timeout after the request left; `unknown` is reconciled by matching the platform's echo of our message id before any retry, and is never blindly re-sent (hand off instead if it cannot be reconciled).
- [ ] **Send-time checks**: kill switch, takeover, 24-hour window and page binding are re-checked immediately before every send and every retry, so a job in flight never sends after staff took over or the kill switch was turned on.
- [ ] **Takeover detection**: an echo whose message id is not in our outbox means staff replied from the page inbox; the conversation enters takeover for a configured window (idea from GoClaw's admin-reply and bot-echo tracking, `internal/channels/facebook/messenger_handler.go`, `internal/channels/facebook/facebook.go`; GoClaw matches by timing, this plan matches by outbox message id); for the inbox tool, assignment of the conversation to a staff member also triggers takeover (idea from `internal/channels/pancake/message_handler.go` `isAssignedStaff`).
- [ ] **Bot-loop regression test**: the bot never answers its own echoes (idea from GoClaw's `internal/channels/pancake/pancake_loop_regression_test.go` and `echo_dedup.go`).
- [ ] `channels/simulator.py` plus `web/`: a minimal chat page with a side panel showing route, intents, tool calls, retrieved clauses, FactSheet, guard events, per-stage latency and cost; demo controls for kill switch, takeover and clock.
- [ ] `channels/messenger.py`: verify, parse (text, image attachments, echoes), send via Send API with typed error mapping; tested with recorded fixtures only; live adapters are off by default and configured per page with their own secrets; connecting a sandbox page waits for owner consent.
- [ ] Attachment fetching: only HTTPS URLs on an allowlist of the platform's media hosts, private and link-local address ranges blocked after DNS resolution, size and type limits (idea from GoClaw's SSRF guard, `internal/security/ssrf.go`).
- [ ] `channels/inbox_tool.py`: interface plus `FakeInboxTool`; the real adapter is written against the verified docs, gated by config.
- [ ] Rate limits per conversation and per page; outbound retries only through the outbox state machine above (a retry happens only from `pending`, never from `unknown` before reconciliation).
- [ ] `security-reviewer` pass on webhook endpoints (signature, replay, input size limits, SSRF on attachment URLs).

## Success criteria

- Simulator demo of every journey with the trace panel.
- Messenger adapter passes fixture tests: valid and invalid signatures (invalid returns 401 and enqueues nothing), echo handling, image-only payloads, duplicate delivery producing one reply.
- Burst schedules with stated gaps (3 messages at 0, 400 and 900 ms; 3 messages at 0, 1.5 and 3 s) yield exactly one bot reply covering all of them for the first schedule, and at most one superseded attempt and no lost message for the second.
- A correction after "yes" ("à khoan, lấy size L") arriving while the draft is being written aborts the stale write, and the committed draft has the corrected line; a correction arriving after the commit reaches the ticket and is acknowledged; the bot's handoff confirmation is delivered despite the takeover it creates.
- Fault tests pass: crash between insert and enqueue (message still answered once), lost Send API response (no duplicate after reconciliation), duplicate delivery, a message arriving mid-turn (superseded reply not sent), kill switch turned on while a job is in flight (nothing sent), staff echo during a turn (bot stays silent).
- The simulator path is fully usable with the fake inbox tool before any live adapter is configured.

## Tests

- Unit (parsing, signatures), integration (ingress to engine with `FakeLLM`), e2e through the simulator API.

## Risks

- Meta and inbox-tool specifics differ from the docs read so far: adapters are thin and fixture-tested, so rework stays local.

## Slice 1 (2026-11-22, offline): webhook, durable queue, outbox, replay, held-write bound

Scope, set by the coordinator:
- the webhook with signature verification;
- the queue;
- the replay of held writes and shared-budget refusals;
- the held-write bound;
- `FallbackLLM` wired through `from_settings`;
- platform send checks;
- the page allow-list;
- entry points calling `configure_logging`.

Only a fake Graph API is used: no real page, no tunnel, no paid call, no download.

Not in this slice:
- debounce, supersede and the fenced turn lock;
- echo-based takeover, attachments, the simulator and the inbox tool;
- the doc verification task (reading Meta's docs needs the network).

Platform facts used here are tagged unverified in the fixtures: the echo `metadata` and `app_id` fields, and the retry behaviour.

Design:
- **Queue in Postgres** (`inbound_messages`, migration 0014), as with the ledger: one transactional store. The plan names a queue next to the table. Asked.
  - The webhook's committed insert is the enqueue, unique on the platform `message_id`, so a redelivery is a no-op.
  - A worker claims the oldest eligible row (an identity column orders them) under a short advisory lock, and sets a lease and a claim token.
  - A row whose lease expired is claimed again: that is the crash sweeper.
  - A pending or processing row blocks later rows of its conversation. A deferred row does not.
  - Completing a row needs its claim token (fencing).
  - The row holds the text only until it is done.
  - No foreign key to `conversations`, since the row comes first. It is an operational table.
- **The retry signal** is explicit on `RunOutcome` (`retry`, `retry_at`):
  - a held write, an unknown write result (`advance=False`), and a write kept while the kill switch is on;
  - a shared-budget refusal, deferred to the start of the next window.
  - The worker defers the row to `retry_at`. A replay runs the same `inbound_id` again.
- **A shared-budget refusal no longer advances `handled_seq`,** so its replay is not a duplicate.
  - The template is sent once: the state saved with it records the message it answered (`refused_seq`), so a replay refused again is silent (review fix H2; was `Inbound.replay`).
  - Replays are capped (`ingress_replay_max`). What happens after the cap (the customer was promised a reply) is asked.
- **The held-write bound.**
  - A saved intent records when it was saved (`CommitIntent.at`, commit point 1).
  - Past `held_write_max_minutes`, a held or kill-switched intent is handed to staff through the ungated handoff, and the customer is told staff will help. Under the kill switch nothing is said.
  - The bound is checked before the kill switch's early return as well, so it fires either way.
- **The outbox** (`outbound_messages`): the runner writes the outbox row inside `_save`'s transaction, next to the reply turn, so a crash can never lose a recorded reply.
  - A sender drains pending rows.
  - Before every attempt, inside one transaction, it re-checks:
    - the kill switch;
    - the takeover, except the turn's own handoff acknowledgement (`exempt_takeover`, `_save`'s rule);
    - the 24-hour window;
    - the page allow-list.
  - States: `pending`, `sending`, then `sent`, `unknown` (a timeout after the request left, never re-sent), `failed`, or `suppressed`.
    - A request that never left goes back to `pending` up to `outbox_max_attempts`.
    - A row left in `sending` past its lease becomes `unknown`.
  - An echo carrying our outbound id in `metadata` reconciles `unknown` to `sent`, and the text is nulled once terminal.
- **The webhook** (`api/messenger.py`, an ASGI app from `api.app.create_app`):
  - The GET handshake returns the challenge as plain text when the verify token matches (constant time).
  - The POST reads the raw body up to `webhook_max_body_bytes`, then verifies `X-Hub-Signature-256` over those bytes before any parsing.
  - A missing secret or a bad signature returns 401 and enqueues nothing.
  - A signed but unusable payload returns 200 and stores nothing. Only a store failure returns 5xx, so the platform retries.
  - Entries for pages outside the allow-list (the keys of `messenger_page_tokens`) are dropped, and the worker checks again.
  - Echoes are stored as echo rows and never reach the runner. Attachments set `image_present` only, and nothing is fetched.
- **Composition** (`runtime.py`): one `FallbackLLM` per process from `from_settings`, with the candidates and `BudgetLimits.models` drawn from the same settings.
  - Nothing in `src` builds a production `ToolContext` yet (retrieval adapters, encoders), so the worker takes an injected runner, and no `worker` command exists. Recorded.
  - No ASGI server is installed (no download), so there is no `serve` command.
  - `create_app` configures the logging.
- **Retention:** the transcript job also scrubs the text of inbound and outbound rows older than the window.
- **Logs** carry the conversation id, never the PSID.

### Slice 1 review (one end review: code-reviewer and security-reviewer, 2026-11-22)

Security review: no CRITICAL or HIGH finding.
Code review: 3 HIGH, 6 MEDIUM.
All CRITICAL to MEDIUM findings were fixed in one pass; the fix set itself was not reviewed again (one review per slice).

Fixes:
- **H1, send order.** The sender skips a row while an earlier reply of its conversation is `pending` or `sending` (`outbound_messages.seq`, migration 0015), so a reply in backoff or a second sender cannot let a later one overtake it.
- **H2, the template after a conflict.** `replay` came from the attempt count, which a conflict or an error also raised, so the template could be silenced for good. The told fact is now in the conversation state (`refused_seq`), saved in the same transaction as the template; `Inbound.replay` is gone.
- **H3, crash loops.** `attempts` now counts claims since the row's last outcome (an outcome that defers resets it; a crash, an error or a conflict keeps it). The worker fails a row claimed more than `ingress_max_attempts` times without an outcome (`failed`, `attempts`). `replays` (migration 0015) counts the shared-budget refusals alone, so the replay cap is exact.
- **M2, held writes without end.** A held intent saved before `at` existed is stamped on its first resume. The worker has a ceiling at twice `held_write_max_minutes` from the row's arrival, for a write the runner could not hand to staff (see the s34 decisions below for what happens there).
- **M3, a late result.** A sender whose lease ran out mid-request may still settle that row with a definite result (same attempt): sent or refused; a request that never left then fails the row instead of a late retry that could overtake later replies.
- **M4, retention of a queued row.** A row still to run whose text is scrubbed is closed (`failed`, `scrubbed`); a row a worker holds right now is left alone.
- **M5 and security M2, header edge cases.** The signature compare is on bytes and a declared length must be ASCII digits: both answered 500 before, now 401 and a normal read.
- **M6.** A Graph error code is cut to the 32-character reason column where the error is made.
- **M1, the lease.** Not renewed during a turn (advisor: fencing already keeps duplicates out). Every refused `finish` or `defer` is logged as `claim_lost`. Invariant recorded for the worker slice: the lease outlasts a turn.
- **Security M1.** `hide_input_in_errors=True`, so a refused setting (a page token) never appears in its error; `create_app` configures the logging before loading the settings.
- **Security L2.** An echo reconciles a row only when it names the row's page and customer too.
- LOW: the retention log key `new` became `queued`; `GraphUnknown` is caught by name.

Left as recorded (LOW): the send-time checks cannot stop a request already open (bounded by the real client's timeout); the webhook buffers up to the body cap before the signature check and has no rate limit (a proxy's job); `GraphRejected` and `unknown` raise no staff alert yet.

Tests: 14 new integration tests and 3 unit tests, one per fix. The H1, H2 and H3 guards were kill-tested: each fails with its fix disabled.
Not covered by a test: stamping an intent that has no `at` (a state written before this slice).

### Coordinator decisions on s34 (2026-11-22)

- Committed with this slice; both migrations kept (dev not downgraded).
- `retention_transcript_max_days` is 30 (was 60): nothing closes a ticket yet, so the maximum is in practice the window of every ticket conversation. The close-ticket command comes in the next slice.
- **No terminal state is silent** (migration 0016 adds the alert kinds):
  - a write still held at the worker's ceiling goes to staff through `TurnRunner.abandon_write`: a handoff with a ticket and the staff acknowledgement, or without a ticket a takeover and the uncapped `handoff_failed` alert; the intent is dropped (row `done`, `held_ceiling`);
  - a refusal out of replays raises `replay_expired`;
  - a row that failed every claim, or `ingress_max_attempts` errors, raises `inbound_failed`;
  - both are one counting alert per page and alert window (`alert_once`, uncapped like `write_held`).
- Still logged only: a row dropped for a page outside the allow-list (not our customer), and a queued row closed by retention (`scrubbed`, older than the transcript window).
- Tests: the ceiling handoff (worker wiring, ticket path, no-ticket path), both alerts, the errors cap; each kill-tested.
