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

## Slice 2 (2026-11-22, offline): debounce, supersede, the held lease, close-ticket

Scope, set by the coordinator on s34: debounce and supersede of rapid messages; the fenced turn lock with lease renewal during a turn (the invariant "the lease outlasts a turn" enforced, not assumed); a staff close-ticket command that ends the transcript hold. FakeGraph only.

Design:
- **Debounce** (`ingress/debounce.py`): a message row's `not_before` is its hold, set when the webhook stores it.
  - 800 ms after the message (`ingress_debounce_ms`); 2 s while the burst so far is only greetings (`ingress_debounce_greeting_ms`, "shop ơi", "alo alo"); never past 3 s from the burst's first message (`ingress_debounce_max_ms`), clamped at enqueue.
  - A real question ends a greeting's wait: the burst's fresh rows are pulled in to the question's hold.
  - `not_before` stays the queue's only gate, so a retry's backoff is never shortened by the cap (only fresh rows, `attempts = 0`, are part of a burst).
- **Bursts.** A chat's oldest message is claimable once every fresh message after it is past its hold; the claim takes them all (at most 20). Echoes and replays are claimed alone.
  - The runner stores each message as its own turn, then answers the burst as one turn: the text is every stored customer message after the last handled one, joined. That set comes from the stored turns, not from the rows, so a deferred, crashed or conflicted burst comes back as one turn.
  - A saved intent's confirming message belongs to the intent: a later burst never reads that "ok" again.
  - The turn count and the guard records are keyed on the burst's first message, so a rerun is the same turn.
  - `finish` and `defer` act on the whole burst; a replay keeps only its newest row (the others are stored turns).
- **The held lease.** The worker renews the lease every third of it while a turn runs (lease default 20 s, was 60). A renewal that fails cancels the turn: nothing more is written, no finish, no defer (`lost`).
- **The fence** (`TurnFence`, `QueueFence`): the claim token is checked inside every state save (same transaction, the newest row locked for share), and before a write tool runs (its own transaction: a pre-check, plus the tools' idempotency keys).
- **Supersede.** A newer message waiting restarts the turn, with every message, only while the attempt has had no effect: after the model step, right before the write, and at the plain reply's save. The intent's save itself is never superseded (s35): a restart after the "yes" always finds the intent, so the rerun aborts the stale write and shows the confirmation again. Never after a write or a handoff committed, never on guard, reaction or budget paths. At most `turn_recompute_max` (2) times and before `turn_deadline_seconds` (12 s) from the claim; after that the turn finishes and newer messages are the next turn.
- **Close-ticket** (`fashioncs staff close-ticket TK-... --by`, migration 0017): the ticket gets `closed_at` and `closed_by`; the retention hold reads `status = open`, so it ends. Closing never releases the takeover. The cap-ticket reuse also reads only open tickets. A handoff replayed with the same idempotency key still returns its ticket, closed or not (the same request).
- Fixed on the way: `locked_conversation` conflicted only on the id, so two first loads of a new chat racing failed on the sender key.

Not built in this slice (recorded):
- the abort to a fact-free acknowledgement at the turn deadline (the deadline only bounds supersede);
- `typing_on` within 1 s;
- the sender-side supersede check (a reply already in the outbox is sent);
- the 300 ms speculative start (Phase 7 trial);
- supersede checks inside the model graph's nodes: one check after the graph instead;
- an image in an earlier message of a replayed burst (only the rows' flags of the current claim are known).

### Slice 2 review (one end review: code-reviewer and security-reviewer, 2026-11-22)

The brief also covered the never-reviewed terminal-state code of `ded236f` (`abandon_write`, the queue alerts).
Security: no CRITICAL or HIGH, 2 MEDIUM. Code: 1 HIGH, 4 MEDIUM. All fixed in one pass; the fix set itself was not reviewed again.

Fixes:
- **H1, an orphaned turn.** `_leased` now cancels and awaits an unfinished turn task on every exit (a result, a lost hold, a renewal that raises, the worker itself cancelled); a renewal that cannot run counts as a lost hold.
- **M1, wasted reruns.** A full burst (20 rows) is never superseded, and a supersede whose `extend` adds nothing ends the restarts for that burst.
- **M2, supersede after a resume.** A turn that resumed a saved intent is never restarted (the resume may have written).
- **M3 and security M2, unfenced writes.** The fence is checked inside `GatedWrites` before every write tool, the handoff included (so every escalation and the window handoff), and inside the transaction of every `failed_handoff_takeover`.
- **M4, alerts after a lost claim.** The terminal alerts are raised only after the fenced close succeeded.
- **Security M1, a quadratic regex in the webhook.** The greeting check refuses texts over 48 characters before any work and strips particles by token (measured 3.5 s for 20,000 characters before).
- LOW: the burst read is bounded (20 rows); a redelivery skips the hold; "hi hi hi" is a greeting.

Recorded (LOW, not changed): the check before a write tool runs in its own transaction (the tools' idempotency keys cover a stale holder's single write); debounce is skipped for a message that arrives after its burst's cap while the previous turn is still running (by design: the cap counts from the first message); `closed_by` is the operator's self-asserted id (operator trust, as for take and release).
Tests: 10 integration and 2 unit tests for the slice, 6 more for the review fixes; every mechanism kill-tested (each guard fails with its fix disabled).

### Coordinator decisions on s35 (2026-11-22)

- Committed with this slice. Confirmed: the 20 s lease, no supersede on guard, reaction or budget paths or after a resumed intent or a write, one budget turn per burst.
- The greeting list stays in code next to the other lexicons; the 2 s wait is a bounded setting (`ingress_debounce_greeting_ms`, 0 to 10,000 ms, ordered by a validator): already so.
- **A superseded "yes" is never dropped silently.** The intent's save is no longer a supersede point, so a supersede at the commit point always leaves the intent saved; the rerun aborts the stale write (the newer message moved the high-water mark) and the reply shows the same draft again with the reconfirm question, and the pending ask asks for a fresh yes. Test: `test_a_superseded_yes_shows_the_confirmation_again` (kill-tested).
- Deferred: the deadline acknowledgement, the sender-side supersede check, the speculative start, in-graph checks. `typing_on` goes into the Graph slice as a sender action.

## Slice 3 (2026-11-22, offline): the Graph client from Meta's docs, typing_on, platform facts

Every platform fact the code depends on was read on developers.facebook.com and recorded with its URL in `docs/library-notes.md` ("Meta Messenger Platform"); no call to graph.facebook.com, no page, no token, no new package (`httpx2` was already a dependency).

- **`HttpGraph`** (`channels/graph_http.py`): `POST /{version}/{page}/messages` with `recipient.id`, `messaging_type: RESPONSE`, `message.text` and our outbound id as `message.metadata`; the token in an `Authorization: Bearer` header, never the URL; `follow_redirects=False`.
  Outcomes: a connect failure and the "retry later" codes (2, 4, 32, 613, 80006) are `GraphNotSent`, a rate limit carrying the platform's `estimated_time_to_regain_access`; every other platform error is `GraphRejected`; a timeout after sending, a broken response, a server error without a platform error body, or a success without a message id is `GraphUnknown`.
  The platform's error message is never kept or logged.
- **Sender actions**: `send_action` on the `GraphApi` protocol (and `FakeGraph`), a request of its own with only the recipient and `sender_action`; `typing_on` is the only one used.
  `Typing` shows it when a turn starts, behind the same checks as a reply (`why_not`: allow-list, kill switch, takeover, window anchored at the newest customer message or the queued one); best effort, its failure never stops the turn (contained in `Typing` and again in the worker).
- **Fixed where the code disagreed with the docs**:
  - the signature is computed by Meta over an escaped-unicode form of the payload: the raw body is checked, then its `\uXXXX` form;
  - an echo's `metadata` from another app may be any length: it no longer refuses the whole delivery, it is dropped unless it can be one of our ids;
  - failed deliveries arrive out of order: a burst is ordered by the event `timestamp` (`inbound_messages.platform_at`, migration 0018), arrival order when one has none;
  - only our app's echo reconciles a reply (`echo_app_id` against `FASHIONCS_MESSENGER_APP_ID`; unset means not checked);
  - a rate-limited reply waits as long as the platform says (`not_before`).
- **Settings**: `graph_api_version` (`v27.0`, pattern-checked), `graph_timeout_seconds` (bounded, below `outbox_lease_seconds` so a request ends inside its lease), `messenger_app_id` (digits).
- Recorded, not built: takeover detection from staff echoes (another app's echo), error 190 raising a staff alert, the text max length (not in the pages read).

Tests before the review: 22 unit tests for the client (request shape, header, each documented error, transport failures, the platform's wait), 3 for the parser, 7 integration tests; 11 mechanisms kill-tested.
Migration 0018 round-tripped on `fashioncs_test`; dev upgraded to 0018.

### Slice 3 review (one end review: code-reviewer and security-reviewer, 2026-11-22)

Security: no CRITICAL or HIGH, 2 MEDIUM, 4 LOW. Code: 1 HIGH, 5 MEDIUM, 4 LOW. CRITICAL to MEDIUM fixed in one pass, plus the cheap LOWs; the fix set itself was not reviewed again.

Fixes:
- **H1, a send past its lease.** The client's timeout is per phase (a trickling response resets it); `HttpGraph` now bounds the whole request with `asyncio.timeout(graph_timeout_seconds)`, its expiry `GraphUnknown("timeout")`.
- **Security M1, pre-auth CPU.** The escaped-form check had a Python step per character (measured 104 ms at 256 KiB, 1.7 s at the 4 MiB maximum, before the signature is trusted). It is now `json.dumps` plus `str.replace` undoing the ASCII escapes, all in C (about 0.1 s for 4 MB of escaped characters), proven equal to the plain rule on 20,000 fuzzed strings and in tests against a one-character-at-a-time oracle; a header that is no 64-hex digest is refused before any work.
- **Security M2 and code L3, any app's echo.** Prod refuses to start with a page connected and no `messenger_app_id`.
- **M2 and M3, a refused delivery.** An `app_id` that does not fit its column, and a `timestamp` that is not a number, are dropped instead of making the whole signed body unusable.
- **M5, a silent typing failure.** `Typing.start` contains a failing check (the database) as well as a failing request, and logs it.
- LOW: the usage header is read only as a mapping of finite waits up to a day, and the sender caps the platform's wait (`graph_rate_limit_wait_max_seconds`, 60 s to 1 day, default 1 hour); a boolean is no error code; the client ignores proxy settings from the environment (`trust_env=False`); the two id patterns take ASCII digits only (pydantic's `\d` took Arabic-Indic and full-width digits, checked).

Kept, with the reason (for the coordinator):
- **Code M1, code 2 retried.** The reviewer recalls code 2 after a delivered message; the error-codes page says "retry later". Moving it to `unknown` would trade a possible duplicate for a possibly lost reply that alerts nobody (an `unknown` row without an echo is silent today), so the code follows the page.

Recorded (not changed): **M4**, platform order holds within one claim, a message arriving after its burst was stored is read in arrival order; the typing bubble can show for a turn a guard or a budget later silences (it ends after 20 s); a proxy or protocol error before the request is written counts as `unknown`; no cap on the size of a Graph response; `echo_other_app` stays at info (with the app id required, it is a staff reply from the inbox).
Tests: 12 more for the fixes, 28 cases with their parameters (client 4, parser and signature 4 plus two more refused headers, config 2, integration 2); all 24 mechanisms of the slice kill-tested (each guard fails with its fix disabled).

### Coordinator decisions on s36 (2026-11-22)

- Committed with this slice. Confirmed: `v27.0` pinned in config; the retried codes, code 2 included, as the error-codes page says (a duplicate reply is the lesser harm, and the next slice alerts on unknown rows); a 5xx without a platform error body is unknown; `messenger_app_id` required in prod once a page is connected; the typing window anchor; the 1 h cap on a platform wait (in Settings).
- **Checks for the first live smoke** (owner-run, on a real page; until then these stay unverified):
  - the `Authorization: Bearer` header is accepted by the Send API (the docs sample puts `access_token` in the query);
  - whether the webhook body on the wire is already the escaped-unicode form Meta signs (if so, the second signature check never matches anything);
  - the `message.text` and `message.metadata` maximum lengths;
  - the Page Inbox's app id on a staff reply's echo (263902037430900 per a search snippet).
- Next slice: takeover detected from staff echoes (Page Inbox replies), and a counting staff alert for an unknown reply that no echo reconciles within a configured time.

## Slice 4 (2026-11-22, offline): takeover from staff echoes, unconfirmed replies

Exception-matrix row 20 (phase 5): "a page message echo whose message id is not in the bot's outbox (staff replied in the inbox)".

- **Which echo is staff.** A self-takeover would silence the bot until someone releases the chat, so `Worker._echo` takes a chat only on positive evidence on both counts:
  - the echo is not in our outbox (`outbox.in_outbox`, that page and customer, whatever the row's status), matched by the platform's message id; by our outbound id (`metadata`) too only without `messenger_app_id`, since any app on the page can set `metadata`;
  - it names a staff app (`messenger_staff_app_ids`, default the Page Inbox's id, unverified); our own app's echo is never staff, even if listed there by mistake.
  - Another app's message (an away message, a broadcast or CRM tool) takes nothing (`echo_other_app`).
  - One naming no app cannot be told from a staff reply: nothing is taken and staff are told (`echo_unattributed`, one counting alert per page and window).
  - Without `messenger_app_id` (never in prod) the outbox alone decides, as row 20 reads.
- **`takeover.staff_echo`.** Records the staff reply (a staff turn, so the stale-takeover sweep sees the customer answered) and takes the chat, as `takeover_by = app-<app id>`:
  - a chat staff open before the customer wrote is created taken;
  - a chat someone already holds keeps its holder (the reply is still recorded); a handoff nobody held yet gains one;
  - an old echo changes nothing: one sent at or before the latest release or the takeover now in force (a late or replayed delivery), or one of unknown age where there is a release or a takeover to be older than; release stays explicit;
  - the reply is recorded once per echo message id (`turns.inbound_id`); a repeat never takes the chat again.
  - A reply the bot prepared but has not sent is then suppressed by the send-time check (unchanged).
- **Unconfirmed replies.** `outbox.finish` stamps `unknown_at`. `report_unconfirmed` (run by `fashioncs staff sweep`, the scheduler's entry point) finds `unknown` rows no echo confirmed within `outbox_unconfirmed_alert_minutes` (default 10, 1 to 1,440), counted from when the result became unknown (from `created_at` for a row older code finished), and marks each row so it is counted once.
  - One counting `reply_unconfirmed` alert per page and alert window (high, never capped, no customer words); an acknowledged alert takes no more counts, so the next unconfirmed reply opens a new one.
  - `fashioncs staff unconfirmed [--page]` lists the chats an alert stands for (ids and times; the reply's text is gone).
  - A late echo still marks the reply sent. The stale-takeover sweep and this one run independently: one failing never silences the other.
- Migrations 0019 (`outbound_messages.unknown_at` and `unconfirmed_alerted_at`, nullable, rows already unknown take their `created_at`; a partial index; alert kind `reply_unconfirmed`) and 0020 (alert kind `echo_unattributed`).

### Slice 4 review (one end review: code-reviewer and security-reviewer, 2026-11-22)

Security: no CRITICAL or HIGH, 3 MEDIUM, 3 LOW. Code: no CRITICAL or HIGH, 5 MEDIUM, 4 LOW. All MEDIUM fixed in one pass, plus the cheap LOWs; the fix set itself was not reviewed again.

Fixes:
- **Security M1, a forged id hid a staff reply.** `metadata` is any app's to set and our ids are derivable: with our app id configured, the outbox is matched by the platform's message id only.
- **Security M2 and code M3, any app silenced the bot.** Only the apps in `messenger_staff_app_ids` take a chat.
- **Security M3 and code M2, a silent miss.** An echo naming no app raises a counting alert (migration 0020).
- **Code M1, the release guard lost after a re-take.** An echo older than the takeover now in force is old too; one of unknown age is old wherever there is something to be older than (also security L5).
- **Code M4, an ack swallowed later counts.** `alert_once(open_only=True)` for this alert: after an ack the next one is new.
- **Code M5, the alert named one chat.** `fashioncs staff unconfirmed` lists them.
- LOW fixed: the holder is kept (security L4, code L2); the batch is counted per page in one call (code L3); the two sweeps run independently (code L4); a row older code left without `unknown_at` counts from `created_at` (rolling deploy).

Recorded (not changed): a small clock skew between Meta's timestamp and our `released_at` can make a staff reply sent right after a release count as old (it is then logged as `stale`; the stale sweep still alerts if the customer waits); the backfill makes rows already unknown due at once (dev holds test data only); an empty conversation row created by an echo is kept like any other; a conversation-id collision would retry the echo until its claim limit (theoretical).
Tests: 24 integration tests for the slice (27 cases with parameters); 23 mechanisms kill-tested (each guard fails with its fix disabled). Migrations 0019 and 0020 round-tripped on `fashioncs_test` with `alembic check` clean; dev at 0020.

### Coordinator decisions on s37 (2026-11-22)

- Committed with this slice. Confirmed: only allow-listed staff apps take a chat; an echo naming no app takes nothing and raises a counting alert; `metadata` counts as ours only without `messenger_app_id`; an old echo changes nothing, with **no clock-skew tolerance** (the stale sweep is the backstop); a held chat keeps its holder; a chat staff open first is created taken; the 10-minute default, and a new alert after an ack.
- **More checks for the first live smoke** (with the four listed under s36):
  - the echo's `mid` equals the Send API's `message_id`;
  - staff replies from Business Suite and the mobile app carry the Page Inbox's app id;
  - whether the Page's automated replies (away, instant) echo, and under which app id.
- Next slice: a scheduler entry point running worker, sender and sweeps in one process loop, and an offline `fashioncs demo` walk-through.

## Slice 5 (2026-11-22, offline): the process loop and the offline demo

- **The loop** (`scheduler.py`). The worker, the sender, the stale-takeover sweep and the unconfirmed-reply sweep run as separate tasks in one process under one stop event:
  - a busy job steps again at once, an idle one waits its interval (`loop_idle_ms`, default 500; the sweeps `loop_sweep_seconds`, default 60);
  - a job that raised is logged by error type and waits `loop_error_backoff_seconds` (default 5) while the others carry on;
  - a stop is taken between steps, so a turn or a send in flight always finishes (a cancelled send would leave a row that turns `unknown`);
  - Ctrl+C, SIGTERM and, on Windows, Ctrl+Break set the stop through `signal.signal` (asyncio on win32 has no signal handlers, checked on this machine); a second signal ends the process at once. `taskkill /F` never delivers SIGTERM on Windows.
  - `drain()` steps every job in turn until a round does nothing: the demo and the tests drive the same jobs deterministically.
- **The caller.** The engine's `Contexts` now receives the loaded conversation's customer (`Loaded.caller`) at every call site, the resume path included; before, each factory fixed one caller, which only a test could do. A test with two customers in one process shows a stranger asking about another's order is asked to verify.
- **`fashioncs run`** (`serve.py`): the loop on the real ports (`build_llm`, `build_http_graph`, `production_ports`). It refuses to start without a page token, the app secret, the app id or an API key, or in `test`/`simulator` mode; `production_ports` refuses a live encoder that does not load or a published index that is not the build the current knowledge and catalog make. Nothing falls back to a fake. The webhook needs an ASGI server, which is not installed: taking a page live stays the owner's step. **Composed, not exercised**: the live encoder model is not on this machine and nothing may be downloaded.
- **`fashioncs demo`** (`demo.py`): four scripted chats as signed webhooks into the real handler (in process, `httpx2.ASGITransport`), then the same jobs; `FakeGraph`, a scripted `FakeLLM` and the keyword fakes are the only stand-ins.
  - Scenes: an order status for a stranger verified by the phone tail; an order captured, confirmed with "ok" and sent to staff as a draft; a complaint (high-priority ticket and alert); a staff reply in the Page Inbox (an echo naming the staff app) that silences the bot until the release.
  - Its own database `fashioncs_demo` (or a `*_test` one, for the tests), created, migrated and seeded when missing, never emptied; every run a fresh page and fresh customers, per-run secrets, `simulator` mode on its own clock after the world's history ends.
  - The transcript prints what customers see and what staff see (alerts and tickets: kinds and priorities, no customer words); phone numbers in replies are masked. A run whose model calls differ from its script stops with `DemoDrift`.
  - Measured: 14 s for a run on an existing database; after the fixes, 31 s, 34 s and 33 s, the last on an otherwise idle machine; the full suite also went from 347 s to 690 s (not investigated). README section "Run the offline demo".

### Slice 5 review (code-reviewer and security-reviewer, one pass; the fix set is not reviewed again)

Security: 0 CRITICAL, 0 HIGH, 2 MEDIUM, 4 LOW.
Code: 0 CRITICAL, 1 HIGH, 4 MEDIUM, 4 LOW.
Fixed:
- **A job ended by a cancel (code H1).** `gather` raised at once, the other jobs kept stepping while `serve` closed the clients under them, and `asyncio.run` then cancelled a send in flight.
  Now such a job sets the stop, `run` gathers with `return_exceptions=True`, so every other job finishes its step, and only then raises it.
- **A job that is broken looked healthy (code M1).** A job failing `loop_failure_limit` steps in a row (default 12, about a minute at the 5 s backoff) raises `JobFailing`: the loop stops as on a signal and `fashioncs run` exits 1 with one line.
  A success ends the streak.
  A failure is logged with the exception's type and frames (file, line, function), never its message.
- **The demo's shared budget window (code M2).** Every run starts at the same simulated instant, so all runs share one global budget window; the demo sets the global turn cap to its maximum (each run's fresh page keeps the page caps).
- **A scripted reply that never came (code M3).** A deferred turn printed a transcript with a reply missing; now `beat` raises `DemoDrift("no reply ...")` for a scripted turn with no reply.
- **The demo's database host (security M1, code M4).** `ensure_database` refuses a host other than `127.0.0.1`, `::1` or `localhost`, and the run id is 64 bits (it was 24).
- **A reindex while `run` runs (security M2, code L3).** Policy lookups already refuse a stale pin, product search warns; documented in `serve.py` and the README that a reindex takes a restart, rather than re-checking the pin per call.
- **A context for another customer's conversation (security L1).** `build_contexts` refuses a caller whose conversation id is not the conversation's; the demo's stock check uses a real conversation id; the `Loaded.caller` docstring says where the caller comes from (the verified sender of the turn's message).
- **The demo's database name (security L2):** `fashioncs_demo` or `fashioncs_*test` only (it allowed any `*_test`).
- **Cleanup in `serve` (security L3, code L1 and L2):** one `AsyncExitStack`: every client is closed whatever fails, in reverse order, and the signal handlers are given back only after the clients closed.
  `cli demo` does the same for `DemoRefused` (the name and host guards) and `DemoDrift`, which a run outside the tests showed as a message-less exception summary.
  `cli run` reports the startup refusals (`IndexNotReady`, `UntunedGeneration`, ...) and `JobFailing` as one line with exit 1, a database error with the usual hint.
- **Logging in the signal handler (security L4):** the handler only hands the stop to the loop; the loop logs it.
- **Tests (code L4):** the failure test waits on a condition instead of the wall clock and checks the backoff is not the idle wait; new tests for the cancel, the failure streak and its reset, the foreign caller, the host and the no-reply drift.
  The demo tests take random run ids: with fixed ones a second test session met the first one's messages (the new no-reply check found it).
  A slice 2 test (`test_the_lease_is_renewed_while_a_turn_runs`) failed once in a full run on the loaded host: it moved the fake clock 10 s every 50 ms of real time, and a database round-trip over that let two steps pass between renewals; it now waits on the row for each renewal (bounded at 5 s), and still fails when the worker never renews (kill-tested).

Recorded, not changed:
- A second Ctrl+C ends the process at once without the cleanup (code L1): accepted.
  A `SystemExit` or `KeyboardInterrupt` raised inside a job is not graceful either: asyncio raises it out of the event loop and `asyncio.run` cancels the step in flight (checked with a probe on this machine; a leaked cancel is graceful).
  Database state stays consistent (leases expire, a send in flight turns `unknown` and the unconfirmed sweep reports it).
  SIGTERM has no escalation and a stuck step can hold the shutdown: the supervisor's kill timeout is the bound.
- `production_ports`, `build_jobs` and `serve` have no test on the real ports: the live encoder is not on this machine (see "Composed, not exercised").
- Whether the live ONNX model is the published generation's: only its output dimension is checked at load (`encoder.py`); a check against the generation's fingerprint is for the first owner-run live smoke.

Kill-tests: the 10 of the slice and 11 of the fixes, all killed, the source restored byte for byte.

## Slice 6 (2026-11-22, offline): the demo's run time

Coordinator decision on s38 C1: the doubling of `fashioncs demo` (14 s to 31-34 s) is a regression to explain; if the never-emptied demo database is the cause, the demo may reset it.

Measured (one profile run plus timers, `profile` stages, the development machine):
- The run itself (`run_demo`) took 10.6 s, 13.0 s and 19.1 s in three runs within about 15 minutes, same code, same database.
- The database is not the cause: `fashioncs_demo` held 38 conversations, 95 inbound and 76 outbound messages; creating, migrating and loading took under 1 s together.
- The 11 beats (`drain`) are most of the run: 1890 statements per run at a `SELECT 1` round-trip of p50 1.70 ms, p95 2.73 ms; cProfile shows the time waiting on I/O (`GetQueuedCompletionStatus`), not in Python.
- Imports were the other half: `import fashioncs.demo` took 8 s to 16 s, 3.8 s of it the Anthropic SDK the demo never calls (through `runtime` -> `llm.anthropic_client`).
- The machine was loaded the whole afternoon (43% CPU with no run of ours, other agent panes and Docker; the full suite took 347 s, 690 s, 539 s and 428 s for the same tests): that is the doubling.
  So the database is not reset.

Fixed: the real ports moved from `runtime.py` into `production.py` (`build_llm`, `candidates`, `production_ports`, `build_http_graph`); `runtime.py` keeps the builders that take their ports, and only `serve.py` imports `production`.
- Interleaved A/B in fresh processes, six rounds: imports went from 10.05-15.65 s (median 10.9 s) to 4.24-6.25 s (median 4.5 s).
- The whole command through the CLI, three rounds each, interleaved: 24.6, 29.0 and 35.4 s before; 21.1, 21.2 and 29.2 s after.
- Guard: `tests/unit/test_production.py` imports the CLI, the webhook app and the demo (and through it the runtime) in one fresh interpreter, and fails if the model SDK, the encoder runtime, `production` or our Graph client is loaded; `fashioncs.serve` must load them (kill-tested twice: an SDK import added back to `runtime`, a Graph client import added to `api.app`).

Not changed: the 1890 statements a run makes are the real loop's (each drain round steps the worker, the sender and both sweeps); the demo shows that loop, so it is not shortened for speed.

### Slice 6 review (code-reviewer and security-reviewer, one pass)

Code: 0 CRITICAL, 0 HIGH, 1 MEDIUM, 3 LOW (approve); the move is verbatim, acyclic, and no caller imports a moved name from `runtime`.
Security: 0 CRITICAL, 0 HIGH, 2 LOW, 1 INFO; no property lost (budget check, stale-index refusal, the Graph client's `trust_env=False` and `follow_redirects=False`, the token in a header), and the demo still reaches only fakes.
Fixed:
- The README said imports are most of the run time (code M1): it now says the round-trips are, plus about 4 s of imports.
- The docstrings claimed no HTTP client is imported (code L1); `langsmith` loads `httpx2` itself, so they now name our Graph client, which the guard checks.
- The guard covered two entry points and not the Graph client (security L1): it now probes the CLI, the webhook app and the demo, and lists `fashioncs.channels.graph_http`.
- The probe had no timeout, an inherited cwd and an opaque failure (code L2, security L2): `timeout=120`, `cwd` the project root, and the child's stderr in the assertion; the two negative probes are one interpreter start (code L3).
Recorded: the probe keeps the environment (it reads only `sys.modules` and prints module names); `cli eval e2e` imports the SDK lazily behind its key and paid-spend gate, outside the demo path (security INFO).
- Not explained: `test_the_walk_through_is_the_same_on_every_run` failed once in a full run during this slice; it then passed 6 of 6 alone and in an in-order run of the 339 integration tests, and in the three full runs before.
  The run kept only the last lines of its output, so the difference is lost; the test now prints a unified diff of the two transcripts when they differ, and full runs keep their whole output.
