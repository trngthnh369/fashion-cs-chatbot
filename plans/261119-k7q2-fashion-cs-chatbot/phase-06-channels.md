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
