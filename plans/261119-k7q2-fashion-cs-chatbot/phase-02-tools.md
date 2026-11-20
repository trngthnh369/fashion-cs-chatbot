---
phase_id: phase-02-tools
status: done
effort: medium
---

# Phase 2: Tool layer and contracts

## Goal

Every fact the bot may state comes from one of these tools, with typed inputs, typed outputs, a typed error model, authorization, timeouts and tests.
The 12 SQL-backed tools are completed here; `search_products` and `lookup_policy` get their typed ports and fake implementations here and their real implementations and integration gate in Phase 3.

## Common contract

- Each tool is an async function `tool(input: XInput, ctx: ToolContext) -> ToolResult[XOutput]`.
- `ToolContext`: db session, clock (injectable; overrides refused outside `APP_MODE=simulator`), conversation id, **verified caller** `{channel, page_id, channel_user_id}` taken from the adapter after signature verification (never from message text), customer id if resolved, `build_id` pinned for the turn, the `PolicyContext` (subject and `snapshot_id`) of the policy subject the call serves, the turn's inbound high-water mark, trace span.
- `create_draft_order` and `create_return_request` perform the **commit-point check** inside their DB transaction: the conversation's inbound high-water mark and the `DraftOrder` version must equal the values the turn read, otherwise they return `CONFLICT` and nothing is written (Phase 6); `handoff_to_staff` is never blocked by newer messages, which are attached to its ticket.
- `ToolResult[T]`: `Ok(data: T, as_of: datetime, source: str)` or `Err(code, retryable: bool, message: str)`.
- Error codes: `NOT_FOUND`, `INVALID_INPUT`, `AMBIGUOUS` (with candidates), `UNAVAILABLE`, `TIMEOUT`, `FORBIDDEN`, `CONFLICT`, `RATE_LIMITED`.
- Per-tool timeout (default 500 ms for reads, 1 s for writes); reads are idempotent and retried once on `TIMEOUT` or `UNAVAILABLE`; writes take an idempotency key derived from content (below), never a per-turn id.
- **Authorization at the tool**, per read and write, against the verified caller; a schema-valid request from the model can still be refused.
- Tool outputs passed to the LLM carry masked PII only (masked phone, no full address except the draft the customer is confirming, which code renders).
- Every call is recorded in the trace with input and output ids or hashes, latency and result code (Phase 5 log allowlist).
- Only read-only tools are ever exposed to the model in the scoped loop.

## Tool specifications

| Tool | Input | Output | Rules |
|---|---|---|---|
| `search_products` | `query`, `filters: {category?, gender?, color?, size?, max_price?, occasion?}`, `limit ≤ 10` | `candidates: [{style_code, name, score, match_reason}]`, `decision` | Port + fake here, real in Phase 3; filters applied before ranking; inactive styles excluded; never returns price or stock |
| `get_product` | `style_code?` or `sku?` (exactly one) | `{style_code, name, category, gender, material, fit, care, size_chart_id, active, variants: [{sku, size, color}]}` | `NOT_FOUND`; near-match code returns `AMBIGUOUS` with up to 3 candidates |
| `check_stock` | `sku`, `location?` | `{sku, by_location: [{location, status: in_stock|low|out, qty?}], online_status, as_of}` | Exact qty above a display cap is not exposed; the bot speaks of stock only through `status` |
| `get_price` | `sku`, `at?` | `{list_price, promotions: [{promo_id, label, discount}], final_price, valid_until}` | Deterministic promotion engine; tier discounts only for a customer resolved from the verified caller |
| `get_shipping_quote` | `city`, `ward?`, `method` (standard, express, store_pickup), `subtotal` | `{fee, free_shipping_applied, lead_time_days: {min, max}, rule_id}` | New: reads `shipping_rules`; the free-shipping threshold comes from the policy snapshot |
| `recommend_size` | `style_code`, `height_cm?`, `weight_kg?`, `fit_pref?`, `usual_size?` | `{size, confidence, alternatives, reason, measurements: {size: {chest, waist, hip, length}}}` or `needs_more_info: [fields]` | Bands from `size_fit_rules`; returns chart measurements for the recommended and alternative sizes; never guesses with fewer than two signals |
| `lookup_policy` | `query`, `topic?`, `as_of` | `{snapshot_id, clauses: [{clause_id, revision, text, depends_on}], decision}` | Port + fake here, real in Phase 3 |
| `get_store_info` | `store_id?` or `city?` | `[{store_id, name, address, hours, phone}]` | |
| `get_customer` | none (uses verified caller) | `{customer_id, display_name, masked_phone, tier, order_count, lifetime_value, vip, last_order_at}` | Resolves **only** from the verified `channel_user_id`; a phone lookup exists internally for draft de-duplication and is never surfaced or used for VIP routing |
| `get_order_status` | `order_id`, `phone_last4?` | `{status, timeline: [{event, at}], carrier, tracking_code, eta}` | Allowed when the order belongs to the verified caller; otherwise needs `phone_last4`; per requester 10 checks per hour and 5 failures per 24 h, then `RATE_LIMITED`; per order a budget of 5 failures across requesters in 24 h, then phone verification for that order goes to staff (`FORBIDDEN`, `staff_handoff`) while the account owner keeps access; 3 failures by a requester or 5 on one order across requesters raise a staff alert; `FORBIDDEN` reveals nothing |
| `get_recommendations` | `style_code`, `size?`, `limit ≤ 3` | `[{style_code, reason, in_stock_in_size, has_promo}]` | Only items in stock in the customer's size; pairing rules by category and color |
| `create_draft_order` | `DraftOrder`, `idempotency_key` | `{draft_id, lines: [{sku, qty, unit_price, final_price}], shipping, total, status: pending_staff_confirm}` | `idempotency_key = hash(conversation_id, sorted lines, customer fields)`; re-validates SKU, variant, stock at the fulfilling location, price and shipping; `CONFLICT` with details when anything changed |
| `create_return_request` | `order_id`, `items`, `reason` | `{outcome: eligible, request_id, snapshot_id}`, `{outcome: ineligible, snapshot_id, clause_id, reason_code}` or `{outcome: staff_review, reason_code: defect_claim, photos_required}` | Owner-only: anyone else gets `FORBIDDEN` (`owner_only`) and goes to staff; a defect claim never decides eligibility, it goes to staff with photos; otherwise eligibility from the order subject's snapshot (revision by the Vietnam-local order date, window from the clause's `window_start`); undelivered orders return a fixed reason code |
| `handoff_to_staff` | `reason_code`, `priority`, `summary`, `draft_id?`, `transcript_ref` | `{ticket_id}` | Sets the takeover flag on the conversation |

## Steps

- [x] `tools/base.py` (result types, context, registry, authorization hook, timeout and retry wrapper, trace hook).
- [x] One module per tool with repository functions in `db/`; `shipping_rules` table added to the Phase 1 schema.
- [x] Promotion engine and shipping rules as pure functions with property-based tests (Hypothesis): final price never negative, never above list price, stacking rules respected, free-shipping threshold read from the snapshot.
- [x] Typed ports and fakes for `search_products` and `lookup_policy`, with contract tests that the Phase 3 implementations must also pass.
- [x] Contract tests: every tool's output validates against its schema for a sample of seeded entities.

## Success criteria

- 12 SQL-backed tools implemented with schemas, error codes, authorization and timeouts; 2 retrieval-backed tools have ports, fakes and shared contract tests.
- Coverage ≥ 90% on `tools/`, the promotion engine and shipping rules.
- `create_draft_order` returns `CONFLICT` when stock drops to zero between confirmation and creation, and a retried job with the same content creates no second draft.
- `get_order_status` returns `FORBIDDEN` on a phone mismatch, never locks an order (requester limits and staff alerts instead, owner decision M4), and never leaks status in the error message.
- `get_customer` cannot be resolved from a phone number typed in a message.

## Tests

- Unit (pure logic), integration against seeded Postgres, contract tests, property-based tests for pricing, shipping and size bands, authorization tests per tool.

## Risks

- Tool sprawl: new capabilities extend existing tools' filters before adding tools.

## Implementation record (2026-11-20)

Deviations are logged in `.claude/artifacts/phase2-tools/implementation-notes.md` (local, gitignored); the ones that matter downstream:

- **Contract additions for Phase 4 (HIGH impact).** `create_draft_order` takes the confirmed unit prices, shipping fee and total, so a changed price, fee or total is a `CONFLICT`; a replay whose confirmed quote differs from the stored draft is a `CONFLICT` too.
  `create_return_request` items carry `used` and `tags_attached`, and `reason` is an enum (`defect`, `wrong_item`, `size_fit`, `changed_mind`, `other`) that binds `has_defect` and `wrong_item`.
- **`get_shipping_quote` takes `ward`, not `district`** (owner-approved ward + city); city text goes through accent folding and aliases, unknown cities use the nationwide `*` rule and the output names the matched rule city.
- **`AppMode` gains `simulator`**; a clock override is accepted only in `test` and `simulator`.
- **The customer never comes from the context**: every tool resolves it from `ctx.caller` (Messenger PSID); the simulator channel never resolves one in prod.
- **The model calls tools only through `call_from_model`**, which refuses write tools and unknown names.
- **Lookup attempts** (`order_lookup_attempts`, outcome `ok | wrong`) and **staff alerts** (`staff_alerts`, after owner decision M4): see Owner decisions below.
  Caller and order advisory locks serialise the checks; the caller key is a sha256, never the raw PSID.
- **Duplicate returns**: items whose quantity is already used up by eligible requests for the order are refused with `already_requested`.
- **Policy snapshot**: `knowledge/snapshot.py` is the Phase 2 core of Phase 3's `PolicySnapshot`; its id hashes the content of the revisions in force, so two dates under the same revisions share it.
- **Dev stack ports moved to 45432 (Postgres) and 46379 (Redis)**: after a reboot Hyper-V reserved 56371-56470, blocking the old Redis port; both ports now sit below Windows' dynamic range.
  DB clients pointing at 55432 need updating.
- **Pool warm-up**: a cold asyncpg connection took 0.6-1.0 s on the dev stack, above the 0.5 s read budget; `db.engine.warm_up()` exists and the tool tests use it; the app must call it at startup (Phase 4/6).
- Integration tool tests run with a 5 s behaviour timeout: the shared Docker VM (1.4 GiB, other projects running) made the 0.5 s budget flaky; timeouts are unit-tested and latency is a Phase 7 measurement.

## Review (one pass: code, Python, security reviewers)

0 CRITICAL.
Fixed in one pass: both HIGH findings (non-ASCII digits crashed the phone check and went uncounted; the wrapper had no catch-all) and the MEDIUM findings.
That covers ASCII-only field types in one module, byte comparison of phone tails, unexpected errors as a traced non-retryable `Err`, and store errors split into outage (`UNAVAILABLE`), lost unique race (`CONFLICT`) and bug (internal).
It also covers `INVALID_INPUT` for a policy date before any revision (contract case added), a caller-level advisory lock against rate-limit overshoot, return replay before the phone check, the duplicate-return guard and draft replay against the confirmed quote.
Stock quantities no longer leak through `CONFLICT` details, internal condition names no longer reach the model, a broken policy param is `UNAVAILABLE`, recommendations query only the pairing categories, long functions are split, and the concurrency and schema tests now test what they claim.

### Owner decisions (2026-11-20)

- Approved: dev ports 45432/46379 and the Phase 4 contract additions above.
- **M3, returns are owner-only.** `create_return_request` has no `phone_last4`; a stranger and an unknown order get the same `FORBIDDEN` with the detail `owner_only`, and the engine hands off to staff (`return_request`).
  A defect claim never makes an item eligible: reason `defect` returns `outcome: staff_review`, `reason_code: defect_claim`, `photos_required: true`, writes nothing, and the engine hands off (`defect_claim`) asking for photos.
  The tool binds `has_defect` to false; the domain still models the RET-2.3 waiver for a staff-verified defect.
  Phase 4/5 constraint: the bot never states that a defective item is eligible, even when quoting RET-2.3 or RET-2.4.
- **M4, no order lock.** Limits apply to the requester (verified channel identity): 10 checks per hour and 5 failures per 24 h, then `RATE_LIMITED`.
  The 3rd failure of a requester raises a `requester_verification_failures` staff alert (the caller sees the detail `staff_notified`); the 5th failure on one order across requesters raises a silent `order_verification_failures` alert. Each alert fires once per window; the owner is never locked out.
  Alerts are rows in `staff_alerts` (no phone digits, no foreign key so a failure can never roll back); Phase 6 delivers them to staff.
- **M4 follow-up (coordinator under the owner's delegation, 2026-11-21): a per-order failure budget.** Distributed guessing across many identities on one order is no longer alert-only: after 5 failures on an order across all requesters in 24 h, phone verification for that order is suspended for the window.
  Every requester, the real owner on an unlinked identity included, then gets `FORBIDDEN` with `staff_handoff` without the digits being compared, and staff verify by other means; the owner's own account keeps direct access, so nobody can lock the owner out and guessing gains nothing.
  Unknown order ids have the same budget (no existence oracle); suspended attempts are not recorded; `order_lookup_order_alert_failures` must not exceed the budget.
  Security review of the follow-up: 0 CRITICAL, 0 HIGH. Accepted by design (MEDIUM): a stranger with 5 identities can route an order's phone verification to staff for 24 h, renewable with one guess as the window slides, so scripted probing can load staff; the account owner is unaffected.
  Recorded (LOW): suspended probes are not recorded, so they cost no requester budget (a gateway rate limit belongs to Phase 6); with the default budget equal to the alert threshold the order alert does not escalate past 5; tests for RATE_LIMITED taking precedence over suspension and for the READ COMMITTED assumption behind the lock-then-count pattern are still to add.

### Security review of M3/M4 (one pass)

0 CRITICAL, 0 HIGH.
Fixed: MEDIUM return quantities could be over-requested from two conversations of one customer (order-level advisory lock before the quantity read, concurrency test); MEDIUM the order alert fired once per window although it is the only control against many identities (now at 5, 10, 20, ... failures, exact under the order lock, concurrency test); LOW a non-ASCII stored phone would roll the attempt back (UTF-8 comparison).
Residual risk accepted with M4 (closed by the follow-up below): the 4-digit tail could be brute-forced with about 2,000 fresh channel identities; the per-order budget now caps that at 5 guesses per order per day.
LOW recorded: a timeout before commit drops that attempt row (the caller learns nothing, the retry counts); `order_lookup_attempts` and `staff_alerts` need the Phase 5 retention purge, and a sybil can create one requester alert per identity per day; calls without `phone_last4` are unlimited reads that reveal nothing.

### Open items carried forward

- Commit-point writer contract (code review M5): whoever inserts an inbound turn must hold the conversation row lock in the same transaction (documented in `db/operations.py`); Phase 6 implements it with a concurrency test.
- Messenger PSIDs are page-scoped, but `customers.messenger_psid` is matched without `page_id` (security M5, defence in depth): store the page with the PSID when Phase 6 binds the page.
- `warm_up()` at app startup, `draft_version` bumped by the engine, takeover blocking later writes (Phase 4/6).
- Retention purge for `order_lookup_attempts`, `staff_alerts` and the draft payload (full contact details) with the Phase 5 retention job; HMAC with a server-side pepper for `caller_key` and trace hashes.

### LOW findings recorded, not fixed (owner policy)

- `handoff_to_staff`: the key omits `priority` and `summary`, so a retried escalation replays the old ticket; `transcript_ref` and `summary` are engine text, to be escaped in any staff UI.
- `get_recommendations` counts stock at any location, so an item sold out online can be offered to a web customer.
- A non-accessory style with a single size returns `one_size` with high confidence regardless of the body signals.
- City aliases are few (`HCMC` and "Ho Chi Minh City" fall to the nationwide rule); a wider alias table belongs with Phase 4 normalisation.
- A multi-item return that fails reports the first deciding clause only, not the item.
- A `ToolError(UNAVAILABLE)` for a permanent inconsistency is still retried once by a read.
- `create_draft_order` makes about three queries per line; fine at 10 lines, revisit if the write budget is tight.
- `get_price` accepts any aware `at`, including future instants; Phase 4 decides whether to expose that.
- Test hygiene: no pinned Hypothesis profile; five properties at 300 examples add to the unit run.
