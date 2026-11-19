---
phase_id: phase-02-tools
status: pending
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
| `get_shipping_quote` | `city`, `district?`, `method` (standard, express, store_pickup), `subtotal` | `{fee, free_shipping_applied, lead_time_days: {min, max}, rule_id}` | New: reads `shipping_rules`; the free-shipping threshold comes from the policy snapshot |
| `recommend_size` | `style_code`, `height_cm?`, `weight_kg?`, `fit_pref?`, `usual_size?` | `{size, confidence, alternatives, reason, measurements: {size: {chest, waist, hip, length}}}` or `needs_more_info: [fields]` | Bands from `size_fit_rules`; returns chart measurements for the recommended and alternative sizes; never guesses with fewer than two signals |
| `lookup_policy` | `query`, `topic?`, `as_of` | `{snapshot_id, clauses: [{clause_id, revision, text, depends_on}], decision}` | Port + fake here, real in Phase 3 |
| `get_store_info` | `store_id?` or `city?` | `[{store_id, name, address, hours, phone}]` | |
| `get_customer` | none (uses verified caller) | `{customer_id, display_name, masked_phone, tier, order_count, lifetime_value, vip, last_order_at}` | Resolves **only** from the verified `channel_user_id`; a phone lookup exists internally for draft de-duplication and is never surfaced or used for VIP routing |
| `get_order_status` | `order_id`, `phone_last4?` | `{status, timeline: [{event, at}], carrier, tracking_code, eta}` | Allowed when the order belongs to the verified caller; otherwise needs `phone_last4`, with lockout per `order_id` across all conversations (5 failures per 24 h) and a per-caller rate limit; `FORBIDDEN` reveals nothing |
| `get_recommendations` | `style_code`, `size?`, `limit ≤ 3` | `[{style_code, reason, in_stock_in_size, has_promo}]` | Only items in stock in the customer's size; pairing rules by category and color |
| `create_draft_order` | `DraftOrder`, `idempotency_key` | `{draft_id, lines: [{sku, qty, unit_price, final_price}], shipping, total, status: pending_staff_confirm}` | `idempotency_key = hash(conversation_id, sorted lines, customer fields)`; re-validates SKU, variant, stock at the fulfilling location, price and shipping; `CONFLICT` with details when anything changed |
| `create_return_request` | `order_id`, `phone_last4?`, `items`, `reason` | `{request_id, eligible: true, snapshot_id}` or `{eligible: false, snapshot_id, clause_id, reason_code}` | Same authorization as `get_order_status`; eligibility from the order subject's snapshot (revision by the Vietnam-local order date, window from the clause's `window_start`); undelivered orders return a fixed reason code |
| `handoff_to_staff` | `reason_code`, `priority`, `summary`, `draft_id?`, `transcript_ref` | `{ticket_id}` | Sets the takeover flag on the conversation |

## Steps

- [ ] `tools/base.py` (result types, context, registry, authorization hook, timeout and retry wrapper, trace hook).
- [ ] One module per tool with repository functions in `db/`; `shipping_rules` table added to the Phase 1 schema.
- [ ] Promotion engine and shipping rules as pure functions with property-based tests (Hypothesis): final price never negative, never above list price, stacking rules respected, free-shipping threshold read from the snapshot.
- [ ] Typed ports and fakes for `search_products` and `lookup_policy`, with contract tests that the Phase 3 implementations must also pass.
- [ ] Contract tests: every tool's output validates against its schema for a sample of seeded entities.

## Success criteria

- 12 SQL-backed tools implemented with schemas, error codes, authorization and timeouts; 2 retrieval-backed tools have ports, fakes and shared contract tests.
- Coverage ≥ 90% on `tools/`, the promotion engine and shipping rules.
- `create_draft_order` returns `CONFLICT` when stock drops to zero between confirmation and creation, and a retried job with the same content creates no second draft.
- `get_order_status` returns `FORBIDDEN` on a phone mismatch, locks the order after 5 failures across two different callers, and never leaks status in the error message.
- `get_customer` cannot be resolved from a phone number typed in a message.

## Tests

- Unit (pure logic), integration against seeded Postgres, contract tests, property-based tests for pricing, shipping and size bands, authorization tests per tool.

## Risks

- Tool sprawl: new capabilities extend existing tools' filters before adding tools.
